# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import sys
import types
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from verl.workers.engine.fsdp import fsdp_turbo_impl
from verl.workers.engine.fsdp.fsdp_turbo_impl import FSDPTurboEngineWithLMHead


def _make_stub_engine(*, param_offload: bool, optimizer_offload: bool, events: list):
    engine = object.__new__(FSDPTurboEngineWithLMHead)
    engine._is_offload_param = param_offload
    engine._is_offload_optimizer = optimizer_offload
    engine.ulysses_parallel_group = None
    engine.mode = None
    engine.optimizer_config = SimpleNamespace(clip_grad=1.0)
    engine.module = torch.nn.Linear(4, 4, bias=False)

    class _StubOptimizer:
        def __init__(self):
            self.fail_on_step = False

        def step(self):
            events.append("optimizer.step")
            if self.fail_on_step:
                raise RuntimeError("boom during step")

        def zero_grad(self, set_to_none=True):
            events.append("optimizer.zero_grad")

    engine.optimizer = _StubOptimizer()

    def _record_to(device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
        events.append(("to", device, model, optimizer, grad))

    engine.to = _record_to
    engine.optimizer_zero_grad = lambda: events.append("engine.optimizer_zero_grad")
    return engine


def _install_fake_clip_grad(monkeypatch, grad_norm_value: float, events: list):
    def _clip_grad_norm(model, max_norm):
        events.append(("clip_grad_norm", max_norm))
        return grad_norm_value

    clip_mod = types.ModuleType("fsdp_turbo.training.clip_grads")
    clip_mod.clip_grad_norm = _clip_grad_norm
    training_mod = types.ModuleType("fsdp_turbo.training")
    training_mod.clip_grads = clip_mod
    root_mod = types.ModuleType("fsdp_turbo")
    root_mod.training = training_mod
    monkeypatch.setitem(sys.modules, "fsdp_turbo", root_mod)
    monkeypatch.setitem(sys.modules, "fsdp_turbo.training", training_mod)
    monkeypatch.setitem(sys.modules, "fsdp_turbo.training.clip_grads", clip_mod)


def test_train_mode_defers_optimizer_load_to_optimizer_step(monkeypatch):
    events = []
    engine = _make_stub_engine(param_offload=True, optimizer_offload=True, events=events)
    _install_fake_clip_grad(monkeypatch, 0.5, events)
    fake_device = SimpleNamespace(empty_cache=lambda: events.append("empty_cache"))

    with (
        patch.object(fsdp_turbo_impl, "get_device_name", return_value="npu"),
        patch.object(fsdp_turbo_impl, "get_torch_device", return_value=fake_device),
        patch("verl.workers.engine.base.get_device_name", return_value="npu"),
        patch("verl.workers.engine.fsdp.transformer_impl.get_ulysses_sequence_parallel_group", return_value=None),
        patch("verl.workers.engine.fsdp.transformer_impl.set_ulysses_sequence_parallel_group"),
    ):
        for step in range(2):
            events.append(f"step_{step}_begin")
            with engine.train_mode():
                events.append("forward_backward")
                grad_norm = engine.optimizer_step()
                assert grad_norm == pytest.approx(0.5)

    expected_one_step = [
        ("to", "npu", True, False, True),
        "forward_backward",
        ("clip_grad_norm", 1.0),
        "empty_cache",
        ("to", "npu", False, True, False),
        "optimizer.step",
        ("to", "cpu", False, True, False),
        "empty_cache",
        "engine.optimizer_zero_grad",
        ("to", "cpu", True, True, True),
    ]
    assert events == ["step_0_begin", *expected_one_step, "step_1_begin", *expected_one_step]


def test_train_mode_skips_device_transfer_when_only_optimizer_offload_enabled():
    events = []
    engine = _make_stub_engine(param_offload=False, optimizer_offload=True, events=events)

    with (
        patch.object(fsdp_turbo_impl, "get_device_name", return_value="npu"),
        patch("verl.workers.engine.base.get_device_name", return_value="npu"),
        patch("verl.workers.engine.fsdp.transformer_impl.get_ulysses_sequence_parallel_group", return_value=None),
        patch("verl.workers.engine.fsdp.transformer_impl.set_ulysses_sequence_parallel_group"),
    ):
        with engine.train_mode():
            events.append("forward_backward")

    assert events == [
        "forward_backward",
        "engine.optimizer_zero_grad",
        ("to", "cpu", False, True, False),
    ]


def test_optimizer_step_skips_optimizer_load_on_nonfinite_grad_norm(monkeypatch):
    events = []
    engine = _make_stub_engine(param_offload=True, optimizer_offload=True, events=events)
    _install_fake_clip_grad(monkeypatch, float("nan"), events)
    fake_device = SimpleNamespace(empty_cache=lambda: events.append("empty_cache"))

    with (
        patch.object(fsdp_turbo_impl, "get_device_name", return_value="npu"),
        patch.object(fsdp_turbo_impl, "get_torch_device", return_value=fake_device),
    ):
        grad_norm = engine.optimizer_step()

    assert grad_norm != grad_norm  # NaN
    assert events == [("clip_grad_norm", 1.0), "optimizer.zero_grad"]


def test_optimizer_step_offloads_in_finally_on_exception(monkeypatch):
    events = []
    engine = _make_stub_engine(param_offload=True, optimizer_offload=True, events=events)
    engine.optimizer.fail_on_step = True
    _install_fake_clip_grad(monkeypatch, 0.25, events)
    fake_device = SimpleNamespace(empty_cache=lambda: events.append("empty_cache"))

    with (
        patch.object(fsdp_turbo_impl, "get_device_name", return_value="npu"),
        patch.object(fsdp_turbo_impl, "get_torch_device", return_value=fake_device),
        pytest.raises(RuntimeError, match="boom during step"),
    ):
        engine.optimizer_step()

    assert events == [
        ("clip_grad_norm", 1.0),
        "empty_cache",
        ("to", "npu", False, True, False),
        "optimizer.step",
        ("to", "cpu", False, True, False),
        "empty_cache",
    ]


def test_optimizer_step_no_offload_when_optimizer_offload_disabled(monkeypatch):
    events = []
    engine = _make_stub_engine(param_offload=False, optimizer_offload=False, events=events)
    _install_fake_clip_grad(monkeypatch, 0.75, events)
    fake_device = SimpleNamespace(empty_cache=lambda: events.append("empty_cache"))

    with (
        patch.object(fsdp_turbo_impl, "get_device_name", return_value="npu"),
        patch.object(fsdp_turbo_impl, "get_torch_device", return_value=fake_device),
    ):
        grad_norm = engine.optimizer_step()

    assert grad_norm == pytest.approx(0.75)
    assert events == [("clip_grad_norm", 1.0), "optimizer.step"]
