# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Independent mathematical checks for Bypass updates."""

import copy
import math
import weakref
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from modelopt.torch.distill import BypassConfig
from modelopt.torch.distill._bypass_capture import (
    _MSE_CHUNK_ELEMENTS,
    BypassUnit,
    ModuleBypassAdapter,
    mse_statistics,
    validate_unit_ownership,
)
from modelopt.torch.distill._bypass_optimizer import Lion, learning_rate
from modelopt.torch.distill._bypass_parallel import BypassMeshContext
from modelopt.torch.distill._bypass_runtime import DistributedBypassRuntime
from modelopt.torch.distill.plugins.transformers.bypass import TransformersBypassAdapter
from modelopt.torch.distill.plugins.transformers.output_head import bypass_head_context
from modelopt.torch.distill.plugins.transformers.packing import document_batches
from modelopt.torch.quantization.nn import TensorQuantizer


@pytest.mark.parametrize("invalid_kind", ["missing", "scalar", "scalar_tuple"])
@pytest.mark.parametrize("input_name", ["inputs_embeds", "hidden_states"])
def test_optional_unset_inputs_preserve_batch_size_and_sequence_budget(input_name, invalid_kind):
    batch = {"input_ids": None, "inputs_embeds": None, "cache_position": torch.arange(3)}
    batch[input_name] = torch.randn(2, 3, 4)
    adapter = ModuleBypassAdapter()
    assert adapter.batch_size(batch) == 2
    for budget in (3, 4):
        adapter.validate_batch(batch, BypassConfig(sequence_length=budget))
    with pytest.raises(ValueError, match="sequence_length"):
        adapter.validate_batch(batch, BypassConfig(sequence_length=2))
    # Custom keyword inputs use the same primary input as batch_size.
    with pytest.raises(ValueError, match="sequence_length"):
        adapter.validate_batch({"x": batch[input_name]}, BypassConfig(sequence_length=2))
    assert all(item[input_name].shape == (1, 3, 4) for item in adapter.microbatches(batch, 1))
    del batch["cache_position"]
    batch[input_name] = None if invalid_kind == "missing" else torch.tensor(0)
    invalid = (torch.tensor(0),) if invalid_kind == "scalar_tuple" else batch
    with pytest.raises(ValueError):
        adapter.validate_batch(invalid, BypassConfig(sequence_length=3))
    with pytest.raises(ValueError):
        adapter.batch_size(invalid)


def test_replay_snapshot_keeps_repeated_tensor_arguments_coupled():
    class Coupled(torch.nn.Module):
        def forward(self, left, *, right, projection):
            left.add_(1)
            return projection(right) * 3

    inputs = torch.ones(2, 3)
    projection = torch.nn.Linear(3, 3, bias=False)
    args, kwargs = ModuleBypassAdapter().snapshot_inputs(
        (inputs,), {"right": inputs, "projection": projection}
    )
    model = Coupled()
    expected = model(inputs, right=inputs, projection=projection)
    actual = model(*args, **kwargs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.sum().backward()
    torch.testing.assert_close(projection.weight.grad, torch.full_like(projection.weight, 12))


def test_bypass_config_rejects_unreproducible_seed():
    assert BypassConfig(seed=2**64 - 1).seed == 2**64 - 1
    with pytest.raises(ValueError):
        BypassConfig(seed=2**64)


def test_ordinary_adapter_refuses_logical_layer_selection():
    model = torch.nn.Sequential(torch.nn.Linear(1, 1))
    config = BypassConfig(modules=["0"], layer_indices=[0])
    with pytest.raises(ValueError, match="decoder-aware"):
        ModuleBypassAdapter().resolve_units(model, model, config)


@pytest.mark.parametrize("chunk_elements", [1 << 16, 1 << 24])
def test_masked_mse_keeps_narrow_saved_activations_and_fp32_vjp(monkeypatch, chunk_elements):
    monkeypatch.setitem(_MSE_CHUNK_ELEMENTS, "cpu", chunk_elements)
    torch.manual_seed(18)
    prediction = torch.randn(2, 513, 257, dtype=torch.bfloat16, requires_grad=True)
    target = torch.randn_like(prediction, requires_grad=True)
    mask = torch.arange(513).expand(2, -1) % 3 != 0
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(
        lambda value: saved.append((value.numel(), value.dtype)) or value, lambda value: value
    ):
        actual, count = mse_statistics(prediction, target, mask)
    expected = torch.where(mask[..., None], prediction.float() - target.float(), 0).square().sum()
    torch.testing.assert_close(actual, expected)
    assert count == mask.sum() * 257
    actual_gradients = torch.autograd.grad(actual, (prediction, target))
    expected_gradients = torch.autograd.grad(expected, (prediction, target))
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=0, atol=0)
    assert (prediction.numel(), torch.float32) not in saved

    prediction = torch.empty(2, 3, 0, dtype=torch.bfloat16, requires_grad=True)
    target = torch.empty_like(prediction, dtype=torch.float32, requires_grad=True)
    loss, count = mse_statistics(prediction, target, torch.ones(2, 3, dtype=torch.bool))
    assert loss == count == 0
    for gradient in torch.autograd.grad(loss, (prediction, target)):
        assert gradient.shape == prediction.shape and gradient.numel() == 0
    try:
        # The native CUDA helper is optional for the CPU loss fallback.
        from modelopt.torch.kernels.quantization.repair import masked_mse_sum
    except ImportError as exc:
        if not (exc.name or "").startswith("triton"):
            raise
    else:
        with pytest.raises(ValueError):
            masked_mse_sum(prediction, target)


@pytest.mark.parametrize(("training", "fail"), [(True, False), (False, False), (True, True)])
def test_teacher_stream_leaves_replay_grad_mode_to_consumer(training, fail):
    teacher = torch.nn.Sequential(torch.nn.Linear(3, 2, bias=False))
    student = copy.deepcopy(teacher)
    with torch.no_grad():
        teacher[0].weight.fill_(0.25)
        student[0].weight.fill_(0.5)
    adapter = ModuleBypassAdapter()
    inputs = torch.arange(6.0).reshape(2, 3).requires_grad_()
    seen = []

    def consume(unit, record):
        assert not torch.is_grad_enabled()
        assert not record.target.requires_grad and not record.args[0].requires_grad
        with torch.set_grad_enabled(training):
            prediction = adapter.replay(student[0], record)
            loss = (prediction - record.target).square().sum()
            assert loss.requires_grad == training
            if training:
                loss.backward()
        seen.append(unit.name)
        if fail:
            raise RuntimeError("consumer failed")

    with pytest.raises(RuntimeError, match="consumer failed") if fail else nullcontext():
        adapter.teacher_microbatch(teacher, [BypassUnit("0", "0", "0")], inputs, consume)
    assert seen == ["0"]
    assert teacher[0].weight.grad is None and inputs.grad is None
    assert (student[0].weight.grad is not None) == training
    assert not teacher[0]._forward_hooks and not teacher[0]._forward_pre_hooks


@pytest.mark.parametrize(
    "sharing",
    [
        "valid",
        "empty",
        "missing",
        "overlap",
        "tensor",
        "storage",
        "buffer",
        "quantizer",
        "teacher_tied",
        "teacher_module",
        "teacher_storage",
        "router",
    ],
)
def test_capture_boundary_ownership_is_checked_before_replay(sharing):
    student = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    teacher = copy.deepcopy(student)
    units = [BypassUnit("0", "0", "0")]
    if sharing == "empty":
        units = []
    elif sharing == "missing":
        units = [BypassUnit("missing", "missing", "0")]
    elif sharing == "overlap":
        units += [BypassUnit("root", "", "")]
    elif sharing == "tensor":
        student[1].weight = student[0].weight
    elif sharing == "storage":
        student[1].weight = torch.nn.Parameter(student[0].weight.detach())
    elif sharing == "buffer":
        state = torch.ones(4)
        student[0].register_buffer("state", state)
        student[1].register_buffer("state", state.view(4))
    elif sharing == "quantizer":
        quantizer = TensorQuantizer()
        student[0].add_module("input_quantizer", quantizer)
        student[1].add_module("input_quantizer", quantizer)
    elif sharing == "teacher_tied":
        # The frozen teacher may tie weights between boundaries.
        teacher[1].weight = teacher[0].weight
        units += [BypassUnit("1", "1", "1")]
    elif sharing == "teacher_module":
        teacher[1] = teacher[0] = torch.nn.Identity()
        units += [BypassUnit("1", "1", "1")]
    elif sharing == "teacher_storage":
        student[0].weight = torch.nn.Parameter(teacher[0].weight.detach())
    elif sharing == "router":
        student = torch.nn.ModuleDict(
            {"experts": torch.nn.ModuleList([torch.nn.Linear(4, 4)]), "gate": torch.nn.Linear(4, 4)}
        )
        teacher = copy.deepcopy(student)
        units = [BypassUnit("gate", "gate", "gate")]
    before = tuple(
        (name, id(value)) for name, value in student.named_parameters(remove_duplicate=False)
    )
    with nullcontext() if sharing in ("valid", "teacher_tied") else pytest.raises(ValueError):
        validate_unit_ownership(student, teacher, units)
    assert (
        tuple((name, id(value)) for name, value in student.named_parameters(remove_duplicate=False))
        == before
    )


def test_lion_conflicting_gradients_and_effective_schedule():
    parameter = torch.nn.Parameter(torch.tensor([1.0, -1.0]))
    optimizer = Lion([parameter], lr=0.001)
    parameter.grad = torch.tensor([2.0, -4.0])
    optimizer.step()
    torch.testing.assert_close(parameter, torch.tensor([0.999, -0.999]))
    torch.testing.assert_close(optimizer.state[parameter]["exp_avg"], torch.tensor([0.02, -0.04]))
    parameter.grad = torch.tensor([-0.1, 0.1])
    optimizer.step()
    torch.testing.assert_close(parameter, torch.tensor([0.998, -0.998]))
    torch.testing.assert_close(
        optimizer.state[parameter]["exp_avg"], torch.tensor([0.0188, -0.0386])
    )
    config = BypassConfig(num_steps=23, max_lr=0.001, warmup_fraction=0.1)
    last = 0.001 * (1 + math.cos(math.pi * 0.95)) / 2
    for step, expected in {1: 0.001 / 3, 3: 0.001, 4: 0.001, 14: 0.0005, 23: last}.items():
        assert learning_rate(config, step) == pytest.approx(expected, abs=1e-12)
    # Every update, including the only one, trains with a nonzero learning rate.
    assert learning_rate(BypassConfig(num_steps=1, warmup_fraction=0), 1) == 0.001


def test_packed_attention_refuses_backends_without_block_masks():
    model = torch.nn.Linear(1, 1)
    model.config = SimpleNamespace(_attn_implementation="flash_attention_2")
    batch = {"input_ids": torch.tensor([[1, 2, 3]]), "_packed_seq_ids": torch.tensor([[1, 1, 2]])}
    adapter = object.__new__(TransformersBypassAdapter)
    with pytest.raises(ValueError, match="attention backend"):
        adapter.prepare_batch(model, batch)


@pytest.mark.parametrize("kind", ["none", "boolean", "additive"])
def test_packed_attention_preserves_stronger_masks_and_positive_biases(kind):
    model = torch.nn.Linear(1, 1)
    model.config = SimpleNamespace(_attn_implementation="sdpa")
    batch = {"input_ids": torch.tensor([[1, 2, 3]]), "_packed_seq_ids": torch.tensor([[1, 1, 2]])}
    smallest = torch.finfo(torch.float32).min
    expected = [[0, smallest, smallest], [0, 0, smallest], [smallest, smallest, 0]]
    if kind == "boolean":
        # Query 1 -> key 0 is inside one document: only the caller's mask blocks it.
        batch["attention_mask"] = torch.tensor(
            [[[[True, True, False], [False, True, True], [False, True, True]]]]
        )
        expected[0][2] = expected[1][0] = expected[2][0] = float("-inf")
    elif kind == "additive":
        batch["attention_mask"] = torch.tensor(
            [[[[0.5, 1, float("-inf")], [float("-inf"), -0.5, 0], [float("-inf"), 0, 2]]]]
        )
        expected = [
            [0.5, smallest, float("-inf")],
            [float("-inf"), -0.5, smallest],
            [float("-inf"), smallest, 2],
        ]
    adapter = object.__new__(TransformersBypassAdapter)
    actual = adapter.prepare_batch(model, batch)["attention_mask"]
    torch.testing.assert_close(actual, torch.tensor([[expected]]), rtol=0, atol=0)


def test_packed_eager_attention_refuses_valid_queries_without_keys():
    model = torch.nn.Linear(1, 1)
    model.config = SimpleNamespace(_attn_implementation="eager")
    batch = {"input_ids": torch.tensor([[1, 2]]), "_packed_seq_ids": torch.tensor([[1, 1]])}
    adapter = object.__new__(TransformersBypassAdapter)
    causal = torch.ones(1, 1, 2, 2, dtype=torch.bool).tril_()
    adapter.prepare_batch(model, {**batch, "attention_mask": causal})
    # Query 0 keeps only future key 1, which the packed causal intersection removes.
    future = torch.tensor([[[[False, True], [True, True]]]])
    with pytest.raises(ValueError, match="without keys"):
        adapter.prepare_batch(model, {**batch, "attention_mask": future})


@pytest.mark.parametrize("accelerate_hook", [False, True])
def test_thinker_without_a_use_cache_argument_keeps_outer_hooks(accelerate_hook):
    model = torch.nn.Module()
    model.thinker = torch.nn.Linear(1, 1)
    calls = []
    model.register_forward_hook(lambda *_: calls.append(1))
    if accelerate_hook:
        hooks = pytest.importorskip("accelerate.hooks")

        class Placement(hooks.ModelHook):
            def pre_forward(self, module, *args, **kwargs):
                calls.append("pre")
                return args, kwargs

        hooks.add_hook_to_module(model, Placement())
        wrapper, wrapped = model.forward, model._old_forward
    inputs = torch.ones(2, 1)
    adapter = object.__new__(TransformersBypassAdapter)
    actual = adapter.forward_teacher(model, (inputs,), {})
    torch.testing.assert_close(actual, model.thinker(inputs), rtol=0, atol=0)
    assert calls == (["pre", 1] if accelerate_hook else [1])
    if accelerate_hook:
        assert model.forward is wrapper and model._old_forward is wrapped


def test_selected_output_head_alias_keeps_native_logits():
    model = torch.nn.Module()
    model.lm_head = torch.nn.Linear(2, 3)
    model.output_projection = model.lm_head
    model.get_output_embeddings = lambda: model.lm_head
    adapter = object.__new__(TransformersBypassAdapter)
    adapter._model_facts = weakref.WeakKeyDictionary()
    facts = adapter._facts(model)
    hidden = torch.ones(1, 2)
    for paths in (facts.head_paths, None):
        unit = BypassUnit("head", "output_projection", "output_projection")
        with bypass_head_context(model, [unit], facts.head, head_paths=paths):
            assert model.output_projection(hidden).shape[-1] == 3


@pytest.mark.parametrize("axes", [(), (3,)])
def test_packed_documents_slice_shared_position_rows(axes):
    batch = {
        "input_ids": torch.arange(8).view(2, 4),
        "_packed_seq_ids": torch.tensor([[1, 1, 2, 2], [1, 1, 2, 2]]),
        "position_ids": torch.tensor([[0, 1, 0, 1]]).expand(*axes, 1, 4),
    }
    documents = document_batches(batch)
    assert len(documents) == 4
    for document in documents:
        torch.testing.assert_close(
            document["position_ids"], torch.tensor([[0, 1]]).expand(*axes, 1, 2)
        )


@pytest.mark.parametrize("packed", [False, True])
def test_hf_refuses_ambiguous_floating_2d_attention_mask(packed):
    model = torch.nn.Linear(1, 1)
    model.config = SimpleNamespace(_attn_implementation="sdpa")
    batch = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.tensor([[0.0, 0.0, float("-inf")]]),
        "valid_mask": torch.ones(1, 3, dtype=torch.bool),
    }
    if packed:
        batch["_packed_seq_ids"] = torch.tensor([[1, 1, 2]])
        del batch["valid_mask"]
    adapter = object.__new__(TransformersBypassAdapter)
    for microbatch in adapter.microbatches(batch, 1):
        with pytest.raises(ValueError, match="2D attention mask"):
            adapter.prepare_batch(model, microbatch)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("scale", [333.0, 1e-5])
def test_gradient_clipping_reduces_low_precision_fields_in_fp32(dtype, strided, scale):
    gradient = torch.linspace(0.7, 1.3, 512, dtype=dtype).reshape(16, 32) * scale
    if strided:
        gradient = gradient.t()
    parameter = torch.nn.Parameter(torch.empty_like(gradient))
    parameter.grad = gradient.clone(memory_format=torch.preserve_format)
    expected_norm = torch.linalg.vector_norm(gradient.float())
    max_norm = expected_norm.item() / 7
    expected = (gradient.float() * (max_norm / (expected_norm + 1e-6))).to(dtype)
    runtime = DistributedBypassRuntime(BypassMeshContext(device_mesh=None), BypassConfig())
    actual_norm = runtime.clip_gradients([parameter], max_norm)
    torch.testing.assert_close(actual_norm, expected_norm, rtol=1e-6, atol=0)
    torch.testing.assert_close(parameter.grad, expected)
