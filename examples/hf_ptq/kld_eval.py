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

"""Conditional top-k KL between the original and the quantized model, for ``hf_ptq.py --kld_eval``.

``collect_reference`` runs on the original model before calibration and keeps, in host memory,
its greedy continuations and its top-k log-probabilities at evenly spaced positions.
``score`` runs on the quantized model and returns KL(original || quantized) in nats with both
distributions renormalized over those top-k tokens, averaged within each prompt and then across
prompts. Probability the quantized model moves outside the top-k set does not count.
"""

import inspect
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import GenerationConfig


@dataclass
class _Sample:
    prompt: list[int]
    continuation: list[int]
    positions: list[int]
    ids: torch.Tensor  # int32 (positions, top_k): the original model's most likely tokens
    log_p: torch.Tensor  # float32 (positions, top_k): their log-probabilities, renormalized


def load_prompts(model, tokenizer, dataset, num_examples, max_new_tokens):
    """Chat-template the ``messages`` of the first ``num_examples`` rows of the ``test`` split."""
    # Deferred: hf_ptq imports this module on every run, and only --kld_eval needs `datasets`.
    from datasets import load_dataset

    text_config = getattr(model.config, "text_config", model.config)
    context_limit = getattr(text_config, "max_position_embeddings", None)
    rows = load_dataset(dataset, split="test")
    if num_examples > len(rows):
        raise ValueError(f"--kld_num_examples {num_examples} exceeds the {len(rows)} rows.")
    prompts = []
    for index, row in enumerate(rows.select(range(num_examples))):
        prompt = tokenizer.apply_chat_template(
            row["messages"], tokenize=True, add_generation_prompt=True, return_dict=False
        )
        # Truncating a prompt would score a different task, so refuse instead.
        if context_limit and len(prompt) + max_new_tokens > context_limit:
            raise ValueError(
                f"Prompt {index} has {len(prompt)} tokens; with --kld_max_new_tokens "
                f"{max_new_tokens} it exceeds the model's context of {context_limit}."
            )
        prompts.append(prompt)
    return prompts


def spaced_positions(length, count):
    """``count`` evenly spaced indices into ``range(length)``, both ends included."""
    take = min(length, count) if count else length
    return [0] if take == 1 else [i * (length - 1) // (take - 1) for i in range(take)]


# no_grad, not inference_mode: buffers a forward caches (e.g. rotary tables) must stay usable by
# calibration methods that backpropagate.
@torch.no_grad()
def collect_reference(
    model,
    prompts,
    *,
    pad_token_id,
    max_new_tokens,
    generation_batch_size,
    top_k,
    score_tokens,
    seed,
):
    """Generate the original model's continuations and keep its top-k log-probabilities."""
    model.eval()
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [] if eos is None else [eos])
    # One plain greedy continuation per prompt, whatever the model's generation config sets: no
    # beams, sampling or logits processors such as repetition_penalty. Only EOS carries over.
    generation = GenerationConfig(
        do_sample=False,
        num_beams=1,
        num_return_sequences=1,
        return_dict_in_generate=False,
        max_new_tokens=max_new_tokens,
        eos_token_id=eos,
        pad_token_id=pad_token_id,
    )
    reference = []
    devices = list(range(torch.cuda.device_count()))
    # Fork the RNG so the seed does not change what calibration draws next.
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        for start in range(0, len(prompts), generation_batch_size):
            batch = prompts[start : start + generation_batch_size]
            for prompt, tokens in zip(batch, _generate(model, batch, generation, pad_token_id)):
                end = next((i + 1 for i, t in enumerate(tokens) if t in eos_ids), len(tokens))
                continuation = tokens[:end]
                positions = spaced_positions(len(continuation), score_tokens)
                logits = _logits(model, prompt, continuation, positions)
                values, ids = logits.topk(min(top_k, logits.shape[-1]), dim=-1)
                reference.append(
                    _Sample(
                        prompt,
                        continuation,
                        positions,
                        ids.to("cpu", torch.int32),
                        F.log_softmax(values.float(), dim=-1).cpu(),
                    )
                )
                del logits, values, ids
    return reference


@torch.no_grad()
def score(model, reference):
    """Return the mean conditional top-k KL(original || model) in nats over the reference's prompts."""
    model.eval()
    total = torch.zeros((), dtype=torch.float32)
    for sample in reference:
        logits = _logits(model, sample.prompt, sample.continuation, sample.positions)
        ids = sample.ids.to(logits.device, torch.long)
        # Gather before upcasting: a float32 copy of the full-vocabulary rows is not needed.
        log_q = F.log_softmax(logits.gather(-1, ids).float(), dim=-1)
        log_p = sample.log_p.to(logits.device)
        kl = F.kl_div(log_q, log_p, log_target=True, reduction="sum") / len(sample.positions)
        # Accumulate on the logits' device; one host sync at the end, not one per prompt.
        total = total.to(kl.device) + kl
        del logits
    result = (total / len(reference)).item()
    if not math.isfinite(result):
        raise ValueError("Non-finite KL: the quantized model produced non-finite logits.")
    return result


def _generate(model, prompts, generation, pad_token_id):
    """Greedy continuations of left-padded prompts, as token lists without the prompt."""
    device = model.get_input_embeddings().weight.device
    width = max(len(p) for p in prompts)
    input_ids = torch.full((len(prompts), width), pad_token_id, device=device)
    attention_mask = torch.zeros_like(input_ids)
    for row, prompt in enumerate(prompts):
        input_ids[row, width - len(prompt) :] = torch.tensor(prompt, device=device)
        attention_mask[row, width - len(prompt) :] = 1
    # generate() fills every option left unset in `generation` from model.generation_config, so
    # swap that out for the call; otherwise the shipped logits processors would still apply.
    shipped = model.generation_config
    model.generation_config = generation
    try:
        sequences = model.generate(
            input_ids=input_ids, attention_mask=attention_mask, generation_config=generation
        )
    finally:
        model.generation_config = shipped
    # The caller pairs rows with prompts by position, so anything else would mispair silently.
    if not isinstance(sequences, torch.Tensor) or sequences.shape[0] != len(prompts):
        raise RuntimeError(
            f"generate returned {type(sequences).__name__} with {len(sequences)} rows for "
            f"{len(prompts)} prompts; --kld_eval needs one greedy continuation per prompt."
        )
    return sequences[:, width:].tolist()


def _logits(model, prompt, continuation, positions):
    """Logits that predict ``continuation[p]`` for each ``p`` in ``positions``, unpadded."""
    device = model.get_input_embeddings().weight.device
    input_ids = torch.tensor([prompt + continuation[:-1]], device=device)
    kwargs = {}
    if "logits_to_keep" in inspect.signature(model.forward).parameters:
        kwargs["logits_to_keep"] = len(continuation)
    logits = model(input_ids=input_ids, use_cache=False, **kwargs).logits[0, -len(continuation) :]
    return logits[torch.tensor(positions, device=logits.device)]
