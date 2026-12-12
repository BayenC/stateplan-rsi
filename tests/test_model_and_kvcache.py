import math

import pytest
import torch
from torch.nn import functional as F

from rsi_loop.model import ModelConfig, StatePlanTransformer


DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
PROMPTS = [[1, 7, 4], [1, 8, 9, 10, 4], [1, 4]]


@pytest.fixture(params=DEVICES)
def model(request):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        config = ModelConfig(d_model=32, n_heads=4, n_layers=2, d_ff=48)
        assert (config.vocab_size, config.max_seq_len) == (17, 64)
        network = StatePlanTransformer(config)
    return network.to(request.param).eval()


def left_padded(model):
    width = max(map(len, PROMPTS))
    device = model.embed.weight.device
    ids = torch.tensor([[0] * (width - len(p)) + p for p in PROMPTS], device=device)
    return ids, ids.ne(0)


@pytest.mark.parametrize("chunks", [(1, 1, 1), (2, 1)])
@torch.inference_mode()
def test_kv_cache_matches_full_forward_on_left_padded_prompts(model, chunks):
    prompts, prompt_mask = left_padded(model)
    device = prompts.device
    # A sampled PAD ID can still be a valid autoregressive token.
    continuations = torch.tensor([[5, 7, 6], [8, 0, 2], [9, 10, 11]], device=device)
    full_ids = torch.cat((prompts, continuations), dim=1)
    full_mask = torch.cat((prompt_mask, torch.ones_like(continuations, dtype=torch.bool)), dim=1)
    positions = (full_mask.long().cumsum(-1) - 1).clamp_min(0)
    full_logits, _ = model(full_ids, full_mask, positions)
    assert torch.isfinite(full_logits).all().item()

    offset = prompts.size(1)
    prefill, cache = model(prompts, prompt_mask, positions[:, :offset], use_cache=True)
    assert (prefill - full_logits[:, :offset]).abs().max().item() < 1e-4
    for width in chunks:
        end = offset + width
        cached_logits, cache = model(
            full_ids[:, offset:end], full_mask[:, :end], positions[:, offset:end],
            past_key_values=cache, use_cache=True,
        )
        assert (cached_logits - full_logits[:, offset:end]).abs().max().item() < 1e-4
        expected_shape = (len(PROMPTS), model.config.n_heads, end,
                          model.config.d_model // model.config.n_heads)
        assert len(cache) == model.config.n_layers
        assert all(key.shape == value.shape == expected_shape for key, value in cache)
        offset = end


@torch.inference_mode()
def test_rope_positions_ignore_padding_and_are_translation_invariant(model):
    padded, mask = left_padded(model)
    positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
    base, _ = model(padded, mask, positions)
    implicit, _ = model(padded, mask)
    offsets = torch.tensor([[11], [29], [47]], device=padded.device)
    shifted_positions = (positions + offsets).masked_fill(~mask, 91)
    shifted, _ = model(padded, mask, shifted_positions)

    torch.testing.assert_close(base, implicit, atol=1e-6, rtol=0)
    torch.testing.assert_close(base[mask], shifted[mask], atol=1e-5, rtol=0)
    for row, prompt in enumerate(PROMPTS):
        solo, _ = model(torch.tensor([prompt], device=padded.device))
        torch.testing.assert_close(base[row, mask[row]], solo[0], atol=1e-5, rtol=0)

    # Changing relative positions must affect the output, so ignoring position_ids fails.
    stretched, _ = model(padded, mask, positions * 7)
    assert (base[mask] - stretched[mask]).abs().max().item() > 1e-5


def test_batched_greedy_matches_single_prompts(model):
    completions, entropies = model.generate_batch(PROMPTS, 5, eos_id=2, pad_id=0)
    for prompt, completion, entropy in zip(PROMPTS, completions, entropies, strict=True):
        solo, solo_entropy = model.generate_batch([prompt], 5, eos_id=2, pad_id=0)
        assert completion == solo[0]
        assert entropy == pytest.approx(solo_entropy[0], abs=1e-5)
        assert 0 < entropy <= math.log(model.config.vocab_size)
        assert len(completion) == 5 or completion[-1] == 2


def test_top_p_retains_crossing_token_and_greedy_uses_argmax(model, monkeypatch):
    # Top two tokens have cumulative probability 0.85 at temperature 1.
    probs = torch.tensor([0.25, 0.15, 0.60], device=model.embed.weight.device)
    logits = F.pad(probs.log(), (0, model.config.vocab_size - 3), value=-100.0)

    def fixed_forward(ids, *args, **kwargs):
        return logits.expand(*ids.shape, -1), None

    monkeypatch.setattr(model, "forward", fixed_forward)
    generator = torch.Generator().manual_seed(123)
    greedy, _ = model.generate_batch(PROMPTS, 1, eos_id=2, pad_id=0, top_p=0.01)
    assert greedy == [[2]] * len(PROMPTS)
    draws, _ = model.generate_batch([PROMPTS[0]] * 64, 1, eos_id=2, pad_id=0,
                                    temperature=1.0, top_p=0.55, generator=generator)
    assert {token for (token,) in draws} == {2}
    generator.manual_seed(123)
    draws, _ = model.generate_batch([PROMPTS[0]] * 64, 1, eos_id=2, pad_id=0,
                                    temperature=1.0, top_p=0.70, generator=generator)
    assert {token for (token,) in draws} == {0, 2}
    generator.manual_seed(123)
    repeated, _ = model.generate_batch([PROMPTS[0]] * 64, 1, eos_id=2, pad_id=0,
                                       temperature=1.0, top_p=0.70, generator=generator)
    assert draws == repeated


def test_generation_stops_per_row_and_averages_unscaled_entropy(model, monkeypatch):
    device = model.embed.weight.device
    logits_by_step = torch.zeros((2, 2, model.config.vocab_size), device=device)
    logits_by_step[0, 0, 2] = 3
    logits_by_step[0, 1, 7] = 2
    logits_by_step[1, 0, 8] = 4
    logits_by_step[1, 1, 2] = 5
    steps = iter(logits_by_step)

    def fixed_forward(ids, *args, **kwargs):
        return next(steps)[:, None, :].expand(-1, ids.size(1), -1), None

    monkeypatch.setattr(model, "forward", fixed_forward)
    outputs, entropies = model.generate_batch(
        PROMPTS[:2], 5, eos_id=2, pad_id=0, temperature=0.5, top_p=0.01,
        generator=torch.Generator().manual_seed(42),
    )
    assert outputs == [[2], [7, 2]]
    logp = logits_by_step.log_softmax(-1)
    expected = -(logp.exp() * logp).sum(-1)
    assert entropies == pytest.approx([expected[0, 0].item(), expected[:, 1].mean().item()])


def test_compute_token_logprobs_masks_shifted_targets_and_preserves_sampled_pad(model):
    device = model.embed.weight.device
    ids = torch.tensor([[0, 1, 4, 5, 0, 2], [1, 8, 4, 7, 2, 0]], device=device)
    attention = torch.tensor([[0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0]],
                             dtype=torch.bool, device=device)
    completion = torch.tensor([[0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1]],
                              dtype=torch.bool, device=device)
    logprobs, entropies = model.compute_token_logprobs(ids, attention, completion)
    valid = torch.tensor([[0, 0, 1, 1, 1], [0, 0, 1, 1, 0]], dtype=torch.bool, device=device)
    assert logprobs.shape == entropies.shape == valid.shape
    assert torch.count_nonzero(logprobs[~valid]).item() == 0
    assert torch.count_nonzero(entropies[~valid]).item() == 0

    for row, col in valid.nonzero().tolist():
        prefix = ids[row:row + 1, :col + 1]
        prefix_mask = attention[row:row + 1, :col + 1]
        logits, _ = model(prefix, prefix_mask)
        expected = logits[0, -1].log_softmax(-1)
        torch.testing.assert_close(logprobs[row, col], expected[ids[row, col + 1]])
        torch.testing.assert_close(entropies[row, col], -(expected.exp() * expected).sum())
    assert logprobs[0, 3].item() < 0  # ID 0 is valid at this completion position.
