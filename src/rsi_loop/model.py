"""Small causal RegVM decoder. Cache entries contain rotated keys and raw values."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 17
    d_model: int = 192
    n_layers: int = 4
    n_heads: int = 6
    d_ff: int = 512
    max_seq_len: int = 64
    rope_theta: float = 10000.0
    pad_id: int = 0


class _RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        scaled = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        return scaled.to(x.dtype) * self.weight


def _rotate(x, cos, sin):
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2)


class _Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.attn_norm = _RMSNorm(cfg.d_model)
        self.ff_norm = _RMSNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.gate_up = nn.Linear(cfg.d_model, 2 * cfg.d_ff, bias=False)
        self.down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x, cos, sin, bias, past):
        batch, length, width = x.shape
        qkv = self.qkv(self.attn_norm(x)).reshape(batch, length, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        scores = (q @ k.transpose(-1, -2)).float() * (self.head_dim ** -0.5)
        weights = (scores + bias).softmax(-1).to(v.dtype)
        context = (weights @ v).transpose(1, 2).reshape(batch, length, width)
        x = x + self.out(context)
        gate, up = self.gate_up(self.ff_norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up), (k, v)


def _sample(logits, temperature, top_p, generator):
    if temperature == 0:
        return logits.argmax(-1)
    centered = logits - logits.amax(dim=-1, keepdim=True)
    probs = (centered / temperature).softmax(-1)
    if top_p < 1:
        values, order = probs.sort(descending=True)
        # Retain the first token crossing the threshold.
        values = values.masked_fill(values.cumsum(-1) - values >= top_p, 0)
        probs = torch.zeros_like(probs).scatter(-1, order, values)
    sample_device = generator.device if generator is not None else probs.device
    draw = torch.multinomial(probs.to(sample_device), 1, generator=generator)
    return draw.squeeze(-1).to(logits.device)


class RegVMTransformer(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        cfg = self.config = config or ModelConfig()
        if min(cfg.n_heads, cfg.d_model, cfg.n_layers, cfg.d_ff, cfg.max_seq_len) < 1:
            raise ValueError("model dimensions must be positive")
        if cfg.d_model % (2 * cfg.n_heads):
            raise ValueError("each attention head needs an even rotary dimension")
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(_Block(cfg) for _ in range(cfg.n_layers))
        self.norm = _RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        for parameter in self.parameters():
            if parameter.ndim > 1:
                nn.init.normal_(parameter, std=0.02)
        head_dim = cfg.d_model // cfg.n_heads
        inv_freq = cfg.rope_theta ** (-torch.arange(0, head_dim, 2).float() / head_dim)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, input_ids, attention_mask=None, position_ids=None, past_key_values=None,
                use_cache=False):
        """Return (logits, cache or None). A supplied mask covers past and current keys."""
        batch, width = input_ids.shape
        past_len = 0
        if past_key_values is not None:
            if len(past_key_values) != len(self.blocks):
                raise ValueError("expected one cache entry per layer")
            past_len = past_key_values[0][0].shape[2]
        total = past_len + width
        if not width or total > self.config.max_seq_len:
            raise ValueError(f"sequence length outside context window: {total}")
        if attention_mask is None:
            attention_mask = input_ids.ne(self.config.pad_id)
            attention_mask = F.pad(attention_mask, (past_len, 0), value=True)
        if attention_mask.shape != (batch, total):
            raise ValueError("attention_mask must cover the full cached prefix and new tokens")
        valid = attention_mask.bool()
        if position_ids is None:
            position_ids = (valid.long().cumsum(-1) - 1).clamp_min(0)[:, -width:]
        if position_ids.shape not in ((batch, width), (1, width)):
            raise ValueError("expected position_ids for the current input tokens")
        angles = position_ids.float().unsqueeze(-1) * self.inv_freq
        x = self.embed(input_ids)
        cos = angles.cos().unsqueeze(1).to(x.dtype)
        sin = angles.sin().unsqueeze(1).to(x.dtype)
        keys = torch.arange(total, device=x.device)
        allowed = (keys <= keys[past_len:, None]) & valid[:, None, :]
        # Give a fully masked row its own diagonal. Pad keys remain hidden from real queries.
        allowed = allowed | (~allowed.any(-1, keepdim=True) & (keys == keys[past_len:, None]))
        bias = torch.zeros_like(allowed, dtype=torch.float32).masked_fill_(~allowed, -1e30)
        cache = [] if use_cache else None
        for i, block in enumerate(self.blocks):
            past = None if past_key_values is None else past_key_values[i]
            x, kv = block(x, cos, sin, bias[:, None], past)
            if use_cache:
                cache.append(kv)
        return self.lm_head(self.norm(x)), tuple(cache) if use_cache else None

    @torch.no_grad()
    def generate_batch(self, prompt_ids_list, max_new_tokens, eos_id, pad_id, temperature=0.0,
                       top_p=1.0, generator=None):
        if max_new_tokens < 0 or not math.isfinite(temperature) or temperature < 0 or not 0 < top_p <= 1:
            raise ValueError("invalid generation length, temperature, or top_p")
        batch = len(prompt_ids_list)
        outputs = [[] for _ in range(batch)]
        if not batch:
            return outputs, []
        lengths = [len(p) for p in prompt_ids_list]
        width = max(lengths)
        if not min(lengths) or width + max(0, max_new_tokens - 1) > self.config.max_seq_len:
            raise ValueError("empty prompt or generation exceeds context window")
        if not max_new_tokens:
            return outputs, [0.0] * batch
        device = self.embed.weight.device
        ids = torch.tensor([[pad_id] * (width - len(p)) + list(p) for p in prompt_ids_list],
                           device=device)
        positions = torch.tensor(lengths, device=device)
        mask = torch.arange(width, device=device) >= width - positions[:, None]
        pos_ids = (mask.long().cumsum(-1) - 1).clamp_min(0)
        active = torch.ones(batch, device=device, dtype=torch.bool)
        entropy_sum = torch.zeros(batch, device=device)
        cache = None
        generated = []
        for _ in range(max_new_tokens):
            logits, cache = self(ids, mask, pos_ids, cache, use_cache=True)
            logits = logits[:, -1].float()
            logp = F.log_softmax(logits, -1)
            entropy_sum -= (logp.exp() * logp).sum(-1) * active
            token = _sample(logits, temperature, top_p, generator)
            token = torch.where(active, token, pad_id)
            generated.append(token)
            active = active & token.ne(eos_id)
            if not active.any().item():
                break
            ids = token[:, None]
            mask = torch.cat((mask, active[:, None]), -1)
            pos_ids = positions[:, None]
            positions = positions + active.long()
        for i, row in enumerate(torch.stack(generated, dim=1).tolist()):
            outputs[i] = row[:row.index(eos_id) + 1] if eos_id in row else row
        return outputs, [entropy / len(seq) for entropy, seq in zip(entropy_sum.tolist(), outputs)]

    def compute_token_logprobs(self, full_ids, attention_mask, completion_mask):
        """Return [B,T-1] tensors with zeros outside valid completion targets."""
        logits, _ = self(full_ids[:, :-1], attention_mask[:, :-1])
        logp = F.log_softmax(logits.float(), dim=-1)
        targets = full_ids[:, 1:, None]
        valid = completion_mask[:, 1:].bool() & attention_mask[:, 1:].bool()
        selected = logp.gather(-1, targets).squeeze(-1)
        entropy = -(logp.exp() * logp).sum(-1)
        return selected.masked_fill(~valid, 0), entropy.masked_fill(~valid, 0)


StatePlanTransformer = RegVMTransformer
