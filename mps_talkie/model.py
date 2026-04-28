"""MPS-only Talkie transformer implementation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from mps_talkie.device import MPS_DTYPE, empty_cache, require_mps
from mps_talkie.tokenizer import IT_VOCAB_SIZE


ACTIVATION_CLAMP = 60_000.0


@dataclass
class GPTConfig:
    vocab_size: int = 65536
    n_layer: int = 40
    n_head: int = 40
    n_embd: int = 5120
    head_dim: int = 128
    max_seq_len: int = 2048


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos), dim=-1).type_as(x)


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    x = sanitize_activation(x)
    work = x.float()
    eps = torch.finfo(work.dtype).eps
    return (work * torch.rsqrt(work.pow(2).mean(dim=-1, keepdim=True) + eps)).type_as(x)


def sanitize_activation(x: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(
        x,
        nan=0.0,
        posinf=ACTIVATION_CLAMP,
        neginf=-ACTIVATION_CLAMP,
    ).clamp(min=-ACTIVATION_CLAMP, max=ACTIVATION_CLAMP)


def mps_causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    try:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    except RuntimeError:
        pass

    seq_len = q.shape[-2]
    scale = q.shape[-1] ** -0.5
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    mask = torch.ones(seq_len, seq_len, dtype=torch.bool, device=q.device).tril()
    scores = scores.masked_fill(~mask.view(1, 1, seq_len, seq_len), -torch.inf)
    probs = torch.softmax(scores, dim=-1).type_as(v)
    return torch.matmul(probs, v)


class HeadGain(nn.Module):
    def __init__(self, n_head: int):
        super().__init__()
        self.head_g = nn.Parameter(torch.ones(n_head))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.head_g.type_as(x).view(1, 1, -1, 1)


class WeightGain(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_g = nn.Parameter(torch.ones(1))

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        return w * self.w_g.type_as(w)


class ActGain(nn.Module):
    def __init__(self, init_value: float):
        super().__init__()
        self.a_g = nn.Parameter(torch.ones(1) * init_value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.a_g.type_as(x)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.head_dim
        n_state = config.n_embd
        self.attn_query = nn.Linear(n_state, n_state, bias=False)
        self.attn_key = nn.Linear(n_state, n_state, bias=False)
        self.attn_value = nn.Linear(n_state, n_state, bias=False)
        self.attn_resid = nn.Linear(n_state, n_state, bias=False)
        self.head_gain = HeadGain(config.n_head)

    def forward(self, x: torch.Tensor, cos_sin: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        batch, seq_len, _ = x.shape
        q = self.attn_query(x).view(batch, seq_len, self.n_head, self.head_dim)
        k = self.attn_key(x).view(batch, seq_len, self.n_head, self.head_dim)
        v = self.attn_value(x).view(batch, seq_len, self.n_head, self.head_dim)
        cos, sin = cos_sin
        q = rms_norm(apply_rotary_emb(q, cos, sin))
        k = rms_norm(apply_rotary_emb(k, cos, sin))
        q = self.head_gain(q)
        y = mps_causal_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        y = y.transpose(1, 2).contiguous().view_as(x)
        return self.attn_resid(y)


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        n_state = config.n_embd
        n_mlp = int(round(((8 / 3) * n_state) / 128) * 128)
        self.mlp_gate = nn.Linear(n_state, n_mlp, bias=False)
        self.mlp_linear = nn.Linear(n_state, n_mlp, bias=False)
        self.mlp_resid = nn.Linear(n_mlp, n_state, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp_resid(F.silu(self.mlp_gate(x)) * self.mlp_linear(x))


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.attn = CausalSelfAttention(config)
        self.attn_gain = ActGain((2 * config.n_layer) ** -0.5)
        self.mlp = MLP(config)
        self.mlp_gain = ActGain((2 * config.n_layer) ** -0.5)
        self.embed_skip = ActGain(0.0)

    def forward(self, e_x: torch.Tensor, x: torch.Tensor, cos_sin: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x = sanitize_activation(x + self.attn_gain(self.attn(rms_norm(x), cos_sin)))
        x = sanitize_activation(x + self.mlp_gain(self.mlp(rms_norm(x))))
        return sanitize_activation(x + self.embed_skip(e_x))


class TalkieMpsModel(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.device = torch.device("mps")
        self.embed = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.lm_head = nn.Parameter(torch.zeros(config.vocab_size, config.n_embd))
        self.lm_head_gain = WeightGain()
        cos, sin = self._precompute_rotary_embeddings(config.max_seq_len)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def _precompute_rotary_embeddings(self, seq_len: int, base: int = 1_000_000) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.embed.weight.device
        channel_range = torch.arange(0, self.config.head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / self.config.head_dim))
        positions = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(positions, inv_freq)
        cos = freqs.cos().to(MPS_DTYPE)[None, :, None, :]
        sin = freqs.sin().to(MPS_DTYPE)[None, :, None, :]
        return cos, sin

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        _, seq_len = input_ids.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len={self.config.max_seq_len}."
            )
        cos_sin = self.cos[:, :seq_len], self.sin[:, :seq_len]
        x = rms_norm(self.embed(input_ids))
        e_x = x
        for block in self.blocks:
            x = block(e_x, x, cos_sin)
        x = rms_norm(x)
        return F.linear(x[:, -1, :], self.lm_head_gain(self.lm_head)).float()


def load_checkpoint_mps(
    checkpoint_path: str,
    style: str = "base",
    max_seq_len: int = 2048,
) -> TalkieMpsModel:
    device = require_mps()
    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=False)
    except TypeError:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif "model" in ckpt:
        state_dict = ckpt["model"]
    else:
        state_dict = ckpt
    state_dict = {key.replace("_orig_mod.", ""): value for key, value in state_dict.items()}

    vocab_size = state_dict["embed.weight"].shape[0]
    target_vocab_size = IT_VOCAB_SIZE if style == "it" else vocab_size
    config = GPTConfig(vocab_size=vocab_size, max_seq_len=max_seq_len)

    cpu = torch.device("cpu")
    with torch.device("meta"):
        model = TalkieMpsModel(config)
    model.load_state_dict(state_dict, strict=True, assign=True)
    del ckpt, state_dict

    if target_vocab_size > vocab_size:
        model = _resize_embeddings_cpu(model, target_vocab_size)

    model.config.vocab_size = target_vocab_size
    model.cos, model.sin = model._precompute_rotary_embeddings(max_seq_len)
    model = model.to(dtype=MPS_DTYPE).to(device)
    model.device = device
    model.cos, model.sin = model._precompute_rotary_embeddings(max_seq_len)
    model.eval()
    empty_cache()
    return model


def _resize_embeddings_cpu(model: TalkieMpsModel, new_vocab_size: int) -> TalkieMpsModel:
    old_vocab_size, n_embd = model.embed.weight.shape
    if new_vocab_size <= old_vocab_size:
        return model
    new_embed = nn.Embedding(new_vocab_size, n_embd, device="cpu")
    new_embed.weight.data[:old_vocab_size] = model.embed.weight.data
    new_embed.weight.data[old_vocab_size:] = torch.randn(new_vocab_size - old_vocab_size, n_embd) * 0.02
    model.embed = new_embed

    old_lm_head = model.lm_head.data
    new_lm_head = torch.zeros(new_vocab_size, n_embd, device="cpu")
    new_lm_head[:old_vocab_size] = old_lm_head
    new_lm_head[old_vocab_size:] = torch.randn(new_vocab_size - old_vocab_size, n_embd) * 0.02
    model.lm_head = nn.Parameter(new_lm_head)
    return model
