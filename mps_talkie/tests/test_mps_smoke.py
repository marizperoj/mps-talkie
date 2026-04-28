"""Tiny MPS-only smoke tests for the standalone implementation."""

from __future__ import annotations

import pytest
import torch

from mps_talkie.model import GPTConfig, TalkieMpsModel
from mps_talkie.sampling import apply_top_k_top_p, sample_next_token


pytestmark = pytest.mark.skipif(
    not getattr(torch.backends, "mps", None) or not torch.backends.mps.is_available(),
    reason="MPS is required for mps_talkie tests",
)


def test_tiny_forward_on_mps_returns_logits() -> None:
    config = GPTConfig(
        vocab_size=32,
        n_layer=1,
        n_head=2,
        n_embd=16,
        head_dim=8,
        max_seq_len=8,
    )
    model = TalkieMpsModel(config).to(dtype=torch.bfloat16, device="mps").eval()
    model.cos, model.sin = model._precompute_rotary_embeddings(config.max_seq_len)
    tokens = torch.tensor([[1, 2, 3]], dtype=torch.long, device="mps")
    with torch.inference_mode():
        logits = model(tokens)
    assert logits.shape == (1, config.vocab_size)
    assert logits.device.type == "mps"


def test_sampling_filters_and_samples_on_mps() -> None:
    logits = torch.randn(2, 32, device="mps")
    filtered = apply_top_k_top_p(logits, top_k=8, top_p=0.9)
    next_tokens = sample_next_token(filtered, temperature=0.7)
    assert next_tokens.shape == (2,)
    assert next_tokens.device.type == "mps"
