"""MPS-safe sampling utilities."""

from __future__ import annotations

import torch


def apply_top_k_top_p(
    logits: torch.Tensor,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    if top_k is not None and top_k > 0:
        k = min(top_k, logits.shape[-1])
        values, _ = torch.topk(logits, k=k, dim=-1)
        threshold = values[..., -1, None]
        logits = torch.where(logits < threshold, torch.full_like(logits, -torch.inf), logits)

    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, dim=-1, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        remove = cumulative > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        original_remove = torch.zeros_like(remove)
        original_remove.scatter_(-1, sorted_indices, remove)
        logits = torch.where(original_remove, torch.full_like(logits, -torch.inf), logits)

    return logits


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.7,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    logits = logits.float()
    logits = torch.nan_to_num(
        logits,
        nan=-torch.inf,
        posinf=torch.finfo(logits.dtype).max,
        neginf=-torch.inf,
    )
    if temperature <= 0:
        return torch.argmax(logits, dim=-1)
    logits = logits / temperature
    logits = apply_top_k_top_p(logits, top_k=top_k, top_p=top_p)
    probs = torch.softmax(logits, dim=-1)
    probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
    bad_rows = probs.sum(dim=-1) <= 0
    if bad_rows.any().item():
        fallback = torch.argmax(logits, dim=-1)
        sampled = torch.multinomial(
            torch.where(
                bad_rows[:, None],
                torch.zeros_like(probs).scatter_(
                    -1, fallback[:, None], 1.0
                ),
                probs,
            ),
            num_samples=1,
        )
        return sampled.squeeze(-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)
