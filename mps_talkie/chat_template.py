"""Minimal instruction-tuned chat template helpers."""

from __future__ import annotations


STOP_STRINGS = (
    "<|user|>",
    "<|assistant|>",
    "<|system|>",
    "<|end|>",
    "<|endoftext|>",
)
STOP_WINDOW = max(len(stop) for stop in STOP_STRINGS)


def format_prompt(prompt: str) -> str:
    return f"<|user|>{prompt}<|end|><|assistant|>"


def truncate_at_stop(text: str) -> tuple[str, bool]:
    positions = [text.find(stop) for stop in STOP_STRINGS if stop in text]
    if not positions:
        return text, False
    stop_at = min(positions)
    return text[:stop_at], True

