"""High-level MPS-only generation API."""

from __future__ import annotations

from collections.abc import Generator

import torch

from mps_talkie.chat_template import STOP_WINDOW, format_prompt, truncate_at_stop
from mps_talkie.device import require_mps
from mps_talkie.download import resolve_model_files
from mps_talkie.model import TalkieMpsModel, load_checkpoint_mps
from mps_talkie.sampling import sample_next_token
from mps_talkie.tokenizer import build_tokenizer


class MpsTalkie:
    def __init__(
        self,
        model: TalkieMpsModel,
        tokenizer,
        style: str,
        name: str,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.style = style
        self.name = name
        self.device = torch.device("mps")
        self.stop_ids = {self.tokenizer.encode_single_token("<|endoftext|>")}
        if self.style == "it":
            self.stop_ids.add(self.tokenizer.encode_single_token("<|end|>"))

    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float | None = None,
        top_k: int | None = None,
    ) -> str:
        return "".join(
            self.stream(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
            )
        )

    def stream(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float | None = None,
        top_k: int | None = None,
    ) -> Generator[str, None, None]:
        formatted = format_prompt(prompt) if self.style == "it" else prompt
        yield from self._stream_text(
            formatted,
            is_chat_template=self.style == "it",
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )

    def stream_formatted(
        self,
        formatted_prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float | None = None,
        top_k: int | None = None,
    ) -> Generator[str, None, None]:
        yield from self._stream_text(
            formatted_prompt,
            is_chat_template=self.style == "it",
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )

    def _stream_text(
        self,
        formatted_prompt: str,
        is_chat_template: bool,
        max_tokens: int,
        temperature: float,
        top_p: float | None,
        top_k: int | None,
    ) -> Generator[str, None, None]:
        token_ids = self.tokenizer.encode(formatted_prompt, allowed_special="all")
        tokens = torch.tensor(token_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        buffered_text = ""

        with torch.inference_mode():
            for _ in range(max_tokens):
                logits = self.model(tokens)
                next_token = sample_next_token(
                    logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                )
                next_id = int(next_token.item())
                tokens = torch.cat((tokens, next_token.view(1, 1)), dim=1)

                if next_id in self.stop_ids:
                    break

                decoded = self.tokenizer.decode([next_id])
                if not is_chat_template:
                    yield decoded
                    continue

                buffered_text += decoded
                truncated, should_stop = truncate_at_stop(buffered_text)
                if should_stop:
                    if truncated:
                        yield truncated
                    break
                flush_upto = max(0, len(buffered_text) - (STOP_WINDOW - 1))
                if flush_upto:
                    yield buffered_text[:flush_upto]
                    buffered_text = buffered_text[flush_upto:]

        if is_chat_template and buffered_text:
            truncated, _ = truncate_at_stop(buffered_text)
            if truncated:
                yield truncated


def load_model(
    model_name_or_path: str,
    cache_dir: str | None = None,
    max_seq_len: int = 2048,
) -> MpsTalkie:
    require_mps()
    files = resolve_model_files(model_name_or_path, cache_dir=cache_dir)
    tokenizer = build_tokenizer(files.vocab, style=files.style)
    model = load_checkpoint_mps(
        str(files.checkpoint),
        style=files.style,
        max_seq_len=max_seq_len,
    )
    return MpsTalkie(model=model, tokenizer=tokenizer, style=files.style, name=files.name)
