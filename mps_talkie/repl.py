"""Interactive terminal chat loop for MPS-only Talkie."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from typing import Literal

from mps_talkie.inference import load_model


@dataclass
class Message:
    role: Literal["user", "assistant", "system"]
    content: str


def format_chat(messages: list[Message]) -> str:
    parts: list[str] = []
    for message in messages:
        parts.append(f"<|{message.role}|>{message.content}<|end|>")
    parts.append("<|assistant|>")
    return "".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Interactive Talkie chat on Apple MPS.")
    parser.add_argument("--model", default="talkie-1930-13b-it", help="Model name or local checkpoint directory.")
    parser.add_argument("--cache-dir", default=".hf-cache", help="Hugging Face cache directory.")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--system", default=None, help="Optional system message for the chat.")
    args = parser.parse_args(argv)

    print(f"Loading {args.model} on mps...", file=sys.stderr)
    model = load_model(args.model, cache_dir=args.cache_dir, max_seq_len=args.max_seq_len)
    if model.style != "it":
        print("Warning: REPL chat formatting is intended for instruction-tuned models.", file=sys.stderr)

    messages: list[Message] = []
    if args.system:
        messages.append(Message(role="system", content=args.system))

    print("Ready. Type /quit to exit, /reset to clear history.\n", file=sys.stderr)
    while True:
        try:
            user_text = input("> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return 0

        user_text = user_text.strip()
        if not user_text:
            continue
        if user_text in {"/q", "/quit", "/exit"}:
            return 0
        if user_text == "/reset":
            messages = [Message(role="system", content=args.system)] if args.system else []
            print("History cleared.\n", file=sys.stderr)
            continue

        messages.append(Message(role="user", content=user_text))
        prompt = format_chat(messages)
        reply_parts: list[str] = []

        print("assistant> ", end="", flush=True)
        for chunk in model.stream_formatted(
            prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
        ):
            print(chunk, end="", flush=True)
            reply_parts.append(chunk)
        print("\n")

        messages.append(Message(role="assistant", content="".join(reply_parts)))


if __name__ == "__main__":
    raise SystemExit(main())

