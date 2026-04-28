"""CLI for the standalone MPS-only implementation."""

from __future__ import annotations

import argparse
import sys

from mps_talkie.inference import load_model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Talkie inference on Apple MPS only.")
    parser.add_argument("--model", default="talkie-1930-13b-it", help="Model name or local checkpoint directory.")
    parser.add_argument("--prompt", required=True, help="Prompt to generate from.")
    parser.add_argument("--cache-dir", default=None, help="Optional Hugging Face cache directory.")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    args = parser.parse_args(argv)

    print(f"Loading {args.model} on mps...", file=sys.stderr)
    model = load_model(args.model, cache_dir=args.cache_dir, max_seq_len=args.max_seq_len)
    for chunk in model.stream(
        args.prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
    ):
        print(chunk, end="", flush=True)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

