# mps-talkie

Apple Silicon MPS-only inference for the Talkie 13B model family.

This is an Apple Silicon-focused implementation built from the public Talkie
release. The original Talkie project is
[`talkie-lm/talkie`](https://github.com/talkie-lm/talkie), and the Talkie 13B
models were developed by Alec Radford, Nick Levine, and David Duvenaud. This
repository keeps only the standalone `mps_talkie` implementation; it does not
include the original cross-device package, CUDA path, CPU fallback, or helper
scripts.

<p align="center">
  <img src="assets/repl-demo.svg" alt="mps-talkie terminal REPL demo" width="900" />
</p>

## What This Supports

- Apple Silicon MPS only.
- PyTorch `bfloat16` weights and activations on `mps`.
- CPU only as a temporary checkpoint loading location.
- Hugging Face model download/cache resolution.
- Single-prompt generation.
- Terminal REPL chat for the instruction-tuned model.

## Requirements

- macOS on Apple Silicon.
- Python >= 3.11.
- PyTorch with `torch.backends.mps.is_available() == True`.
- Enough unified memory for a 13B model.
- Around 26 GB of disk space for `talkie-1930-13b-it`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e .
```

If you already have the local environment from earlier work:

```bash
source .venv/bin/activate
```

## Downloading Models

Talkie model weights are hosted by `talkie-lm` on Hugging Face. Start from the
[Talkie 13B collection](https://huggingface.co/collections/talkie-lm/talkie-13b)
to choose a model:

| Model | Hugging Face page | Use |
| --- | --- | --- |
| `talkie-1930-13b-it` | [`talkie-lm/talkie-1930-13b-it`](https://huggingface.co/talkie-lm/talkie-1930-13b-it) | Recommended for chat / REPL |
| `talkie-1930-13b-base` | [`talkie-lm/talkie-1930-13b-base`](https://huggingface.co/talkie-lm/talkie-1930-13b-base) | Base completion model |
| `talkie-web-13b-base` | [`talkie-lm/talkie-web-13b-base`](https://huggingface.co/talkie-lm/talkie-web-13b-base) | Modern-text comparison model |

You do not need a separate download command. The loader uses
`huggingface_hub` and downloads the checkpoint plus `vocab.txt` on first use.
The examples below use a project-local Hugging Face cache:

```bash
--cache-dir .hf-cache
```

If the model is already downloaded there, the loader reuses it. If not, Hugging
Face Hub downloads it into that folder. For example, this loads
`talkie-1930-13b-it` and downloads it to `.hf-cache` if needed:

```bash
python -m mps_talkie.chat \
  --model talkie-1930-13b-it \
  --cache-dir .hf-cache \
  --prompt "Hello" \
  --max-tokens 8
```

The first run may take a while because the instruction-tuned checkpoint is
large. Later runs reuse the cached files.

You can also point directly at a snapshot folder containing both files:

```text
rl-refined.pt
vocab.txt
```

## Terminal Chat REPL

```bash
python -m mps_talkie.repl \
  --model talkie-1930-13b-it \
  --cache-dir .hf-cache
```

Inside the REPL:

```text
/reset
/quit
```

## One-Shot CLI

```bash
python -m mps_talkie.chat \
  --model talkie-1930-13b-it \
  --cache-dir .hf-cache \
  --prompt "Hello" \
  --max-tokens 64
```

Installed console scripts are also available after `pip install -e .`:

```bash
mps-talkie --model talkie-1930-13b-it --cache-dir .hf-cache --prompt "Hello"
mps-talkie-repl --model talkie-1930-13b-it --cache-dir .hf-cache
```

## Python API

```python
from mps_talkie import load_model

model = load_model("talkie-1930-13b-it", cache_dir=".hf-cache")
print(model.generate("Hello", max_tokens=64))
```

For multi-turn terminal chat, prefer the REPL because it keeps history and
formats the instruction-tuned chat template.

## Models

| Name | Hugging Face | Style |
| --- | --- | --- |
| `talkie-1930-13b-it` | `talkie-lm/talkie-1930-13b-it` | Instruction-tuned |
| `talkie-1930-13b-base` | `talkie-lm/talkie-1930-13b-base` | Base completion |
| `talkie-web-13b-base` | `talkie-lm/talkie-web-13b-base` | Base completion |

The REPL is intended for `talkie-1930-13b-it`.

## Original Project

This repository is not the canonical Talkie implementation. For the original
cross-device package, model details, and upstream reference code, see
[`talkie-lm/talkie`](https://github.com/talkie-lm/talkie). The original README
credits the Talkie 13B language model family to Alec Radford, Nick Levine, and
David Duvenaud.

## Verification

Quick smoke command:

```bash
python -m mps_talkie.chat \
  --model talkie-1930-13b-it \
  --cache-dir .hf-cache \
  --prompt "Hello" \
  --max-tokens 8 \
  --temperature 0
```

Expected behavior: the model loads on MPS and prints normal text, not repeated
symbols or NaNs.

If `pytest` is installed:

```bash
python -m pytest mps_talkie/tests -q
```

## License

Apache 2.0
