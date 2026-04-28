# mps_talkie

Standalone Apple MPS-only inference path for Talkie checkpoints.

This package requires a PyTorch build with Apple MPS available and uses
`bfloat16` on `mps`. CPU is used only as a temporary checkpoint loading
location.

## CLI

```bash
python -m mps_talkie.chat \
  --model talkie-1930-13b-it \
  --prompt "Write a short greeting." \
  --max-tokens 64
```

## Terminal Chat

```bash
python -m mps_talkie.repl --model talkie-1930-13b-it --cache-dir .hf-cache
```

Commands inside the REPL:

```text
/reset
/quit
```

Optional flags:

```bash
--cache-dir /path/to/hf-cache
--temperature 0.7
--top-p 0.9
--top-k 50
--max-seq-len 2048
```

## Python

```python
from mps_talkie import load_model

model = load_model("talkie-1930-13b-it")
print(model.generate("Write a short greeting.", max_tokens=64))
```

## Smoke Test

```bash
python -m pytest mps_talkie/tests -q
```

The tests are skipped unless MPS is available.
