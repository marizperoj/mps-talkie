"""Checkpoint and vocab resolution for MPS-only Talkie."""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import hf_hub_download

from mps_talkie.config import MODELS, ModelFiles


def resolve_model_files(model_name_or_path: str, cache_dir: str | Path | None = None) -> ModelFiles:
    path = Path(model_name_or_path).expanduser()
    if path.exists():
        return _resolve_local(path)

    if model_name_or_path not in MODELS:
        available = ", ".join(sorted(MODELS))
        raise ValueError(
            f"Unknown model {model_name_or_path!r}. Use a local path or one of: {available}"
        )

    spec = MODELS[model_name_or_path]
    kwargs: dict[str, str] = {"repo_id": spec.repo_id}
    if cache_dir is not None:
        kwargs["cache_dir"] = str(cache_dir)
    checkpoint = Path(hf_hub_download(filename=spec.checkpoint_filename, **kwargs))
    vocab = Path(hf_hub_download(filename=spec.vocab_filename, **kwargs))
    return ModelFiles(
        checkpoint=checkpoint,
        vocab=vocab,
        style=spec.style,
        name=model_name_or_path,
    )


def _resolve_local(path: Path) -> ModelFiles:
    if path.is_file():
        checkpoint = path
        root = path.parent
    else:
        root = path
        candidates = [
            root / "rl-refined.pt",
            root / "final.ckpt",
            root / "base.ckpt",
            *sorted(root.glob("*.pt")),
            *sorted(root.glob("*.ckpt")),
        ]
        checkpoint = next((candidate for candidate in candidates if candidate.exists()), None)
        if checkpoint is None:
            raise FileNotFoundError(f"No .pt or .ckpt checkpoint found in {root}")

    vocab = root / "vocab.txt"
    if not vocab.exists():
        raise FileNotFoundError(f"Expected vocab.txt next to checkpoint at {vocab}")

    style = "it" if checkpoint.name == "rl-refined.pt" else "base"
    return ModelFiles(checkpoint=checkpoint, vocab=vocab, style=style, name=str(path))

