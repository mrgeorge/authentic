"""Named detector configurations. Construction is lazy so importing this module loads no weights."""

from __future__ import annotations

from collections.abc import Callable

from authentic import DATA_DIR, RUNS_DIR
from authentic.detectors.base import Detector

# Locally quantized MLX weights (mlx_lm.convert -q --q-bits 8), for pairs too large to hold in bf16.
LOCAL_MODELS = DATA_DIR / "models"


def _zeroshot(observer: str, performer: str, name: str) -> Callable[[], Detector]:
    def make() -> Detector:
        from authentic.detectors.zeroshot import ZeroShotPair

        return ZeroShotPair(observer, performer, name=name)

    return make


def _hf(repo: str, name: str, **kw) -> Callable[[], Detector]:
    def make() -> Detector:
        from authentic.detectors.classifiers import HFClassifier

        return HFClassifier(repo, name=name, **kw)

    return make


def _greyscope_mlx() -> Detector:
    from authentic.detectors.greyscope_mlx import GreyscopeMLX

    return GreyscopeMLX()


def _trained(run: str, name: str, windows: bool = False) -> Callable[[], Detector]:
    def make() -> Detector:
        from authentic.detectors.authentic_mlx import AuthenticMLX

        return AuthenticMLX(run, name, windows)

    return make


def _canonical_input(make: Callable[[], Detector], name: str) -> Callable[[], Detector]:
    def wrapped() -> Detector:
        from authentic.detectors.canonical_input import CanonicalInput

        return CanonicalInput(make(), name)

    return wrapped


def _heuristic() -> Detector:
    from authentic.detectors.heuristic import AITellDensity

    return AITellDensity()


DETECTORS: dict[str, Callable[[], Detector]] = {
    "zs-qwen35-2b": _zeroshot(
        "Qwen/Qwen3.5-2B-Base", "Qwen/Qwen3.5-2B", "zs-qwen35-2b"
    ),
    "desklib-deberta-v3-large": _hf(
        "desklib/ai-text-detector-v1.01",
        "desklib-deberta-v3-large",
        kind="desklib",
        max_length=768,
    ),
    "tabularis-modernbert": _hf(
        "tabularisai/ai-text-detection",
        "tabularis-modernbert",
        kind="seqcls",
        max_length=512,
        normalize=True,
    ),
    "jaspai-modernbert": _hf(
        "jaspai/modernbert-ai-text-detector",
        "jaspai-modernbert",
        kind="seqcls",
        max_length=512,
    ),
    # Gated (CC BY-NC-SA 4.0, non-commercial). Needs `hf auth login` with an account that accepted the terms.
    "editlens-roberta-large": _hf(
        "pangram/editlens_roberta-large",
        "editlens-roberta-large",
        kind="editlens",
        max_length=512,
    ),
    # EditLens-style ordinal detector fine-tuned from Qwen3.5-4B-Base (yaoandy107/greyscope, Apache-2.0).
    "greyscope-v2-qwen35-4b": _hf(
        "yaoandy107/greyscope-v2-qwen3.5-4b",
        "greyscope-v2-qwen35-4b",
        kind="greyscope",
        max_length=2048,
        batch_size=2,
    ),
    # The same model's 4-bit MLX build, run natively on Apple silicon (authentic.detectors.greyscope_mlx).
    "greyscope-v2-mlx4": _greyscope_mlx,
    "heuristic": _heuristic,
}


# Zero-shot model-pair ablation (Binoculars & co. are sensitive to the observer/performer pair). Scored on a
# fixed subset only (see README), so the report keeps them out of the baseline tables.
ABLATIONS: dict[str, Callable[[], Detector]] = {
    "zs-qwen35-0.8b": _zeroshot(
        "Qwen/Qwen3.5-0.8B-Base", "Qwen/Qwen3.5-0.8B", "zs-qwen35-0.8b"
    ),
    "zs-qwen35-2b-8bit": _zeroshot(
        str(LOCAL_MODELS / "Qwen3.5-2B-Base-8bit"),
        str(LOCAL_MODELS / "Qwen3.5-2B-8bit"),
        "zs-qwen35-2b-8bit",
    ),
    "zs-qwen35-4b": _zeroshot(
        "Qwen/Qwen3.5-4B-Base", "Qwen/Qwen3.5-4B", "zs-qwen35-4b"
    ),
    "zs-qwen35-9b-8bit": _zeroshot(
        str(LOCAL_MODELS / "Qwen3.5-9B-Base-8bit"),
        str(LOCAL_MODELS / "Qwen3.5-9B-8bit"),
        "zs-qwen35-9b-8bit",
    ),
    "zs-gemma4-e2b": _zeroshot(
        "google/gemma-4-E2B", "google/gemma-4-E2B-it", "zs-gemma4-e2b"
    ),
}

# Our own checkpoints, "authentic-<run>". Kept out of DETECTORS, which the baseline report iterates.
# "-win" reads the whole text in 512-token windows; the plain name reads the first 512 tokens.
TRAINED: dict[str, Callable[[], Detector]] = {
    f"authentic-{p.parent.name}{suffix}": _trained(
        p.parent.name, f"authentic-{p.parent.name}{suffix}", suffix == "-win"
    )
    for p in sorted((RUNS_DIR / "models").glob("*/weights.safetensors"))
    for suffix in ("", "-win")
}

# Baselines shown the same canonical text as our detectors (authentic.data.canonical), for like-for-like comparisons.
CONTROLS: dict[str, Callable[[], Detector]] = {
    "greyscope-v2-mlx4-canon": _canonical_input(
        _greyscope_mlx, "greyscope-v2-mlx4-canon"
    ),
}

ALL_DETECTORS = DETECTORS | ABLATIONS | TRAINED | CONTROLS
