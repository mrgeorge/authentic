"""Open supervised detectors from the Hugging Face Hub, run with PyTorch (MPS on Apple Silicon).

Each entry reproduces the inference recipe from its model card. Scores are the model's P(AI), except EditLens
and Greyscope, whose `p_ai` column is their expected AI-involvement bucket, scaled to [0, 1].
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
)

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

_ZERO_WIDTH = re.compile("[\u200b-\u200f\u2060\ufeff\u00ad]")
_WS = re.compile(r"\s+")


_EDITLENS_HEADERS = (
    "Sure",
    "Here",
    "Abstract",
    "Title",
    "I'm happy to help",
    "Certainly",
)


def editlens_clean(text: str) -> str:
    """`clean_text` from the EditLens repo (scripts/preprocess.py).

    Demojize, drop anything before a `</think>`, drop a first paragraph that opens like a chat preamble
    ("Sure", "Here", "Title", ...), lowercase, collapse whitespace.
    """
    import emoji

    text = emoji.demojize(text)
    if "</think>" in text:
        text = text.split("</think>")[1].strip()
    paras = [p for p in text.split("\n") if p.strip()]
    if len(paras) > 1:
        first = emoji.replace_emoji(re.sub(r"^[^a-zA-Z0-9]*", "", paras[0]), "")
        if first.startswith(_EDITLENS_HEADERS):
            text = "\n".join(paras[1:])
    return _WS.sub(" ", text.lower()).strip()


def greyscope_clean(text: str) -> str:
    """Greyscope's `clean_text`: Unicode hardening, then the EditLens pipeline.

    Approximation: NFKC plus stripping invisible characters; Greyscope also folds homoglyphs, which is a
    no-op on the un-attacked text we score.
    """
    return editlens_clean(_ZERO_WIDTH.sub("", unicodedata.normalize("NFKC", text)))


def nfkc_normalize(text: str) -> str:
    """Normalization recommended by the tabularisai model card."""
    t = unicodedata.normalize("NFKC", text)
    return _WS.sub(" ", _ZERO_WIDTH.sub("", t)).strip()


class _DesklibModel(PreTrainedModel):
    """Architecture from the desklib/ai-text-detector-v1.01 model card: mean-pooled DeBERTa + linear."""

    config_class = AutoConfig

    def __init__(self, config):
        super().__init__(config)
        self.model = AutoModel.from_config(config)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()

    def forward(self, input_ids, attention_mask):
        h = self.model(input_ids, attention_mask=attention_mask)[0]
        m = attention_mask.unsqueeze(-1).float()
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        return self.classifier(pooled)[:, 0]


class HFClassifier:
    probability_scores = frozenset({"p_ai"})

    def __init__(
        self,
        repo: str,
        name: str,
        kind: str,
        max_length: int,
        ai_index: int = 1,
        normalize: bool = False,
        batch_size: int = 8,
    ):
        self.name, self.kind, self.max_length = name, kind, max_length
        self.ai_index, self.normalize, self.batch_size = ai_index, normalize, batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(repo)
        if kind == "desklib":
            self.model = _DesklibModel.from_pretrained(repo)
        elif kind == "greyscope":
            # Qwen3.5-4B with a CORN ordinal head over 4 AI-involvement buckets. The text goes inside a
            # fixed prompt template, and the head reads the last non-pad token, so pad on the right.
            import json

            from huggingface_hub import hf_hub_download

            self.calib = json.loads(
                Path(hf_hub_download(repo, "calibration.json")).read_text()
            )
            self.max_length = self.calib["max_length"]
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = "right"
            self.model = AutoModelForSequenceClassification.from_pretrained(
                repo, dtype=torch.bfloat16
            )
            self.model.config.pad_token_id = self.tokenizer.pad_token_id
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(repo)
        self.model.to(DEVICE).eval()

    @torch.no_grad()
    def _batch(self, texts: list[str]) -> np.ndarray:
        if self.normalize:
            texts = [nfkc_normalize(t) for t in texts]
        if self.kind == "editlens":
            texts = [editlens_clean(t) for t in texts]
        if self.kind == "greyscope":
            texts = [
                self.calib["prompt_template"].format(text=greyscope_clean(t))
                for t in texts
            ]
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
            add_special_tokens=self.kind != "greyscope",
        )
        enc = {
            k: v.to(DEVICE)
            for k, v in enc.items()
            if k in ("input_ids", "attention_mask")
        }
        if self.kind == "desklib":
            p = torch.sigmoid(self.model(**enc).float())
        elif self.kind == "editlens":
            # Ordinal buckets (0 = human ... n-1 = fully AI); the score is the expected bucket, scaled to [0, 1]
            probs = torch.softmax(self.model(**enc).logits.float(), dim=-1)
            p = probs @ torch.arange(
                probs.shape[-1], device=probs.device, dtype=probs.dtype
            )
            p = p / (probs.shape[-1] - 1)
        elif self.kind == "greyscope":
            # CORN: logit k models P(y > k | y >= k); the cumulative product gives P(y > k), and their
            # mean is the expected bucket scaled to [0, 1] (Greyscope's unscaled "scalar")
            gt = torch.cumprod(torch.sigmoid(self.model(**enc).logits.float()), dim=-1)
            p = gt.mean(dim=-1)
        else:
            p = torch.softmax(self.model(**enc).logits.float(), dim=-1)[
                :, self.ai_index
            ]
        return p.cpu().numpy()

    def score(self, texts: Sequence[str]) -> dict[str, np.ndarray]:
        out = []
        for i in tqdm(
            range(0, len(texts), self.batch_size), desc=self.name, leave=False
        ):
            out.append(self._batch(list(texts[i : i + self.batch_size])))
        return {"p_ai": np.concatenate(out) if out else np.array([])}
