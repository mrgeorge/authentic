"""The `/score` request and response format: what the extension sends and what every backend returns.

The extension is built against this format, not against any one model's scores, so the stub and the real v1
backend return exactly the same shapes. Offsets are always character offsets into the text exactly as sent
(Python string indices, i.e. Unicode code points), whatever normalization the model applies internally.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

MIN_WORDS = 75
MAX_ITEMS = 32
MAX_CHARS = 40_000

Verdict = Literal["ai", "mixed", "unsure", "human", "not_enough_signal"]
SpanClass = Literal["human", "ai_assisted", "ai_generated"]
Strength = Literal["weak", "moderate", "strong"]


class ScoreItem(BaseModel):
    """One unit of text from a page: a post, an article body, a doc section."""

    id: str = Field(
        max_length=200, description="Caller's id for the unit, echoed back unchanged."
    )
    text: str = Field(
        max_length=MAX_CHARS, description="The unit's text as read from the page."
    )


class ScoreRequest(BaseModel):
    items: list[ScoreItem] = Field(
        max_length=MAX_ITEMS, description="A batch of units, scored independently."
    )


class Span(BaseModel):
    """A run of words that the token head assigns to one class.

    `start`/`end` are [start, end) character offsets into the item's text as sent; a span starts and ends on
    word characters (never on surrounding whitespace). Runs cover every scored word, human ones included, and
    never overlap; whitespace between runs belongs to none.
    """

    start: int = Field(ge=0)
    end: int = Field(ge=0)
    cls: SpanClass
    confidence: float = Field(
        ge=0, le=1, description="Mean probability of `cls` over the run's words."
    )


class OperatingPoint(BaseModel):
    """What the verdict was decided against.

    With calibration (`authentic.server.calibration`), per length bucket: `threshold` is the "likely AI" edge and
    `human_below` the "likely human" one, both on the scaled P(AI); at most `fpr` of validation humans score above
    `threshold` and at most `fnr` of validation AI texts below `human_below`. Without it (no bands for the run, or
    a threshold given on the command line): one threshold, above which `fpr` of validation humans fall, and no
    "unsure" band.
    """

    threshold: float
    fpr: float = 0.01
    human_below: float | None = Field(
        None, description="Below this, `human`; between it and `threshold`, `unsure`."
    )
    fnr: float | None = Field(
        None, description="Promised share of validation AI texts below `human_below`."
    )
    temperature: float | None = Field(
        None, description="P(AI) as reported is sigmoid(logit(raw) / temperature)."
    )
    bucket_min_words: int | None = Field(
        None, description="The length bucket whose bands apply: from this many words"
    )
    bucket_max_words: int | None = Field(
        None, description="to this many (None: no upper end)."
    )
    aggregation: Literal["max", "first512"] | None = Field(
        None,
        description="How window scores became P(AI) when the threshold was set (None for the stub).",
    )
    calibrated: bool = Field(
        False,
        description="True when P(AI) is temperature-scaled on validation, so it reads as a probability in its bucket.",
    )


class ScoreResult(BaseModel):
    id: str
    verdict: Verdict = Field(
        description=(
            "`not_enough_signal` under 75 words (and for empty text). Otherwise, with bands: `human` below "
            "`human_below`, `unsure` between, and above `threshold` `ai` or `mixed` depending on involvement; "
            "without bands there is no `unsure` (see `authentic.server.verdict`)."
        )
    )
    strength: Strength | None = Field(
        None,
        description=(
            "How far P(AI) sits past the band edge it crossed, in logits: an uncertainty cue for the badge, not a "
            "probability. None for `unsure` and when there is no verdict."
        ),
    )
    p_ai: float | None = Field(
        None,
        ge=0,
        le=1,
        description="Document P(AI), temperature-scaled when calibrated. None under `not_enough_signal`.",
    )
    involvement: float | None = Field(
        None,
        ge=0,
        le=1,
        description="Estimated share of the text's writing done by AI. None without a verdict.",
    )
    operating_point: OperatingPoint
    spans: list[Span] = Field(
        default_factory=list, description="Empty under `not_enough_signal`."
    )
    n_words: int = Field(description="Whitespace-separated words in the text as sent.")
    model: str
    version: str


class ScoreResponse(BaseModel):
    results: list[ScoreResult]
    model: str
    version: str
    backend: Literal["stub", "v1"]


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    backend: Literal["stub", "v1"]
    model: str
    version: str
    min_words: int = MIN_WORDS
    max_items: int = MAX_ITEMS
    max_chars: int = MAX_CHARS
