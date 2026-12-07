"""Quality gates for generated documents, after Greyscope's `pipeline/gates.py` (MIT), reimplemented.

`clean` removes chat framing a model adds around the document ("Here's a polished version:" at the top,
"Would you like any adjustments?" at the bottom) and lines that are nothing but placeholders (a "[Your Name]"
sign-off, which a real user would fill in or delete). `reasons` lists why a generation should be dropped:

- `empty`: under 30 words.
- `refusal`: the model declined.
- `placeholder`: an unfilled "[Your Name]" slot the human text didn't have.
- `new_email`: an email address the human text didn't have (scrubbed already, but the row is still dropped).
- `length`: outside 0.33-3x the human document's length.
- `copy`: a brief or notes document that shares a 15-word run with the human text it was briefed from.
- `unchanged`: an edit that changed (almost) nothing, so its AI label would be noise.

`near_duplicates` marks generations that repeat an earlier one (Jaccard >= 0.8 on word 5-grams).
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

import numpy as np

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
# "[Company Name]", "[number]": fill-in-the-blank slots a real user would replace before posting.
PLACEHOLDER = re.compile(
    r"\[(?:[A-Z][\w'&/ -]{3,40}|number|name|date|link|insert[^\]]*)\]", re.IGNORECASE
)
_WORD = re.compile(r"\w+")

_HEADER = re.compile(
    r"^\W*(?:here(?:'|’)?s|here is|here are|sure|certainly|of course|okay|ok|absolutely|below is)\b[^\n]{0,200}:\s*\**\s*$",
    re.IGNORECASE,
)
_SEPARATOR = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")
_OFFER = re.compile(
    r"^\W*(?:would you like|let me know if you(?:'|’)?d like|let me know if you want|i can also|"
    r"if you(?:'|’)?d like|if you want,? i|want me to|shall i)\b",
    re.IGNORECASE,
)
_OFFER_TOPIC = re.compile(
    r"adjust|tweak|revis|version|draft|change|tailor|refine|edit|shorter|longer|tone|format|further",
    re.IGNORECASE,
)
_NOTES_HEADING = re.compile(
    r"^\W*(?:key (?:changes|improvements|edits)|changes made|what i changed|summary of (?:changes|edits))\b",
    re.IGNORECASE,
)

_REFUSAL = re.compile(
    r"\b(?:i can(?:'|’)?t|i cannot|i(?:'|’)?m unable to|i am unable to|i(?:'|’)?m not able to|i won(?:'|’)?t)"
    r" (?:help|assist|provide|comply|fulfill|write|create)\b|\bas an ai\b",
    re.IGNORECASE,
)

LENGTH_BAND = (0.33, 3.0)
COPY_RUN = 15
MIN_CHANGE = 0.02
DEDUP_N, DEDUP_JACCARD, _SKETCH = 5, 0.8, 16


def strip_wrapper(text: str) -> str:
    """Drop a leading "Here's ...:" line, a trailing offer to revise, and a trailing list of changes."""
    lines = text.strip().splitlines()
    if lines and _HEADER.match(lines[0]) and len(lines) > 1:
        lines = lines[1:]
        while lines and (not lines[0].strip() or _SEPARATOR.match(lines[0])):
            lines = lines[1:]
    # A "Key changes:" section after the document (only when a separator or blank line sets it apart).
    for i in range(len(lines) - 1, 0, -1):
        prev = lines[i - 1]
        if _NOTES_HEADING.match(lines[i]) and (
            not prev.strip() or _SEPARATOR.match(prev)
        ):
            lines = lines[:i]
            break
    while lines:
        last = lines[-1]
        if (
            not last.strip()
            or _SEPARATOR.match(last)
            or _OFFER.match(last)
            and _OFFER_TOPIC.search(last)
        ):
            lines = lines[:-1]
        else:
            break
    return "\n".join(lines).strip()


_PLACEHOLDER_LINE = re.compile(r"^[\W_]*(?:\[[^\]\n]+\][\W_]*)+$")


def clean(text: str) -> str:
    text = strip_wrapper(text)
    return "\n".join(
        ln for ln in text.splitlines() if not _PLACEHOLDER_LINE.match(ln)
    ).strip()


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def change(source: str, edited: str) -> float:
    """Share of words changed: 1 - difflib similarity over word sequences (0 = identical)."""
    return (
        1.0
        - SequenceMatcher(None, words(source), words(edited), autojunk=False).ratio()
    )


def _ngrams(ws: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(ws[i : i + n]) for i in range(len(ws) - n + 1)}


def reasons(text: str, human: str, workflow: str) -> list[str]:
    out = []
    gw, hw = words(text), words(human)
    if len(gw) < 30:
        return ["empty"]
    if _REFUSAL.search(text[:400]):
        out.append("refusal")
    if set(PLACEHOLDER.findall(text)) - set(PLACEHOLDER.findall(human)):
        out.append("placeholder")
    if set(EMAIL.findall(text)) - set(EMAIL.findall(human)):
        out.append("new_email")
    ratio = len(gw) / max(1, len(hw))
    if not LENGTH_BAND[0] <= ratio <= LENGTH_BAND[1]:
        out.append("length")
    if workflow == "polish":
        if change(human, text) < MIN_CHANGE:
            out.append("unchanged")
    elif _ngrams(gw, COPY_RUN) & _ngrams(hw, COPY_RUN):
        out.append("copy")
    return out


def near_duplicates(texts: list[str]) -> np.ndarray:
    """True for each text that near-duplicates an earlier one. Candidates come from a bottom-k sketch of
    hashed 5-grams; each candidate pair is then checked exactly."""
    sets = [{hash(g) for g in _ngrams(words(t), DEDUP_N)} for t in texts]
    index: dict[int, list[int]] = {}
    dup = np.zeros(len(texts), dtype=bool)
    for i, s in enumerate(sets):
        if not s:
            continue
        sketch = sorted(s)[:_SKETCH]
        seen = set()
        for h in sketch:
            for j in index.get(h, ()):
                if j in seen:
                    continue
                seen.add(j)
                if len(s & sets[j]) / len(s | sets[j]) >= DEDUP_JACCARD:
                    dup[i] = True
                    break
            if dup[i]:
                break
        if not dup[i]:
            for h in sketch:
                index.setdefault(h, []).append(i)
    return dup
