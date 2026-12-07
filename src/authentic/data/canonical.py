"""The forms of text our detectors see: canon-2 from v1-c on, canon-1 for v1-b.

Human documents come from web extraction, scrapes and corpora, and AI documents straight from a model, so
layout and typography separate them almost perfectly in our data: in the first training set no human web page
had a blank line and 99% of the AI ones did. A detector that can see that learns the pipeline instead of the
writing (v1-a, our first run, did). `canonical` narrows those channels but does not close
them: canon-1 is NOT layout-invariant, because the first two steps below only fire on text that has line breaks.
- leading title lines (human extraction usually lost them, models usually write one);
- list and heading markers at line starts, and all line and paragraph breaks;
- typographic variants: curly quotes, dash styles, ellipses, invisible characters, quotation marks;
- markup left on one side only: backticks, emphasis stars, numbered references such as "[2]_";
- emoji and other pictographs, which scrapes and extraction drop or keep inconsistently;
- spacing around punctuation, letter case, and the punctuation that ends the text.

canon-2 (`canonical2`) joins the lines before any rule runs, so layout can't change its output. Titles can't be
recognized on one line, so it can't drop them: `training_view` does that to our own training documents, and the
model never gets to learn from them.

What remains (word choice, sentence rhythm, punctuation inside sentences) is left to the model. Changing
anything here needs a new VERSION: checkpoints record the version they were trained on.
"""

from __future__ import annotations

import re
import unicodedata

VERSION = "canon-1"

TITLE_MAX_WORDS, TITLE_MAX_LINES, MIN_BODY_WORDS = 14, 2, 20

_INVISIBLE = re.compile("[\u200b-\u200f\u2060\ufeff\u00ad\ufe0e\ufe0f]")
_MARKER = re.compile(
    r"^[ \t]*(?:[-*+\u2022\u00b7\u25aa\u25cf\u25e6\u2023\u2013\u2014]+|#{1,6}|\d{1,2}[.)])[ \t]+",
    re.MULTILINE,
)
_SINGLE_QUOTES = str.maketrans(
    dict.fromkeys("\u2018\u2019\u201a\u201b\u2032\u00b4", "'")
)
_DOUBLE_QUOTES = re.compile('["\u201c\u201d\u201e\u201f\u2033\u00ab\u00bb]')
_MARKUP = re.compile(r"[`*]|\[\d{1,3}\]_?")
# An apostrophe inside a word stays; one that opens or closes a quotation goes.
_QUOTE_MARK = re.compile(r"(?<!\w)'+|'+(?!\w)")
_SYMBOLS = re.compile("[\u2022\u00b7\u25aa\u25cf\u25e6\u2023\u00ae\u00a9\ufffd|]")
_PAUSE = re.compile(r"\s*(?:[\u2014\u2015]|--+)\s*|\s+[\u2010-\u2013-]+\s+")
_HYPHEN = re.compile("[\u2010-\u2013\u2212]")
_STOP_NO_SPACE = re.compile(r"([a-z0-9][.!?])([A-Z][a-z])")
_BEFORE_PUNCT = re.compile(r" +([,.;:!?%)\]])")
_AFTER_OPEN = re.compile(r"([(\[]) +")
_REPEATED = re.compile(r"([.!?,])(?:\s*\1)+")
_SENTENCE_END = re.compile(r"[.!?][\"')\]\u201d\u2019]*$")


def drop_titles(text: str) -> str:
    """Drop up to two short, unpunctuated opening lines, as long as a document is left under them."""
    for _ in range(TITLE_MAX_LINES):
        head, newline, rest = text.strip().partition("\n")
        head = head.strip()
        if (
            not newline
            or len(head.split()) > TITLE_MAX_WORDS
            or _SENTENCE_END.search(head)
            or len(rest.split()) < MIN_BODY_WORDS
        ):
            break
        text = rest
    return text


def canonical(text: str) -> str:
    t = _INVISIBLE.sub("", text)
    t = drop_titles(_MARKER.sub("", t))
    t = unicodedata.normalize("NFKC", t).translate(_SINGLE_QUOTES)
    t = _QUOTE_MARK.sub("", _DOUBLE_QUOTES.sub("", _MARKUP.sub("", t)))
    t = "".join(" " if unicodedata.category(c) in ("So", "Sk") else c for c in t)
    t = _SYMBOLS.sub(" ", t)
    t = _HYPHEN.sub("-", _PAUSE.sub(", ", t))
    t = _STOP_NO_SPACE.sub(r"\1 \2", " ".join(t.split()))
    t = _REPEATED.sub(r"\1", t)
    t = _AFTER_OPEN.sub(r"\1", _BEFORE_PUNCT.sub(r"\1", t))
    return " ".join(t.lower().rstrip(" .!?,;:").lstrip(" ,;:").split())


VERSION_2 = "canon-2"

# On one line a list marker, a spaced dash and an em dash look alike, so all three become a space.
_DASH = re.compile(
    r"(?<!\S)(?:[-*+\u2010-\u2013\u2212]+|#{1,6})(?!\S)|[\u2014\u2015]+|--+"
)
_NUMBERING = re.compile(r"(?<!\S)\d{1,2}[.)](?=\s)")
# Some public corpora are tokenized: "do n't", "company 's".
_CLITIC = re.compile(r" (n't|'(?:s|t|re|ve|ll|d|m))(?!\w)", re.IGNORECASE)


def canonical2(text: str) -> str:
    t = _INVISIBLE.sub("", " ".join(text.split()))
    t = " ".join(unicodedata.normalize("NFKC", t).translate(_SINGLE_QUOTES).split())
    t = _NUMBERING.sub(" ", _DASH.sub(" ", t))
    t = _CLITIC.sub(r"\1", " ".join(t.split()))
    t = _QUOTE_MARK.sub("", _DOUBLE_QUOTES.sub("", _MARKUP.sub("", t)))
    t = "".join(" " if unicodedata.category(c) in ("So", "Sk") else c for c in t)
    t = _HYPHEN.sub("-", _SYMBOLS.sub(" ", t))
    t = _STOP_NO_SPACE.sub(r"\1 \2", " ".join(t.split()))
    t = _REPEATED.sub(r"\1", t)
    t = _AFTER_OPEN.sub(r"\1", _BEFORE_PUNCT.sub(r"\1", t))
    return " ".join(t.lower().rstrip(" .!?,;:").lstrip(" .!?,;:").split())


def training_view(text: str) -> str:
    """Our own training documents before canon-2: without title lines, which only show while there are lines.

    For training only. Inference and validation get plain `canonical2`.
    """
    return drop_titles(_MARKER.sub("", _INVISIBLE.sub("", text)))


VERSION_3 = "canon-3"

# Greek and Cyrillic letters that render like Latin ones: the homoglyph attack (RAID) swaps them into words.
_LOOKALIKE = {
    **dict(zip("аеіјорсухѕԁһԛԝӏ", "aeijopcyxsdhqwl")),
    **dict(zip("АВЕКМНОРСТХУІЈЅԚԜ", "ABEKMHOPCTXYIJSQW")),
    **dict(zip("ΑΒΕΖΗΙΚΜΝΟΡΤΥΧ", "ABEZHIKMNOPTYX")),
    **dict(zip("οιναρκυ", "oivapku")),
}
_FOLD = str.maketrans(_LOOKALIKE)
_WORD = re.compile(r"\w+")
_LATIN = re.compile("[A-Za-z]")
_GREEK_CYRILLIC = re.compile("[\u0370-\u03ff\u0400-\u04ff\u0500-\u052f]")
MIN_MIXED_WORDS = 2
# Of a text's words. Legitimate text in our data peaks at 3.9% (physics notation such as "Kα"); RAID's attacked
# texts start at 58%.
MIN_MIXED_SHARE = 0.10


def fold_lookalikes(text: str) -> str:
    """Greek and Cyrillic look-alikes back to Latin, in a text that shows the homoglyph attack.

    The sign is words that mix Latin letters with look-alikes: at least MIN_MIXED_WORDS of them and
    MIN_MIXED_SHARE of the text's words. Real text almost never mixes scripts inside a word. Then each word made only of Latin letters and look-alikes is folded, and
    genuine Greek or Cyrillic words, which have other letters of their script, are left as they are. Any other
    text comes back unchanged.
    """
    words = _WORD.findall(text)
    mixed = sum(
        1 for w in words if _LATIN.search(w) and any(c in _LOOKALIKE for c in w)
    )
    if mixed < MIN_MIXED_WORDS or mixed < MIN_MIXED_SHARE * len(words):
        return text

    def fold(m: re.Match) -> str:
        folded = m.group(0).translate(_FOLD)
        # A Greek or Cyrillic letter with no Latin twin left over means a genuine word in that script.
        return m.group(0) if _GREEK_CYRILLIC.search(folded) else folded

    return _WORD.sub(fold, text)


def canonical3(text: str) -> str:
    """canon-2 after `fold_lookalikes`. On text without the attack it equals canon-2 exactly."""
    return canonical2(fold_lookalikes(text))


NORMALIZERS = {
    "none": lambda text: text,
    VERSION: canonical,
    VERSION_2: canonical2,
    VERSION_3: canonical3,
}
# What a checkpoint reads at inference: canon-2 runs take canon-3, which is canon-2 on every training,
# validation and test text but the homoglyph-attacked ones (checked when canon-3 was added).
INFERENCE = {VERSION_2: canonical3}
