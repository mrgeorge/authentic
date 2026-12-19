# ruff: noqa: SIM905  (a word list reads better as a string)
"""Expected outputs for the browser engine's parity tests (test/engine.test.ts), from the Python reference code:
canon-2 and canon-3 (canon-2 after folding homoglyphs), Qwen3.5 tokens and offsets, word alignment, spans from token probabilities, the verdict rules, and difflib
opcodes. All texts are synthetic, made up here (handwritten edge cases plus seeded random ones). Offsets are
written as UTF-16 indices, as JS strings count them.

  uv run python extension/scripts/make_parity.py [tokenizer.json]

The tokenizer defaults to Qwen3.5-2B-Base's in the Hugging Face cache (v1-f's base model).
"""

from __future__ import annotations

import difflib
import json
import random
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from authentic.data.canonical import _LOOKALIKE, canonical2, canonical3
from authentic.eval.spans import align_words
from authentic.server.backends import map_token_spans
from authentic.server.verdict import sentence_ids, strength, verdict, word_offsets

OUT = Path(__file__).resolve().parents[1] / "test" / "fixtures" / "engine-parity.json"

HAND = [
    "",
    "   ",
    "Plain sentence with nothing odd in it.",
    "Curly \u201cdouble\u201d and \u2018single\u2019 quotes, it\u2019s fine; they\u2019re \u00abguillemets\u00bb.",
    "Dashes \u2014 em, \u2013 en, - hyphen, -- double, a\u2010b non-breaking\u2011hyphen and minus \u2212 sign.",
    "1. First item\n2) Second item\n- bullet\n* star\n+ plus\n# Heading\n### Smaller",
    "Footnote markers[12] and [3]_ and *emphasis* and `code` survive?",
    "Don't won't can't I'm you've we'll they'd she's \u2014 DON'T SHOUT'S.",
    "Zero\u200bwidth\u200d joiner\ufeff and soft\u00adhyphen and VS16\ufe0f.",
    "NFKC: \ufb01ne \ufb02ow, \uff26\uff55\uff4c\uff4c\uff57\uff49\uff44\uff54\uff48 \uff11\uff12\uff13, \u00bd, x\u00b2, \u2103, \u2026 \u2460.",
    "Emoji \U0001f600 grin, \U0001f44d\U0001f3fd thumbs, \U0001f469\u200d\U0001f4bb coder, flags \U0001f1fa\U0001f1f8 and \u2764\ufe0f heart.",
    "Combining: cafe\u0301, nai\u0308ve, e\u0301\u0301 double, x\u0323\u0307 stacked, \u0301 leading mark.",
    "Scripts: \u4e2d\u6587\u6587\u672c, \u65e5\u672c\u8a9e\u306e\u6587, \ud55c\uad6d\uc5b4 \ubb38\uc7a5, \u0627\u0644\u0639\u0631\u0628\u064a\u0629, \u0939\u093f\u0928\u094d\u0926\u0940, \u0395\u039b\u039b\u0397\u039d\u0399\u039a\u0391 \u03a3\u039f\u03a6\u039f\u03a3.",
    "Case: \u0130stanbul, STRASSE, Stra\u00dfe, \u01c5 titlecase, \u212a kelvin, \u017f long s.",
    "Whitespace:\tTab\u000bVT\u000cFF\r\nCRLF\u001cFS\u001dGS\u001eRS\u001fUS\u0085NEL\u00a0NBSP\u2003EM\u2028LS\u2029PS\u3000IDEO\u202fNNBSP.",
    "Repeated!!! punctuation??? and,, commas... and . . . spaced. Stop.Next sentence.Third one",
    "Symbols \u2022 bullet \u00b7 middot \u25aa \u25cf \u25e6 \u2023 \u00ae \u00a9 \ufffd | pipe ^ caret ` grave \u00b4 acute \u02dc tilde.",
    "Brackets ( spaced ) and [ square ] and percent 50 % done , ok ; yes : no ! why ?",
    "Added tokens survive canon-2 as text: <think> and </think> and <tool_call> plus <|endoftext|>.",
    "Numbers 3.14 and 1,000,000 and 2024-11-25 and \u0663\u0664\u0665 Arabic-Indic and \u0967\u0968 Devanagari.",
    "Apostrophes 'quoted' and ''double'' and rock'n'roll and the '90s and o'clock.",
    "URL https://example.com/a-b_c?d=1&e=2#frag and email someone@example.org and path C:\\tmp\\x.",
    "e\u00b4\u0301 acute then combining, and x'\u0301 quote then combining.",
]

WORDS = (
    "the of and to in a is that for it as was with be by on not he this are or his from at which but have an "
    "they you were her she there been one all we their has would when if so no what up out them some could "
    "said into more time only other new about then two may first over these water like any after know where "
    "system design market river garden window signal pattern network theory measure"
).split()
POOL = (
    list(".,;:!?'\"()[]-*+#`|/&%$@_~^")
    + list(
        "\u2018\u2019\u201c\u201d\u2014\u2013\u2010\u2212\u2026\u00ab\u00bb\u00b4\u2032\u00b7\u2022\u00ae\u00a9"
    )
    + list("\u200b\u200d\ufeff\u00ad\ufe0f\u0301\u0308\u0323")
    + list("\t\n\r\u00a0\u2003\u3000\u0085\u001c\u202f")
    + list("\ufb01\uff21\uff11\u00bd\u00b2\u2460\u2103\u0130\u00df\u03a3\u212a\u017f")
    + list("\u4e2d\u6587\ud55c\uae00\u0627\u0644\u0939\u093f\u0663")
    + [
        "\U0001f600",
        "\U0001f44d\U0001f3fd",
        "\U0001f469\u200d\U0001f4bb",
        "\U0001f1fa\U0001f1f8",
        "\u2764\ufe0f",
        "\U0001d400",
    ]
    + [
        "n't",
        "'s",
        "'re",
        "1.",
        "2)",
        "[7]",
        "--",
        " - ",
        "<think>",
        "</tool_call>",
        "<|im_end|>",
    ]
)


# The homoglyph attack and its near misses (canon-3).
_ATTACK = str.maketrans("aeopcxyiTA", "\u0430\u0435\u043e\u0440\u0441\u0445\u0443\u0456\u0422\u0391")
_CLEAN = "The committee approved the new policy on Tuesday, and the rollout begins next month."
HOMOGLYPH = [
    _CLEAN.translate(_ATTACK),
    "We measure Fe K\u03b1 lines and the Jc(B) curve at 4 K.",  # physics notation mixes scripts in one word
    "\u041f\u0440\u0438\u0432\u0435\u0442, \u044d\u0442\u043e \u043e\u0431\u044b\u0447\u043d\u044b\u0439 \u0442\u0435\u043a\u0441\u0442. And this sentence is English.",
    " ".join(["w\u043erd"] * 10 + ["\u043f\u0440\u0438\u0432\u0435\u0442"]),  # a genuine Cyrillic word survives
    # exactly at the share (2 of 20 words mixed: folded) and just under it (2 of 21: left alone)
    " ".join(["p\u0430per", "c\u043ede"] + ["plain"] * 18),
    " ".join(["p\u0430per", "c\u043ede"] + ["plain"] * 19),
    "One m\u0456xed word only, the rest is plain English text.",
    "\u0391\u0392\u0395 caps: TH\u0395 \u039cAN \u0391ND TH\u0395 \u0392OAT, with caf\u0435\u0301 and \u043e\u0308 marks, w\u043erd_2 and x\u0443\u0437.",
    "Greek words \u03ba\u03b1\u03b9 \u03bf \u03b1\u03bd\u03b8\u03c1\u03c9\u03c0\u03bf\u03c2 next to \u03bfn \u03b1nd \u03b9t \u03b1nd k\u03b1t.",
]

# Sentence ends for the sentence vote: closing quotes and brackets, ellipses, decimals, abbreviations, line breaks.
SENTENCES = [
    "He said \u201cstop.\u201d Then he left! Did he? (Yes.) [No.] \u2018Fine.\u2019 Ok\u2026 maybe 3.5 times e.g. here",
    "A heading\nThe first line ends here.\r\nWindows line?\n\nNew paragraph!\u2028Line separator. \"Quoted.\" 'Single.'",
    "Trailing marks?!.. and !!! alone ! and ?) and .) and .] and .\u201d\u2019 then the end.",
]


def attack(rng: random.Random, text: str) -> str:
    """Swap a random share of the letters that have look-alikes for one of them."""
    back: dict[str, list[str]] = {}
    for k, v in _LOOKALIKE.items():
        back.setdefault(v, []).append(k)
    rate = rng.choice([0.05, 0.2, 0.5, 1.0])
    return "".join(rng.choice(back[c]) if c in back and rng.random() < rate else c for c in text)


# Tokenized as they are (not through canon-2): the NFC normalizer's offsets and added tokens. Not \x85 or \ufeff,
# where JS's \s and the tokenizer's differ (canon-2 never leaves either).
TOKENIZER_ONLY = [
    "cafe\u0301 nai\u0308ve e\u0301\u0301 x\u0323\u0307 \u0301lead A\u030a",
    "Jamo \u1100\u1161\u11a8 and \uac00\u11a8 and \u1100 alone \u1161",
    "<|im_start|>user\nHi<|im_end|> and <think>x</think><tool_call></tool_call>",
    "Lines\r\n\r\n  indented\n\ttabbed   spaced \u00a0nbsp\u3000ideo end  ",
    "Numbers 12345 \u0663\u0664 \uff11\uff12 and DON'T 'Tis I'LL",
]


def fuzz(rng: random.Random, n_parts: int) -> str:
    parts = []
    for _ in range(n_parts):
        r = rng.random()
        if r < 0.55:
            w = rng.choice(WORDS)
            parts.append(
                w.capitalize()
                if rng.random() < 0.15
                else w.upper()
                if rng.random() < 0.03
                else w
            )
        else:
            parts.append(rng.choice(POOL))
        parts.append(rng.choice([" ", " ", " ", "", "  ", "\n"]))
    return "".join(parts)


def long_text(rng: random.Random, n_words: int) -> str:
    out, k = [], 0
    while k < n_words:
        n = rng.randint(6, 18)
        sent = [rng.choice(WORDS) for _ in range(n)]
        sent[0] = sent[0].capitalize()
        if rng.random() < 0.3:
            sent.insert(
                rng.randrange(1, n),
                rng.choice(
                    ["\u2014", "it\u2019s", "\u201cquoted\u201d", "(aside)", "3.5%"]
                ),
            )
        out.append(" ".join(sent) + rng.choice([".", ".", "?", "!", "..."]))
        k += n
    return " ".join(out)


def u16(text: str) -> list[int]:
    """Code-point index -> UTF-16 index (one entry past the end too)."""
    out, k = [0], 0
    for c in text:
        k += 2 if ord(c) > 0xFFFF else 1
        out.append(k)
    return out


def token_probs(rng: np.random.Generator, n: int) -> np.ndarray:
    """Runs of a dominant class with noise, so spans come out as phrases with some confetti to smooth away."""
    cls, k = np.empty(n, int), 0
    while k < n:
        m = int(rng.integers(1, 40))
        cls[k : k + m] = rng.integers(0, 3)
        k += m
    logits = rng.normal(0, 1, (n, 3))
    logits[np.arange(n), cls] += 2.0
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    return np.round(p, 4)


def main() -> None:
    tok_path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else next(
            Path.home().glob(
                ".cache/huggingface/hub/models--Qwen--Qwen3.5-2B-Base/snapshots/*/tokenizer.json"
            )
        )
    )
    tok = Tokenizer.from_file(str(tok_path))
    rng = random.Random(20261125)
    nrng = np.random.default_rng(20261125)
    texts = (
        HAND
        + [fuzz(rng, rng.randint(3, 40)) for _ in range(160)]
        + [long_text(rng, n) for n in (80, 150, 450, 700)]
    )
    # a fuzz text long enough to score, with edge cases throughout
    texts.append(" ".join(fuzz(rng, 30) for _ in range(6)))
    # canon-3: the homoglyph attack on fuzz and long texts (its own seed, so the cases above stay as they were)
    arng = random.Random(20261127)
    texts += HOMOGLYPH
    texts += [attack(arng, fuzz(arng, arng.randint(5, 40))) for _ in range(60)]
    texts += [attack(arng, long_text(arng, n)) for n in (90, 500)]
    texts += SENTENCES

    cases = []
    for raw in texts:
        canon = canonical3(raw)
        enc = tok.encode(canon, add_special_tokens=False)
        cu, ru = u16(canon), u16(raw)
        raw_words = word_offsets(raw)
        _, norm_words, to_raw = align_words(raw, raw_words, canonical3)
        case = {
            "raw": raw,
            "canon": canon,
            "canon2": canonical2(raw),
            "ids": enc.ids,
            "offsets": [[cu[s], cu[e]] for s, e in enc.offsets],
            "n_words": len(raw.split()),
            "raw_words": [[ru[s], ru[e]] for s, e in raw_words],
            "norm_words": [[cu[s], cu[e]] for s, e in norm_words],
            "to_raw": to_raw.tolist(),
            "sentence_ids": sentence_ids(raw, raw_words),
        }
        if enc.ids:
            probs = token_probs(nrng, len(enc.ids))
            spans = map_token_spans(
                raw,
                canonical3,
                probs,
                np.array(enc.offsets, dtype=np.int64).reshape(-1, 2),
            )
            case["tok_probs"] = probs.ravel().tolist()
            case["spans"] = [
                {
                    "start": ru[s.start],
                    "end": ru[s.end],
                    "cls": s.cls,
                    "confidence": s.confidence,
                }
                for s in spans
            ]
        cases.append(case)

    tok_only = []
    for text in TOKENIZER_ONLY:
        enc, tu = tok.encode(text, add_special_tokens=False), u16(text)
        tok_only.append(
            {
                "text": text,
                "ids": enc.ids,
                "offsets": [[tu[s], tu[e]] for s, e in enc.offsets],
            }
        )

    seqs = []
    for _ in range(200):
        alpha = "abcde"[: rng.randint(1, 5)]
        a = [rng.choice(alpha) for _ in range(rng.randint(0, 25))]
        b = [rng.choice(alpha) for _ in range(rng.randint(0, 25))]
        seqs.append(
            {
                "a": a,
                "b": b,
                "opcodes": [
                    list(o)
                    for o in difflib.SequenceMatcher(
                        None, a, b, autojunk=False
                    ).get_opcodes()
                ],
            }
        )

    rules = []
    for _ in range(300):
        p, inv, t = (
            round(rng.random(), 4),
            round(rng.random(), 4),
            rng.choice([0.67118, 0.5, 0.96889]),
        )
        p = rng.choice([p, t, 0.0, 1.0]) if rng.random() < 0.1 else p
        rules.append(
            {
                "p": p,
                "inv": inv,
                "t": t,
                "verdict": verdict(p, inv, t),
                "strength": strength(p, t),
            }
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {"cases": cases, "tokenizer": tok_only, "opcodes": seqs, "rules": rules},
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )
    print(
        f"{OUT}: {len(cases)} texts, {len(seqs)} opcode pairs, {len(rules)} verdicts, {OUT.stat().st_size // 1024} KB"
    )


if __name__ == "__main__":
    main()
