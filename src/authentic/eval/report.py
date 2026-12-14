"""Turn cached scores into the baseline detectors' report (markdown).

    uv run python -m authentic.eval.report --out runs/reports/baselines.md [--findings notes.md]

Thresholds are always set on human texts at a target FPR. Two flavours are reported:
- in-distribution: threshold from the same test set's humans (the optimistic, paper-style number)
- transferred:     threshold from RAID humans, applied to other test sets' humans (what a deployed
                   detector with a fixed threshold actually experiences on new text)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from authentic import DOC_DISCLOSURE, EVAL_DIR
from authentic.detectors.registry import ABLATIONS, DETECTORS
from authentic.eval import metrics as M
from authentic.eval.run import load_scores

FPR = 0.01
NO_ATTACK = ["none", "human_only", "cowritten"]


def collect(
    testset: str, clean: bool = True, detectors=DETECTORS
) -> tuple[pd.DataFrame, list[str], set[str]]:
    """Test set joined with every cached score column. Returns (df, variant names, probability variants).

    clean=True drops rows flagged as cookie/consent boilerplate (see testsets._BOILERPLATE).
    """
    df = pd.read_parquet(EVAL_DIR / f"{testset}.parquet")
    if clean:
        df = df[~df["boilerplate"]].reset_index(drop=True)
    variants, prob = [], set()
    for det_name in detectors:
        s = load_scores(testset, det_name)
        if s is None:
            continue
        cols = [c for c in s.columns if c != "id"]
        renamed = {c: f"{det_name}/{c}" for c in cols}
        df = df.merge(s.rename(columns=renamed), on="id", how="left")
        df[f"_scored:{det_name}"] = df["id"].isin(s["id"])
        variants += renamed.values()
        if c_prob := {"p_ai"} & set(cols):  # classifiers expose calibrated-ish P(AI)
            prob |= {f"{det_name}/{c}" for c in c_prob}
    # Pangram's own labels (ref_pangram) are not added as a variant: on wild_2026 they *are* the labels.
    for v in variants:  # scored-but-NaN (too short) -> lowest score, i.e. the detector abstains as "human"
        col = df[v].astype(float)
        seen = col[df[_scored_col(v)]]
        df[v] = col.fillna(seen.min() - 1 if seen.notna().any() else 0.0)
    return df, variants, prob


def _scored_col(variant: str) -> str:
    return f"_scored:{variant.split('/')[0]}"


def _s(df: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Rows this variant's detector has scored so far (lets the report run on partial results)."""
    return df[df[_scored_col(variant)]]


def coverage(sets: dict[str, tuple]) -> str:
    rows = []
    for ts, (df, variants, _) in sets.items():
        for det in sorted({v.split("/")[0] for v in variants}):
            n = int(df[f"_scored:{det}"].sum())
            rows.append(
                {
                    "test set": ts,
                    "detector": f"`{det}`",
                    "scored": f"{n} / {len(df)}",
                    "%": _fmt(n / len(df), pct=True),
                }
            )
    return _table(rows, ["test set", "detector", "scored", "%"])


def _fmt(x: float, pct: bool = False) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{100 * x:.1f}" if pct else f"{x:.3f}"


def _table(rows: list[dict], cols: list[str]) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    out += ["| " + " | ".join(str(r.get(c, "–")) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def headline(sets: dict[str, tuple], order: list[str]) -> str:
    """AUROC and TPR@1%FPR (in-distribution thresholds), full-length texts."""
    variants = sorted({v for _, vs, _ in sets.values() for v in vs})
    rows = []
    for v in variants:
        r = {"detector / score": f"`{v}`"}
        for ts in order:
            if ts not in sets or v not in sets[ts][1]:
                continue
            df = sets[ts][0]
            f = df[(df.length_bucket == "full") & (df.attack.isin(NO_ATTACK))]
            f = _s(f, v)
            if f.label.nunique() < 2:
                continue
            r[f"{ts} AUROC"] = _fmt(M.auroc(f.label, f[v]))
            r[f"{ts} TPR@1%"] = _fmt(M.tpr_at_fpr(f.label, f[v], FPR), pct=True)
        rows.append(r)
    cols = ["detector / score"] + [
        f"{ts} {m}" for ts in order if ts != "wild_pre2023" for m in ("AUROC", "TPR@1%")
    ]
    return _table(rows, cols)


def transfer(sets: dict[str, tuple]) -> str:
    """Threshold at 1% FPR on RAID humans (full length) -> realized FPR on other human pools."""
    if "raid" not in sets:
        return "_RAID scores missing._"
    raid = sets["raid"][0]
    ref = raid[(raid.label == 0) & (raid.length_bucket == "full")]
    rows = []
    for v in sets["raid"][1]:
        rv = _s(ref, v)
        t = M.threshold_at_fpr(rv[v], FPR)
        r = {
            "detector / score": f"`{v}`",
            "RAID humans (calib.)": _fmt(M.rate_above(rv[v], t), pct=True),
        }
        for ts in (
            "wild_pre2023",
            "wild_2026",
            "aitdna",
            "multisocial_en",
            "social_mirrors",
            "work_docs",
            "linkedin",
        ):
            if ts in sets and v in sets[ts][1]:
                d = _s(sets[ts][0], v)
                h = d[(d.label == 0) & (d.length_bucket == "full")]
                r[f"{ts} humans"] = _fmt(M.rate_above(h[v], t), pct=True)
                if ts in (
                    "wild_2026",
                    "multisocial_en",
                    "social_mirrors",
                    "work_docs",
                    "linkedin",
                ):
                    a = d[
                        (d.label == 1)
                        & (d.length_bucket == "full")
                        & d.attack.isin(NO_ATTACK)
                    ]
                    r[f"{ts} AI caught"] = _fmt(M.rate_above(a[v], t), pct=True)
        rows.append(r)
    cols = [
        "detector / score",
        "RAID humans (calib.)",
        "wild_pre2023 humans",
        "wild_2026 humans",
        "aitdna humans",
        "multisocial_en humans",
        "social_mirrors humans",
        "work_docs humans",
        "linkedin humans",
        "wild_2026 AI caught",
        "multisocial_en AI caught",
        "social_mirrors AI caught",
        "work_docs AI caught",
        "linkedin AI caught",
    ]
    return _table(rows, cols)


def pangram_reference(sets: dict[str, tuple]) -> str:
    if "wild_pre2023" not in sets:
        return ""
    d = sets["wild_pre2023"][0]
    f = d[d.length_bucket == "full"]
    flagged = (f["ref_pangram"] > 0.5).mean()
    return (
        f"Pangram 3.3.2 (labels shipped with WildAI-monthly) marks {_fmt(flagged, pct=True)}% of the "
        f"{len(f)} pre-ChatGPT web documents as majority AI / AI-assisted. Some of these may be pages "
        f"rewritten after their capture month, so this is an upper bound on its false-positive rate here."
    )


def length_curve(sets: dict[str, tuple], ts: str) -> str:
    if ts not in sets:
        return ""
    df, variants, _ = sets[ts]
    df = df[df.attack.isin(NO_ATTACK)]
    buckets = [b for b in ("50", "100", "200", "full") if b in set(df.length_bucket)]
    rows = []
    for v in variants:
        r = {"detector / score": f"`{v}`"}
        for b in buckets:
            f = _s(df[df.length_bucket == b], v)
            r[f"{b}w AUROC"] = _fmt(M.auroc(f.label, f[v]))
            r[f"{b}w TPR@1%"] = _fmt(M.tpr_at_fpr(f.label, f[v], FPR), pct=True)
        rows.append(r)
    label = {"50": "50w", "100": "100w", "200": "200w", "full": "full"}
    for r in rows:
        for b in buckets:
            for m in ("AUROC", "TPR@1%"):
                r[f"{label[b]} {m}"] = r.pop(f"{b}w {m}")
    return _table(
        rows,
        ["detector / score"]
        + [f"{label[b]} {m}" for b in buckets for m in ("AUROC", "TPR@1%")],
    )


def raid_breakdown(sets: dict[str, tuple], by: str, top_variants: list[str]) -> str:
    """TPR at the RAID-human 1% threshold, per generator or per attack."""
    if "raid" not in sets:
        return ""
    df = sets["raid"][0]
    df = df[df.length_bucket == "full"]
    human = df[df.label == 0]
    ai = (
        df[df.label == 1]
        if by == "attack"
        else df[(df.label == 1) & (df.attack == "none")]
    )
    if by == "generator":
        ai = ai.assign(generator=ai.generator.str.split("/").str[0])
    rows = []
    for g, sub in ai.groupby(by):
        r = {by: g, "n": len(sub)}
        for v in top_variants:
            r[v.split("/")[0] if v.endswith("/p_ai") else v] = _fmt(
                M.rate_above(_s(sub, v)[v], M.threshold_at_fpr(_s(human, v)[v], FPR)),
                pct=True,
            )
        rows.append(r)
    cols = [by, "n"] + [
        v.split("/")[0] if v.endswith("/p_ai") else v for v in top_variants
    ]
    return _table(rows, cols)


def mirror_breakdown(
    sets: dict[str, tuple], top_variants: list[str], ts: str = "social_mirrors"
) -> str:
    """TPR@1% (pooled human threshold, full length) by generator, decoding and domain/format."""
    if ts not in sets:
        return f"_{ts} not scored yet._"
    df = sets[ts][0]
    df = df[df.length_bucket == "full"]
    human = df[df.label == 0]
    ai = df[df.label == 1]
    groups = [("generator", g) for g in sorted(ai.generator.unique())]
    groups += [("decoding", d) for d in sorted(ai.decoding.unique()) if d != "n/a"]
    groups += [("format", f) for f in sorted(ai.domain.unique())]
    rows = []
    for col, val in groups:
        key = "domain" if col == "format" else col
        sub = ai[ai[key] == val]
        h = human if col != "format" else human[human.domain == val]
        r = {"slice": f"{col}: {val}", "n AI": len(sub), "n human": len(h)}
        for v in top_variants:
            name = v.split("/")[0] if v.endswith("/p_ai") else v
            th = M.threshold_at_fpr(
                _s(human, v)[v], FPR
            )  # always the pooled human threshold
            r[name] = _fmt(M.rate_above(_s(sub, v)[v], th), pct=True)
        rows.append(r)
    cols = ["slice", "n AI", "n human"] + [
        v.split("/")[0] if v.endswith("/p_ai") else v for v in top_variants
    ]
    return _table(rows, cols)


def span_section() -> str:
    from authentic.eval import spans

    path = spans.CACHE / "metrics.csv"
    if not path.exists():
        return "_Span baselines not run yet (`python -m authentic.eval.spans`)._"
    df = pd.read_csv(path)
    cols = list(df.columns)
    rows = [
        {c: (f"`{r[c]}`" if c == "method" else _fmt(r[c])) for c in cols}
        for _, r in df.iterrows()
    ]
    return spans.summary() + "\n\n" + _table(rows, cols)


ABLATION_SCORES = ("binoculars", "fastdetectgpt", "loglik", "logrank")


def ablation(order: list[str]) -> str:
    """Zero-shot model pairs compared on the rows every pair has scored (full length, no attacks, clean)."""
    names = ["zs-qwen35-2b", *(n for n in ABLATIONS if n.startswith("zs-"))]
    sets = {ts: collect(ts, detectors=names)[0] for ts in order}
    # A pair needs RAID (its thresholds come from there). Other test sets use the pairs that scored them.
    present = [n for n in names if f"_scored:{n}" in sets.get("raid", {})]
    if len(present) < 2:
        return "_Ablation pairs not scored yet._"
    sub, have = {}, {}
    for ts, d in sets.items():
        have[ts] = [n for n in present if f"_scored:{n}" in d]
        scored = np.logical_and.reduce([d[f"_scored:{n}"].to_numpy() for n in have[ts]])
        sub[ts] = d[(d.length_bucket == "full") & d.attack.isin(NO_ATTACK) & scored]
    raid, wild, pre, ait = (
        sub.get(k) for k in ("raid", "wild_2026", "wild_pre2023", "aitdna")
    )
    rows = []
    for n in present:
        for sc in ABLATION_SCORES:
            v = f"{n}/{sc}"
            t = M.threshold_at_fpr(raid.loc[raid.label == 0, v], FPR)
            r = {
                "pair": f"`{n}`",
                "score": sc,
                "RAID AUROC": _fmt(M.auroc(raid.label, raid[v])),
                "RAID TPR@1%": _fmt(
                    M.rate_above(raid.loc[raid.label == 1, v], t), pct=True
                ),
            }
            for dec in ("greedy", "sampling+penalty"):
                r[f"RAID {dec}"] = _fmt(
                    M.rate_above(raid.loc[raid.decoding == dec, v], t), pct=True
                )
            if wild is not None and n in have["wild_2026"]:
                r["wild_2026 AUROC"] = _fmt(M.auroc(wild.label, wild[v]))
                r["wild_2026 TPR@1%"] = _fmt(
                    M.tpr_at_fpr(wild.label, wild[v], FPR), pct=True
                )
            if pre is not None and n in have["wild_pre2023"]:
                r["wild_pre2023 FPR"] = _fmt(M.rate_above(pre[v], t), pct=True)
            if ait is not None and n in have["aitdna"]:
                r["aitdna TPR@1%"] = _fmt(
                    M.tpr_at_fpr(ait.label, ait[v], FPR), pct=True
                )
            rows.append(r)
    sizes = ", ".join(
        f"{ts} {len(d)} ({int((d.label == 0).sum())} human)" for ts, d in sub.items()
    )
    missing = [
        f"`{n}` has no {ts} scores" for ts in sets for n in present if n not in have[ts]
    ]
    if missing:
        sizes += ". " + "; ".join(missing)
    cols = [
        "pair",
        "score",
        "RAID AUROC",
        "RAID TPR@1%",
        "RAID greedy",
        "RAID sampling+penalty",
        "wild_2026 AUROC",
        "wild_2026 TPR@1%",
        "wild_pre2023 FPR",
        "aitdna TPR@1%",
    ]
    return f"Rows scored by every pair: {sizes}.\n\n" + _table(rows, cols)


def calibration(sets: dict[str, tuple]) -> str:
    rows = []
    for ts, (df, _, prob) in sets.items():
        f = df[df.length_bucket == "full"]
        for v in sorted(prob):
            f = _s(df[df.length_bucket == "full"], v)
            rows.append(
                {
                    "test set": ts,
                    "detector": f"`{v}`",
                    "ECE": _fmt(M.ece(f.label, f[v])),
                    "mean P(AI) on humans": _fmt(f.loc[f.label == 0, v].mean()),
                }
            )
    return (
        _table(rows, ["test set", "detector", "ECE", "mean P(AI) on humans"])
        if rows
        else ""
    )


def build(out: Path, findings_path: Path | None = None) -> str:
    order = [
        ts
        for ts in (
            "raid",
            "work_docs",
            "linkedin",
            "wild_2026",
            "multisocial_en",
            "social_mirrors",
            "aitdna",
            "wild_pre2023",
        )
        if (EVAL_DIR / f"{ts}.parquet").exists()
    ]
    sets = {ts: collect(ts) for ts in order}
    sets = {ts: v for ts, v in sets.items() if v[1]}
    raw = (
        {"wild_2026 incl. boilerplate": collect("wild_2026", clean=False)}
        if "wild_2026" in sets
        else {}
    )
    findings = findings_path.read_text() if findings_path else ""
    best = [
        v
        for v in sets.get("raid", (None, [], None))[1]
        if v.split("/")[1] in ("binoculars", "fastdetectgpt", "p_ai", "tell_density")
    ]
    n = {
        ts: f"{d[d.length_bucket == 'full'].label.value_counts().to_dict()}"
        for ts, (d, _, _) in sets.items()
    }
    md = f"""# Baseline detectors

{DOC_DISCLOSURE}

_Tables generated by `python -m authentic.eval.report`; rows flagged as cookie/consent boilerplate are excluded unless noted. Labels: 1 = AI, 0 = human. Full-length texts are cut
to each detector's context (512 tokens for the zero-shot pair). Test-set sizes (full length, label: count):
{n}_

{findings}

## Coverage (results below use only rows scored so far; the runner scores in random order)

{coverage(sets)}

## Headline: in-distribution AUROC and TPR at 1% FPR (full length, no attacks)

Thresholds are set on each test set's own human texts, so this is the optimistic number.
`wild_2026` labels are Pangram's predictions, so its columns measure agreement with Pangram.

{headline(sets, order)}

Same metrics on `wild_2026` *including* cookie/consent-banner pages (28 human, 2 AI). Language models have
effectively memorized these templates, so they dominate the top of the human score distribution for
perplexity-style detectors:

{headline(raw, list(raw))}

## Does a fixed threshold survive new text? (false-positive rate after transfer)

Threshold set at 1% FPR on RAID human texts, then applied unchanged. Numbers are the share of *human*
texts flagged as AI (lower is better), except the last column.

{transfer(sets)}

{pangram_reference(sets)}

## Short text: performance by length (truncated to the first N words)

### work_docs (pre-ChatGPT organizational writing vs. Claude and Gemini documents from briefs and notes)
{length_curve(sets, "work_docs")}

### linkedin (2016–2021 LinkedIn influencer posts vs. Claude and Gemini posts from briefs and notes)
{length_curve(sets, "linkedin")}

### RAID (clean)
{length_curve(sets, "raid")}

### wild_2026 (Pangram labels)
{length_curve(sets, "wild_2026")}

### social_mirrors (short social texts: humans vs. local-model mirrors)
{length_curve(sets, "social_mirrors")}

### multisocial_en (real social posts vs. LLM rewrites)
{length_curve(sets, "multisocial_en")}

## work_docs: TPR at 1% FPR (pooled human threshold), by generator, workflow and document type

Human documents are pre-ChatGPT company announcements, "About us" pages, professional blog posts, explainer
articles and documentation pages (150–900 words). AI documents come from Claude Opus 5.5 and Sonnet 5.5 (via
the Claude Code CLI with a plain system prompt) and Gemini 3.6 Flash (API). "decoding" here is the workflow: `brief` (written from a
brief a local model extracted from the human document), `notes` (expanded from terse notes) or `polish`
(the human document itself, rewritten: AI-assisted). Generator and type rows include polished documents.
{mirror_breakdown(sets, best + [v for v in ("zs-qwen35-2b/loglik",) if v in sets.get("raid", (None, []))[1]], "work_docs")}

## linkedin: TPR at 1% FPR (pooled human threshold), by generator, workflow and post type

Human posts are 300 LinkedIn posts of 75+ words from 25 influencer accounts (12 each), 2016 to Feb 2021 (these
authors are kept out of training; the scrape caps posts at about 1,300 characters, so longer ones end mid-sentence). AI posts come from the
same three generators and workflows as `work_docs`. "format" is the post's media type.
{mirror_breakdown(sets, best + [v for v in ("zs-qwen35-2b/loglik",) if v in sets.get("raid", (None, []))[1]], "linkedin")}

## multisocial_en: TPR at 1% FPR (pooled human threshold), by generator and platform

English MultiSocial posts of 20+ words (train and test splits), AI posts matched to the humans on platform and
length band. The generators are 2024-era (GPT-3.5, Gemini 1.0, Mistral-7B, Vicuna-13B, Aya-101, OPT-IML-30B,
Eagle-7B). "format" below means platform.
{mirror_breakdown(sets, best + [v for v in ("zs-qwen35-2b/loglik",) if v in sets.get("raid", (None, []))[1]], "multisocial_en")}

## social_mirrors: TPR at 1% FPR (pooled human threshold), by generator, decoding and format

Human texts are pre-ChatGPT comments, reviews, forum answers, personal blog posts and bios (60–250 words).
Each AI text was written by a local model asked for a different text on the same topic, register and length.
Generators are not Qwen, so the zero-shot detectors are not scoring their own model family's output.
{mirror_breakdown(sets, best + [v for v in ("zs-qwen35-2b/loglik",) if v in sets.get("raid", (None, []))[1]])}

## Span-level: which words did the model write? (AITDNA, span notion)

Word-level labels from real co-writing sessions. "span F1" uses a threshold that flags 5% of words in
human-only documents; "oracle F1" is the best threshold in hindsight (an upper bound).

{span_section()}

## RAID: TPR at the RAID-human 1% threshold, by generator (clean)
{raid_breakdown(sets, "generator", best)}

## RAID: TPR at the RAID-human 1% threshold, by decoding setting (clean)

RAID generated each prompt with greedy decoding and with random sampling, each with and without a
repetition penalty. Sampling with a penalty is closest to how chat products generate text.
{raid_breakdown(sets, "decoding", best + [v for v in ("zs-qwen35-2b/loglik", "zs-qwen35-2b/logrank") if v in sets.get("raid", (None, []))[1]])}

## Zero-shot model-pair ablation

Same statistics computed with different observer (base) / performer (instruct) pairs. All pairs are compared
on the same rows. RAID columns use a threshold at 1% FPR on RAID humans; "wild_pre2023 FPR" is that same
threshold applied to pre-ChatGPT web pages (the target is 1.0). `wild_2026` and `aitdna` use their own thresholds.

{ablation(order)}

## RAID: TPR at the RAID-human 1% threshold, by attack
{raid_breakdown(sets, "attack", best)}

## Calibration of probability outputs (full length)
{calibration(sets)}
"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    return md


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs/reports/baselines.md"))
    p.add_argument(
        "--findings", type=Path, help="a hand-written summary to put at the top"
    )
    args = p.parse_args()
    build(args.out, args.findings)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
