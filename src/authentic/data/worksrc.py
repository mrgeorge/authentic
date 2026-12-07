"""Extra pre-ChatGPT human work documents: design proposals and work emails.

    uv run python -m authentic.data.worksrc fetch     # clone repos at their last commit before Nov 2022, get AESLC
    uv run python -m authentic.data.worksrc extract   # -> data/raw/workdocs_src/extracted.parquet

Sources (all text predates ChatGPT's release on 2022-11-30):
- Rust RFCs, Python PEPs and Kubernetes KEPs, read from each repository checked out at its last commit before
  2022-11-01. Design proposals are the closest public analogue of product requirements docs and pitches.
  We keep the opening of each proposal (summary / abstract, motivation, the start of the proposal) up to
  ~800 words, cut at a paragraph boundary, with code blocks, tables, link targets and template checklists
  removed and markdown/reST markup stripped (the AI side gets the same treatment).
- Enron work emails from AESLC (Zhang & Tetreault, ACL 2019), whose bodies are already cleaned of headers,
  signatures and quoted replies. Written 1999-2002.

Repositories are only read as text; nothing in them is executed.
"""

from __future__ import annotations

import argparse
import re
import subprocess

import pandas as pd

from authentic import RAW_DIR
from authentic.data.mirrors import strip_markdown
from authentic.eval.testsets import n_words

SRC = RAW_DIR / "workdocs_src"
REPOS = {
    "rfcs": "rust-lang/rfcs",
    "peps": "python/peps",
    "enhancements": "kubernetes/enhancements",
}
CUTOFF = "2022-11-01"
MAX_WORDS = 800


def fetch() -> None:
    SRC.mkdir(parents=True, exist_ok=True)
    for d, repo in REPOS.items():
        path = SRC / d
        if not path.exists():
            subprocess.run(
                ["git", "clone", "-q", f"https://github.com/{repo}.git", str(path)],
                check=True,
            )
        rev = subprocess.run(
            ["git", "-C", str(path), "rev-list", "-1", f"--before={CUTOFF}", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        subprocess.run(["git", "-C", str(path), "checkout", "-q", rev], check=True)
        print(d, rev)
    from huggingface_hub import snapshot_download

    snapshot_download("Yale-LILY/aeslc", repo_type="dataset", local_dir=SRC / "aeslc")


def _cut(text: str, max_words: int = MAX_WORDS) -> str:
    """Keep whole paragraphs up to `max_words`."""
    out, n = [], 0
    for para in re.split(r"\n\s*\n", text.strip()):
        w = len(para.split())
        if n + w > max_words and out:
            break
        out.append(para.strip())
        n += w
    return "\n\n".join(p for p in out if p)


def md_prose(md: str) -> str:
    md = re.sub(r"<!--.*?-->", "", md, flags=re.DOTALL)
    md = re.sub(r"```.*?```", "", md, flags=re.DOTALL)
    keep = []
    for ln in md.splitlines():
        s = ln.strip()
        if (
            # link definitions, Rust "[summary]: #summary" anchors
            re.match(r"^\[[^\]]+\]:\s", s)
            or re.match(r"^[-*] \[[ xX]\]", s)  # checklists
            or re.match(r"^[-*] \[[^\]]*\]\(#[^)]*\)$", s)  # tables of contents
            or s.startswith("|")  # tables
            or ln.startswith("    ")  # indented code
        ):
            continue
        keep.append(ln)
    text = "\n".join(keep)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\[[^\]]*\]", r"\1", text)  # reference-style links
    # headings become their own paragraph, so unwrap() doesn't glue them to the next line
    text = re.sub(r"^(#{1,6}\s.*)$", r"\n\1\n", text, flags=re.MULTILINE)
    text = strip_markdown(text.replace("`", ""))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def rst_prose(rst: str) -> str:
    keep = []
    for ln in rst.splitlines():
        s = ln.strip()
        if re.fullmatch(r"[=\-~^\"'`#*+]{3,}", s):
            keep.append("")  # section underline: end the heading's paragraph
            continue
        if s.startswith(".. ") or ln.startswith("    "):
            continue
        keep.append(ln)
    text = "\n".join(keep)
    text = re.sub(r":pep:`(\d+)`", r"PEP \1", text)
    text = re.sub(
        r":\w+:`([^`<]+?)(?:\s*<[^>]*>)?`", r"\1", text
    )  # :ref:`text <target>`
    text = re.sub(r"`([^`<]+?)\s*<[^>]*>`__?", r"\1", text)  # `text <url>`_
    text = re.sub(r"``([^`]+)``", r"\1", text)
    text = re.sub(r"`([^`]+)`_?", r"\1", text)
    text = re.sub(r"::\s*$", ":", text, flags=re.MULTILINE)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def unwrap(text: str) -> str:
    """Join hard-wrapped lines within each paragraph, keeping list items on their own lines.

    Fixed-width wrapping (PEPs) and one-sentence-per-line layout (AESLC) are artifacts AI text never has.
    """
    out = []
    for para in re.split(r"\n\s*\n", text):
        buf: list[str] = []
        for ln in para.splitlines():
            if buf and not re.match(r"\s*([-*•]|\d+[.)])\s", ln):
                buf[-1] = buf[-1].rstrip() + " " + ln.strip()
            else:
                buf.append(ln.rstrip())
        out.append("\n".join(b for b in buf if b.strip()))
    text = "\n\n".join(p for p in out if p.strip())
    return re.sub(r"[ \t]{2,}", " ", text)


_PUBLIC_DOMAIN = re.compile(
    r"^(Copyright|This document (has been placed|is placed|is) in the public domain.*)$"
)


def _drop_boilerplate(text: str) -> str:
    return "\n\n".join(
        p for p in text.split("\n\n") if not _PUBLIC_DOMAIN.match(p.strip())
    )


def _from_heading(text: str, names: tuple[str, ...]) -> str | None:
    """Text from the first heading line matching one of `names` (heading line dropped)."""
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if ln.strip().lstrip("#").strip().lower() in names:
            return "\n".join(lines[i + 1 :])
    return None


def extract_rfcs() -> list[dict]:
    rows = []
    for p in sorted((SRC / "rfcs" / "text").glob("*.md")):
        raw = p.read_text(errors="ignore")
        m = re.search(r"Start Date:\s*(\d{4}-\d{2}-\d{2})", raw)
        body = _from_heading(raw, ("# summary", "summary"))
        if body is None:
            continue
        rows.append(
            {
                "doc_id": f"rfc:{p.stem}",
                "source": "RFC (Rust)",
                "date": m and m.group(1),
                "text": md_prose(body),
            }
        )
    return rows


def extract_peps() -> list[dict]:
    rows = []
    for p in sorted((SRC / "peps").glob("pep-*.*")):
        if p.suffix not in (".txt", ".rst"):
            continue
        raw = p.read_text(errors="ignore")
        if "Status: Rejected" in raw[:1500] or "Status: Withdrawn" in raw[:1500]:
            pass  # rejected proposals are still human-written proposals; keep them
        m = re.search(r"^Created:\s*(.+)$", raw, flags=re.MULTILINE)
        body = _from_heading(rst_prose(raw), ("abstract",))
        if body is None:
            continue
        rows.append(
            {
                "doc_id": f"pep:{p.stem}",
                "source": "PEP (Python)",
                "date": m and m.group(1).strip(),
                "text": body,
            }
        )
    return rows


def extract_keps() -> list[dict]:
    rows = []
    for p in sorted((SRC / "enhancements" / "keps").glob("sig-*/*/README.md")):
        raw = p.read_text(errors="ignore")
        body = _from_heading(raw, ("## summary", "summary"))
        if body is None:
            continue
        y = p.parent / "kep.yaml"
        m = y.exists() and re.search(
            r"creation-date:\s*\"?([\d-]+)", y.read_text(errors="ignore")
        )
        rows.append(
            {
                "doc_id": f"kep:{p.parent.name}",
                "source": "KEP (Kubernetes)",
                "date": m and m.group(1),
                "text": md_prose(body),
            }
        )
    return rows


def extract_enron() -> list[dict]:
    df = pd.concat(
        [
            pd.read_parquet(p)
            for p in sorted((SRC / "aeslc" / "data").glob("*.parquet"))
        ],
        ignore_index=True,
    )
    col = "email_body" if "email_body" in df else df.columns[0]
    return [
        {
            "doc_id": f"enron:{i}",
            "source": "Enron email",
            "date": "1999-2002",
            "text": t.strip(),
        }
        for i, t in enumerate(df[col])
    ]


def extract() -> pd.DataFrame:
    rows = extract_rfcs() + extract_peps() + extract_keps() + extract_enron()
    df = pd.DataFrame(rows)
    df["text"] = df.text.map(lambda t: _cut(_drop_boilerplate(unwrap(t))))
    df["n_words"] = df.text.map(n_words)
    df = df[df.n_words >= 1]
    df["date"] = df["date"].astype(str)
    return df.reset_index(drop=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["fetch", "extract"])
    args = p.parse_args()
    if args.cmd == "fetch":
        fetch()
    else:
        df = extract()
        df.to_parquet(SRC / "extracted.parquet", index=False)
        print(
            df.groupby("source")
            .n_words.describe()[["count", "25%", "50%", "75%"]]
            .to_string()
        )


if __name__ == "__main__":
    main()
