# Training data

> Written with Claude Code.

How to rebuild the data Authentic v1 trained on. **None of it is redistributed:** several sources are
non-commercial or forbid redistribution, so the code downloads and builds everything locally under `data/`, which
is never committed.

## Rebuilding it

```bash
# Human work documents and their AI counterparts (round 1)
uv run python -m authentic.eval.sources                              # WildAI-monthly and the test-set sources, into data/raw/
uv run python -m authentic.data.worksrc fetch && uv run python -m authentic.data.worksrc extract   # RFCs, PEPs, KEPs, Enron
uv run python -m authentic.data.workdocs select --pool train
uv run python -m authentic.data.workdocs select --pool train --linkedin   # needs the Kaggle CSV in data/raw/linkedin/
uv run python -m authentic.data.workdocs briefs --pool train         # a local model writes a brief per document
uv run python -m authentic.data.workdocs generate --pool train --model gemma4-26b   # and each training generator below

# Round 2: splices, more polished drafts, short posts
uv run python -m authentic.data.round2 assign
uv run python -m authentic.data.round2 generate --model claude-haiku-5-5   # and each training generator

# AI text from other pipelines (MAGE, M4GT)
uv run python -m authentic.data.external

make data                                         # assemble data/train/{train,val}.parquet
uv run python -m authentic.eval.shortcuts         # check that layout and formatting don't give the label away
```

Generation is cached, resumable and append-only. API generators read `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` or
`OPENAI_API_KEY`; Claude can also run through the Claude Code CLI (`claude -p`). Local models (Gemma, Ministral) run
with MLX. `uv run python -m authentic.data.workdocs usage` shows today's use against each quota.

v1 trained on data version `86b245d0ad3a` (90,328 training rows) and external version `371e3a673f21` (40,000 rows).

## Human text

Everything human predates ChatGPT (2022-11-30), and each date is provable rather than claimed:

| Source | Date evidence | Kinds |
|---|---|---|
| WildAI-monthly web sample | Common Crawl capture month, Jan 2021 – Oct 2022 | company announcements, "About us" pages, product pages, support articles, how-to guides, professional blog posts, explainers, documentation |
| Rust RFCs, Python PEPs, Kubernetes KEPs | each repository at its last commit before 2022-11-01 | design proposals |
| Enron emails (AESLC) | written 1999–2002 | work emails |
| LinkedIn influencer posts (Kaggle scrape) | posted 2016 – Feb 2021 | LinkedIn posts |

A prose filter rejects menus, link lists and extraction debris but keeps headings and lists. Duplicates, cookie
banners, code, tables and markup are removed, and hard wrapping is undone.

The training pool is 24,149 documents (21,823 train, 2,326 validation): about 5,000 work emails, 4,800 company
announcements, 2,900 product pages, 2,700 "About us" pages, 1,400 support articles, 1,200 how-to guides, 1,200 design
proposals, 1,100 blog posts, 700 explainers and documentation pages, and 3,100 LinkedIn posts (at most 150 per
author).

## AI text

Each human document gets one generator and one workflow, by rotation:

- **`brief`** (half): a local model (Gemma 4 26B) writes a brief from the human document (audience, goal, key
  points, tone), and the generator writes a new document from it.
- **`notes`** (a quarter): the generator expands terse notes into a finished document.
- **`polish`** (a quarter, AI-assisted): the generator edits the human text with one of ten edit types, from a
  copyedit to a full rewrite. Each type has four phrasings for training, one for validation and one for test.

Round 2 (`authentic.data.round2`) adds, on other training humans:

- **splices**: the generator writes a passage into the human document without seeing what was there. It replaces
  1–4 sentences, inserts 1–3, or finishes the document from two thirds of the way in. Every inserted word is
  AI-written and every kept word human, which gives the token head exact labels;
- a second set of **polished drafts**;
- **short posts** of 75–150 words, at the product's length floor.

Each training document also gets a style: plain (60%), "humanizer" (25%, a list of AI-writing habits to avoid), or
a busy or casual persona (15%), so some positives are deliberately hard (`authentic.data.styles`).

**Training generators:** Claude Sonnet 5.5 and Haiku 5.5, Gemini 3.6 Flash, Gemma 4 26B-A4B and Ministral 3 14B.
**Test-only generators:** Claude Opus 5.5, and every OpenAI model (GPT-6.1 Sol, GPT-5.5, gpt-oss).

**Quality gates** (`authentic.data.gates`). Chat framing ("Here's a polished version:", "Would you like me to…")
and placeholder-only lines are stripped. A generation is then dropped if it:

- still has a fill-in-the-blank placeholder after one retry, or an email address the human text didn't have;
- is a refusal, under 30 words, or outside 0.33–3× the human document's length;
- was written from a brief or notes but shares a 15-word run with the human text;
- is an edit that changed under 2% of the words;
- near-duplicates an earlier generation.

## Other pipelines' AI text

`authentic.data.external` adds AI text that our pipeline didn't write, about 30% of each training batch, from
MAGE (`yaful/MAGE`, Apache-2.0) and the M4GT part of `Jinyan1/COLING_2025_MGT_en`. As shipped, their rows teach
shortcuts, so:

- OpenAI models are dropped (they are test-only);
- MAGE's AI continuations repeat 10–30 words of the human original, which are cut; humans lose an opening of the
  same length;
- AI rows that copy human rows, duplicates and texts found under both labels are dropped;
- sources that fail the shortcut audit (WikiHow) are dropped;
- each source contributes equal numbers of human and AI texts in every length bin.

That leaves 20,000 human and 20,000 AI texts for training (11 sources, 31 generators) and 2,500 of each for
validation. Validation holds out two generators (Cohere, GLM-130B) and two sources (CMV, PeerRead), so checkpoints
are selected on pipelines the model didn't train on.

## Splits

Fixed in `authentic.data.splits`:

- **No test leakage:** no test document enters training (matched by id or normalized text), and no website with
  a page in a test set.
- **No shared passages:** a pool document sharing two or more 13-word runs with any test text is skipped.
- **Validation:** 10% of the pool, split by website, by LinkedIn author, or by document. A document and its AI
  rewrites never straddle train and validation.
- **LinkedIn by author:** 25 authors are test-only, so no author's voice is on both sides.

## The input the model sees

Stored text carries the label in its layout: web extraction joins paragraphs with one newline and models write
two, scrapes of LinkedIn posts have no line breaks, and models add titles and use other quote and dash styles.
Every text is canonicalized before training and at inference (`authentic.data.canonical`), and
`authentic.eval.shortcuts` measures what formatting signal is left: on validation, a layout-only probe sits at
AUROC 0.500. Run it on any new data version before training on it.

## Other pools

- `authentic.data.mirrors`: AI "mirrors" of short human social texts, for the `social_mirrors` test set.
- `authentic.data.humanize`: test-set AI documents rewritten to read as human, for the humanized test.
- `authentic.data.chains`: human documents edited by AI several times in a row.
- `authentic.data.hardneg`: human texts a trained run scores as AI-like, to train the next run on.

None of these are in v1's training data.

## Known issues

- Some pre-2023 SEO pages were machine-spun or templated, so a little of the "human" side wasn't written by a
  person.
- WildAI is a random web sample: small-business marketing dominates the corporate kinds.
- Enron emails are 20+ years old.
- Brief-based documents inherit the local model's reading of the human document.
- The external pool's generators are from 2021–2024, and share model families and genres with RAID and
  MultiSocial, so gains there are weaker evidence of generalization.

## Licences

| Source | Licence |
|---|---|
| WildAI-monthly | CC BY-NC-SA 4.0 (non-commercial) |
| Rust RFCs | MIT / Apache-2.0 |
| PEPs | public domain or CC0 |
| Kubernetes KEPs | Apache-2.0 |
| AESLC (Enron) | research use |
| LinkedIn influencer posts (Kaggle) | scraped posts; local use only |
| MAGE | Apache-2.0 |
| COLING 2025 MGT (M4GT) | none stated |

Generated text is subject to each provider's terms on using outputs.
