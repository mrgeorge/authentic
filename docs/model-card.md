---
license: cc-by-nc-sa-4.0
language:
  - en
base_model: Qwen/Qwen3.5-2B-Base
library_name: mlx
pipeline_tag: text-classification
tags:
  - ai-text-detection
  - machine-generated-text
  - lora
---

# Authentic v1: an AI-text detector for work writing, small enough to run in the browser

> **Written with Claude Code**, from the evaluation results in the [code repository](https://github.com/mrgeorge/authentic).
> Most of the model's code and its documentation were written the same way.

Authentic v1 estimates whether an English text reads as AI-generated, AI-assisted or human-written. It is tuned
for work writing: LinkedIn-style posts of a few sentences or more, and documents such as pitches, proposals,
announcements and design docs. It gives:

- a **document verdict** with calibrated bands ("likely AI", "unsure", "likely human") and abstention under 75 words;
- an **involvement score** from 0 to 1 (how much of the text AI wrote or edited);
- **token spans** in three classes (human, AI-assisted, AI-generated), to show which passages read as AI.

It is the model inside the Authentic browser extension, for
[Chrome](https://chromewebstore.google.com/detail/cpgmmackaikogdhgkmangkfmlnepbcpg) (live) and
[Firefox](https://addons.mozilla.org/en-US/firefox/addon/authentic-detect-ai-text/) (not yet live), where a 4-bit
build runs on the user's GPU with WebGPU and nothing leaves the device.

**A verdict is a signal to read more closely, not proof of how a text was written.** See "Intended use" below.

In the code repository this run is called **v1-j**.

## Model

- **Backbone:** [Qwen3.5-2B-Base](https://huggingface.co/Qwen/Qwen3.5-2B-Base) (Apache 2.0), with LoRA (rank 16 on
  the top 16 of 24 layers).
- **Heads:**
  - a document head with attention pooling, giving P(AI) and involvement;
  - a 3-class token head for spans;
  - a surprisal channel: the frozen base model's per-token surprisal and entropy (raw and averaged over 16 and 64
    tokens) feed the token head, and their per-text statistics feed the document head.
- **Input:** every text is canonicalized first (layout and typography are normalized away, homoglyphs undone), and
  read in 512-token windows with stride 384. P(AI) is the highest window's.
- **Training:** 12,000 steps of 100–300-word crops on an M4 Pro, about 14 hours.

![Architecture: a shared trunk, a fine-tuned top with document and token heads, and a second pass of the untuned base model that gives the surprisal channel](architecture.png)

## Files

| File | What it is |
|---|---|
| `weights.safetensors` | the LoRA and head weights (MLX, float32, 45 MB); no base-model weights are included |
| `config.json` | the run's settings (backbone, LoRA layers and rank, heads, token limit, training data versions) |
| `calibration.json` | the calibrated bands for this model |
| `calibration-browser.json` | the bands for the extension's 4-bit WebGPU build, whose scores run lower |
| `architecture.png` | the figure above |

The base model, [Qwen3.5-2B-Base](https://huggingface.co/Qwen/Qwen3.5-2B-Base), is downloaded from its own
repository at load time. The extension's 4-bit WebGPU build (weights and tokenizer) is published separately as
[mattneligeorge/authentic-v1-webgpu](https://huggingface.co/mattneligeorge/authentic-v1-webgpu).

## How to use it

The model needs the code in [the Authentic repository](https://github.com/mrgeorge/authentic) (Apache 2.0): the
canonicalizer, the windows and the heads are part of the model's input and output. On Apple silicon:

```bash
git clone https://github.com/mrgeorge/authentic && cd authentic && uv sync
uv run hf download mattneligeorge/authentic-v1 --local-dir runs/models/v1-j
```

To score text files, name them all in one command. The model loads once, then each file gets a line with its
name, verdict, P(AI), involvement and word count:

```bash
uv run authentic-score essays/*.txt
```

`--jsonl` prints the full result for each file instead, in the server's format below, with the passages that read
as AI. Files are read as UTF-8 plain text; convert Word or PDF files to text first. `uv run authentic-score --help`
lists the options.

To score from another program, run the local server and send it texts, up to 32 per request:

```bash
uv run python -m authentic.server --backend v1
```

Then send texts to it:

```bash
curl -s http://127.0.0.1:8787/score -H 'content-type: application/json' \
  -d '{"items": [{"id": "1", "text": "Paste a post or a document of 75 words or more here."}]}'
```

Each result has a `verdict` (`ai`, `mixed`, `unsure`, `human` or `not_enough_signal`), `p_ai`, `involvement`,
and `spans` with character offsets and a class.

Or install the browser extension, which needs no setup: a browser with WebGPU (Chrome or Edge 120 or later, or
Firefox with WebGPU on), a GPU with 16-bit float support in WebGPU, and about 1 GB of GPU memory. On Linux, browsers
are still enabling WebGPU one GPU family at a time. The
[extension's README](https://github.com/mrgeorge/authentic/blob/main/extension/README.md) has the details.

## Results

Every number here comes from the evaluation code in [the code repository](https://github.com/mrgeorge/authentic)
(see "Reproducing the evaluation" below). All test numbers are for the full-precision (MLX) model unless marked
"browser". Thresholds are set on human text: TPR at 1% FPR means the share of AI texts caught when 1% of that set's
humans are flagged.

### Target sets

`work_docs` is 420 pre-ChatGPT work documents with AI versions by Claude Opus 5.5 and Sonnet 5.5; `linkedin` is
300 LinkedIn posts (2016 to early 2021) from 25 authors held out of training. Their AI versions were written from a
brief, from notes, or by polishing the human text. Opus 5.5 is not a training generator.

**All AI texts**, every way they were written:

| Set | Length | TPR at 1% FPR |
|---|---|---|
| work_docs | full | 95.2 |
| work_docs | first 100 words | 85.9 |
| linkedin | full | 87.0 |
| linkedin | first 100 words | 85.9 |
| RAID (our sample of its train split, no attack) | full | 88.0 |

**The hard case: human drafts that AI polished.** These are a subset of the rows above. Each starts from a human
draft that the AI revised, so the human's content and structure remain. They are measured on the test sets at 100
words only:

| Set | Length | TPR at 1% FPR |
|---|---|---|
| work_docs, polished human drafts | first 100 words | 53.8 |
| linkedin, polished human posts | first 100 words | 42.5 |

### False positives on human writing

At the validation threshold (1% of validation humans flagged), full length:

| Human text | Flagged |
|---|---|
| FineWeb, 50,000 web documents from late 2020 | 0.70% (0.63–0.78) |
| ICNALE, Asian university learners of English | 0.81% |
| ICNALE, native-speaker control | 2.75% |
| ELLIPSE, US English learners, grades 8–12 | 1.53% |
| PELIC, English-language institute learners | 3.85% (0.67% above 200 words) |
| TOEFL essays (Liang et al.) | 7.8% (3.2–15.4; n = 90, all under 200 words) |
| GEDE, BAWE and PERSUADE essays | 0.46% and 0 of 75 |

**Length drives false positives.** Across the learner-English sets: 8.6% under 100 words, 5.4% at 100–150, 2.6%
at 150–200 and about 1% above 200. Above 200 words, learners are flagged no more often than native writers.

### Calibrated bands, out of sample

The bands promise at most 1% of humans in "likely AI" and at most 5% of AI texts in "likely human". On the test
sets with clean human labels, humans in "likely AI" ranged from 0.4% to 1.7% for the MLX model and from 0.0% to
1.7% for the browser build. The MLX bands exceed their promise on long pre-2023 web text (1.7%, interval 1.2–2.4%).
For the browser bands, which the extension uses, no set's interval lies wholly above 1%. AI text from other
pipelines (RAID) is called "likely human" at about 8–15%, above the 5% promise.

### Rewriting and editing

- **Humanizing prompt:** AI documents rewritten by Opus 5.5 or Sonnet 5.5 to sound human are still caught at 99.8%
  (one prompt; no third-party humanizer tools tested).
- **GEDE:** essays written by AI 100%, paraphrased by DIPPER 89%, human essays improved by AI 55%.
- **OpAI-Bench (repeated AI editing of a human document):** only 41% of the final version is flagged, although it is
  about 99% AI-written by characters. See limitations.

### Spans

On validation splices, within-document AUROC is 0.841 (which words in a document the AI wrote). Boundaries are
loose: boundary F1 within 5 words is about 0.12.

### The browser build

The 4-bit WebGPU build matches the full model's detection rate at 1% FPR on validation once its threshold is refit
(it has its own bands). On an M4 Pro it reads about 370 tokens per second, about half a second for a typical post (measured on native
Metal). The surprisal channel makes it about twice as slow as a model without one.

### Reproducing the evaluation

The code repository's [docs/reproducing.md](https://github.com/mrgeorge/authentic/blob/main/docs/reproducing.md)
has every step, from building the data to scoring the test sets and the browser build.

## Limitations

- **Short text.** No verdict under 75 words. False positives concentrate under 150 words.
- **Not for grading or hiring.** The learner-English results do not make this safe for judging short student or
  applicant writing. Short TOEFL essays were flagged at 7.8%.
- **Text AI edited many times over** mostly reads as human (OpAI-Bench). Edits by GPT-5.4 are flagged least (7.7%).
- **Lightly polished human drafts** are often missed, especially at 100 words.
- **Short social posts** (MultiSocial: Telegram, WhatsApp, X and others) are a weak spot; most are under the 75-word
  floor anyway.
- **AI text from older pipelines.** On RAID, base models sampled at temperature 1 are mostly missed. The product's
  case is current chat models.
- **Test sets were read during development.** `work_docs` and `linkedin` share the training pipeline, and only 3
  LinkedIn authors are in validation. One training seed.
- **English only.**

## Intended use

- **For:** a reader's own judgment about what they are reading, and research on AI-text detection.
- **Not for:** decisions about people, such as discipline, grading, hiring, moderation or accusations. A score on
  someone's writing is not evidence that they used AI.

## Training data

- **Human text (all from before ChatGPT):** work documents and professional web pages from WildAI-monthly
  (CC BY-NC-SA 4.0), Rust RFCs, Python PEPs and Kubernetes KEPs, Enron work email (AESLC, research use), and
  LinkedIn posts from a public Kaggle scrape.
- **AI text:** written for this project from briefs and notes, as polished human drafts, as short posts and as
  splices, by Claude Sonnet 5.5 and Haiku 5.5, Gemini 3.6 Flash, Gemma 4 26B and Ministral 3 14B. No GPT model and no
  Claude Opus text was trained on.
- **Other pipelines' AI text:** MAGE (Apache 2.0) and the M4GT part of the COLING 2025 MGT set, about 30% of each
  batch.

The texts are not redistributed. The code repository has the recipe to rebuild them (`docs/data.md`).

## License

- **These weights:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), for non-commercial use,
  because part of the training text carries that license and other parts are for research use only.
- **The base model**, Qwen3.5-2B-Base, is Apache 2.0, and its parts of any merged build stay under it.
- **The code** is Apache 2.0.

## Citation

<!-- TODO: replace with the paper once it is on arXiv. -->

```bibtex
@misc{authentic2026,
  title  = {Authentic v1: a small open detector for AI-written work text},
  author = {Neligeorge, Matt},
  year   = {2026},
  url    = {https://huggingface.co/mattneligeorge/authentic-v1}
}
```
