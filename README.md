# Authentic

> **Written with Claude Code.** Most of the code and documentation in this repository were written with Claude Code.

Authentic is a small open model that spots AI-written text in work writing (LinkedIn posts, announcements,
proposals, design docs, emails), and a Chrome extension that runs it in your browser. As you scroll, it labels
posts, comments and documents that read as AI-written and highlights the passages that read that way. The model
runs on your GPU with WebGPU, so nothing you read leaves your computer.

- **Chrome extension:** [Authentic: Detect AI Text](https://chromewebstore.google.com/detail/cpgmmackaikogdhgkmangkfmlnepbcpg)
- **Project site:** [authentic.mattneligeorge.com](https://authentic.mattneligeorge.com)
- **Model weights and card:** [mattneligeorge/authentic-v1](https://huggingface.co/mattneligeorge/authentic-v1)

![A post labelled "Reads as AI", with its AI-written passages highlighted and an open card showing a strong signal and the share of the text that reads as AI-generated](extension/store/captures/details.png)

## What makes it interesting

- **It runs in the browser.** The detector is a 2-billion-parameter model (Qwen3.5-2B-Base with LoRA and three
  small heads), compiled with MLC to 4-bit WebGPU. It reads a typical post in about half a second on an M4 Pro, and
  the extension's download, model included, is about 1 GB. No server, no account, no telemetry.
- **Three outputs from one pass:** a document verdict with calibrated bands ("likely AI", "unclear", "likely
  human"), an estimate of how much of the text AI wrote or edited, and token-level spans in three classes (human,
  AI-assisted, AI-generated).
- **A surprisal channel.** Besides its fine-tuned reading, the model runs a second pass with the LoRA switched off
  and feeds the untuned base model's per-token surprisal and entropy into both heads. In the browser this means
  statistics over the whole 248k-token vocabulary at every position, computed in chunks on the GPU.
- **Human text with provable dates.** Every human training text predates ChatGPT, dated by Common Crawl capture,
  git history or post date. The AI side was written for this project from briefs, from notes, by polishing the
  human text, and by splicing AI passages into human documents, which gives the span head exact word-level labels.
  Some test generators (Claude Opus 5.5 and every OpenAI model) never write training data.
- **No formatting shortcuts.** Scraped human text and fresh model output differ in layout and typography, which a
  detector learns instead of the writing. Every text is canonicalized before training and inference, and an audit
  (`authentic.eval.shortcuts`) checks that layout alone predicts nothing.
- **Calibrated, and honest about limits.** Bands are fitted per length bucket so that at most 1% of validation
  humans land in "likely AI"; under 75 words there is no verdict at all.

![Architecture: layers 0–7 run once; layers 8–23 run twice, once with LoRA for the heads and once as the untuned base model for the surprisal channel](docs/architecture.png)

## How well it works

TPR at 1% FPR (the share of AI texts caught when 1% of human texts are flagged), full-precision model:

| Test set | Full text | First 100 words |
|---|---|---|
| Work documents by Claude Opus and Sonnet 5.5 (420 human documents) | 95.2% | 85.9% |
| LinkedIn posts by 25 held-out authors (300 human posts) | 87.0% | 85.9% |
| Of which: human drafts that AI polished | | 42.5–53.8% |

- **False positives on human writing:** 0.70% of 50,000 web documents from 2020, before ChatGPT. Above 200 words,
  English learners are flagged no more often than native writers; under 150 words, false alarms are more common.
- **Rewriting:** AI documents that Claude rewrote to sound human (with one prompt) are still caught at 99.8%.
- **Weak spots:** text that AI edited many times over mostly reads as human, lightly polished drafts are often
  missed, and AI text from older pipelines (sampled base models) is mostly missed.

The [model card](docs/model-card.md) has the full results, limitations and intended use. **A label is a signal to
read more closely, not proof of how a text was written. Don't use it to judge people's writing.**

## Running it

### In Chrome

Install it from the [Chrome Web Store](https://chromewebstore.google.com/detail/cpgmmackaikogdhgkmangkfmlnepbcpg).
It needs Chrome 120 or later with WebGPU and a GPU that supports 16-bit floats in WebGPU (Macs with Apple silicon,
most recent Windows and ChromeOS machines), and about 1 GB of GPU memory. To build it yourself, see
[extension/README.md](extension/README.md).

### As a local server (Apple silicon)

The Python side uses MLX, so it needs a Mac with Apple silicon, Python 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/mrgeorge/authentic && cd authentic && uv sync
uv run hf download mattneligeorge/authentic-v1 --local-dir runs/models/v1-j
uv run python -m authentic.server --backend v1        # http://127.0.0.1:8787
```

```bash
curl -s http://127.0.0.1:8787/score -H 'content-type: application/json' \
  -d '{"items": [{"id": "1", "text": "Paste a post or a document of 75 words or more here."}]}'
```

Each result has a `verdict` (`ai`, `mixed`, `unsure`, `human` or `not_enough_signal`), `p_ai`, `involvement`, and
`spans` with character offsets and a class. The base model is downloaded from Hugging Face on first use. The
extension's development build can score through this server instead of in the browser.

### The example viewer

```bash
uv run python -m authentic.viewer     # http://127.0.0.1:8790
```

A local page for flipping through any dataset's texts, with each run's verdict and spans beside the ground truth,
filters for false positives and negatives, and notes. See [docs/viewer.md](docs/viewer.md).

## Reproducing the model

Training and evaluation run locally on Apple silicon with MLX; v1 trained in about 14 hours on an M4 Pro with
48 GB of memory.

1. **Data.** Build the human pool, generate its AI counterparts and assemble `data/train/`:
   [docs/data.md](docs/data.md). Nothing is redistributed; every source is downloaded and built locally.
2. **Train.** v1's recipe:

   ```bash
   uv run python -m authentic.model.train --name v1-j --steps 12000 --batch 8 --micro 4 --lr 2e-4 --warmup 100 \
     --lora-layers 16 --rank 16 --w-inv 0.5 --w-tok 0.5 --crop-labels --surprisal --involvement single \
     --sample kind --without-replacement --linkedin-share 0.25 --normalize canon-2 --jitter 0.2 \
     --external 0.3 --external-val-limit 2000 --eval-every 2000 --val-limit 2000 --select mean --seed 0
   ```

   Runs are tracked locally with Trackio (`uv run trackio show --project authentic`), and checkpoints go to
   `runs/models/<name>/`.
3. **Calibrate.** Score validation at 75, 100 and 150 words and in full, then fit the bands:

   ```bash
   for n in 75 100 150; do uv run python -m authentic.eval.val100 v1-j $n; done
   uv run python -m authentic.eval.run --detectors authentic-v1-j-win --testsets trainset
   uv run python -m authentic.model.fit_calibration --run v1-j --write
   ```
4. **Evaluate.** Build the test sets and score them:

   ```bash
   uv run python -m authentic.eval.sources       # RAID, WildAI-monthly, AITDNA into data/raw/
   uv run python -m authentic.eval.testsets      # the test sets, into data/eval/
   uv run python -m authentic.eval.run --detectors authentic-v1-j authentic-v1-j-win
   uv run python -m authentic.eval.newsets --run v1-j
   ```

   The same harness scores the open baselines (Binoculars and Fast-DetectGPT on Qwen3.5, desklib, EditLens,
   Greyscope and others; `authentic.detectors.registry`) and writes a comparison with
   `uv run python -m authentic.eval.report`.
5. **Put it in the browser.** Compile the run with MLC-LLM for WebGPU ([tools/mlc/README.md](tools/mlc/README.md)),
   then build and package the extension with it ([extension/README.md](extension/README.md)).

## Test sets

| Name | What it is |
|---|---|
| `work_docs` | 420 pre-ChatGPT work documents (announcements, "About us" pages, blog posts, explainers, documentation, Rust RFCs, Python PEPs, Kubernetes KEPs, Enron emails), each with versions by Claude Opus 5.5 and Sonnet 5.5 written from a brief, from notes, or by polishing the human text |
| `linkedin` | 300 LinkedIn posts (2016 to early 2021) by 25 authors held out of training, with AI versions written the same ways |
| `raid` | a stratified sample of RAID (ACL 2024): 8 domains, 11 generators, adversarial attacks |
| `wild_pre2023` | random English web pages from 2021–2022, all human: false positives on messy real-world text |
| `wild_2026` | web pages from 2026 labelled by Pangram (agreement with Pangram, not ground truth) |
| `aitdna` | real human–AI co-writing sessions, with recorded authorship |
| `multisocial_en` | short social posts and LLM rewrites (MultiSocial, ACL 2025; access on request) |
| `social_mirrors` | 600 pre-ChatGPT comments, reviews and bios, each with an AI "mirror" on the same topic and length |

Every document also gets copies cut to its first 50 and 100 words. `authentic.eval.newsets` adds learner-English
essays (ICNALE, ELLIPSE, PELIC, TOEFL), FineWeb, GEDE, OpAI-Bench and humanized rewrites.

## Repository layout

```
src/authentic/data/       building the training pool, generations, splits, gates and canonical text
src/authentic/model/      the detector, training (MLX), calibration
src/authentic/eval/       test sets, scoring, metrics, reports
src/authentic/detectors/  our runs and the open baselines behind one interface
src/authentic/server/     the local /score server
src/authentic/viewer/     the example viewer
extension/                the Chrome extension (TypeScript), with its in-browser scorer
tools/mlc/                compiling a run with MLC-LLM for WebGPU and Metal, and checking it against MLX
tests/                    Python tests
docs/                     the model card, the data recipe, the viewer guide, the architecture figure
```

## Tests

```bash
uv run pytest -q
uv run ruff check src tests
cd extension && npm test && npm run e2e
```

CI (`.github/workflows/ci.yml`) runs all of these on Linux, on every pull request and push to `main`, in the `ci`
dependency group instead of `dev`: `uv sync --no-default-groups --group ci`. It adds mlx's CPU backend, which mlx
needs to import on Linux, and takes torch's CPU-only build, without PyPI's CUDA libraries.

## Licence

- **Code**, including the extension: [Apache License 2.0](LICENSE).
- **Model weights** (in the extension and on Hugging Face): [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/),
  for non-commercial use, because part of the training text is CC BY-NC-SA 4.0 (WildAI-monthly) and other parts are
  for research use only. The base model, Qwen3.5-2B-Base, is Apache 2.0, and its notice ships with the extension.
- **Data** is not in this repository. Each source keeps its own licence: see [docs/data.md](docs/data.md). Test
  sources: RAID (MIT), AITDNA (CC BY-SA 4.0), WildAI-monthly (CC BY-NC-SA 4.0), MultiSocial (access-restricted,
  evaluation only).
