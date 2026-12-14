# Reproducing the model

> Written with Claude Code.

How to rebuild Authentic v1 (`v1-j`) from scratch: data, training, calibration, evaluation, and the browser build.
Everything runs locally on Apple silicon with MLX. v1 trained in about 14 hours on an M4 Pro with 48 GB of memory.

Setup: a Mac with Apple silicon, Python 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/mrgeorge/authentic && cd authentic && uv sync
```

## 1. Data

Build the human pool, generate its AI counterparts and assemble `data/train/`: see [data.md](data.md). Nothing is
redistributed; every source is downloaded and built locally.

## 2. Train

v1's recipe:

```bash
uv run python -m authentic.model.train --name v1-j --steps 12000 --batch 8 --micro 4 --lr 2e-4 --warmup 100 \
  --lora-layers 16 --rank 16 --w-inv 0.5 --w-tok 0.5 --crop-labels --surprisal --involvement single \
  --sample kind --without-replacement --linkedin-share 0.25 --normalize canon-2 --jitter 0.2 \
  --external 0.3 --external-val-limit 2000 --eval-every 2000 --val-limit 2000 --select mean --seed 0
```

Runs are tracked locally with Trackio (`uv run trackio show --project authentic`), and checkpoints go to
`runs/models/<name>/`. To skip training, download the published weights instead:

```bash
uv run hf download mattneligeorge/authentic-v1 --local-dir runs/models/v1-j
```

## 3. Calibrate

Score validation at 75, 100 and 150 words and in full, then fit the bands:

```bash
for n in 75 100 150; do uv run python -m authentic.eval.val100 v1-j $n; done
uv run python -m authentic.eval.run --detectors authentic-v1-j-win --testsets trainset
uv run python -m authentic.model.fit_calibration --run v1-j --write
```

The bands are fitted per length bucket so that at most 1% of validation humans land in "likely AI"; under 75 words
there is no verdict. [extension/README.md](../extension/README.md) ("The real model") describes how the server and
the extension read them.

## 4. Evaluate

Build the test sets and score them:

```bash
uv run python -m authentic.eval.sources       # RAID, WildAI-monthly, AITDNA into data/raw/
uv run python -m authentic.eval.testsets      # the test sets, into data/eval/
uv run python -m authentic.eval.run --detectors authentic-v1-j authentic-v1-j-win
uv run python -m authentic.eval.newsets --run v1-j     # false positives, rewriting, editing
```

`authentic.eval.spans` gives the span metrics. The same harness scores the open baselines (Binoculars and
Fast-DetectGPT on Qwen3.5, desklib, EditLens, Greyscope and others; `authentic.detectors.registry`) and writes a
comparison with `uv run python -m authentic.eval.report`. The results are in the
[model card](model-card.md#results).

### Test sets

| Name | What it is |
|---|---|
| `work_docs` | 420 pre-ChatGPT work documents (announcements, "About us" pages, blog posts, explainers, documentation, Rust RFCs, Python PEPs, Kubernetes KEPs, Enron emails), each with versions by Claude Opus 5.5 and Sonnet 5.5 written from a brief, from notes, or by polishing the human text |
| `linkedin` | 300 LinkedIn posts (2016 to early 2021) by 25 authors held out of training, with AI versions written the same ways |
| `raid` | a stratified sample of RAID (ACL 2024): 8 domains, 11 generators, adversarial attacks |
| `wild_pre2023` | random English web pages from 2021–2022, all human: false positives on messy real-world text |
| `wild_2026` | web pages from 2026 labeled by Pangram (agreement with Pangram, not ground truth) |
| `aitdna` | real human–AI co-writing sessions, with recorded authorship |
| `multisocial_en` | short social posts and LLM rewrites (MultiSocial, ACL 2025; access on request) |
| `social_mirrors` | 600 pre-ChatGPT comments, reviews and bios, each with an AI "mirror" on the same topic and length |

Every document also gets copies cut to its first 50 and 100 words. `authentic.eval.newsets` adds learner-English
essays (ICNALE, ELLIPSE, PELIC, TOEFL), FineWeb, GEDE, OpAI-Bench and humanized rewrites.

To look through any set's texts with each run's verdicts and spans beside the ground truth, use the
[example viewer](viewer.md).

## 5. Put it in the browser

Compile the run with MLC-LLM for WebGPU ([tools/mlc/README.md](../tools/mlc/README.md)), then build and package the
extension with it ([extension/README.md](../extension/README.md)). The published 4-bit build is on Hugging Face as
[mattneligeorge/authentic-v1-webgpu](https://huggingface.co/mattneligeorge/authentic-v1-webgpu).
