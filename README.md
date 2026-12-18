# Authentic

[![CI](https://github.com/mrgeorge/authentic/actions/workflows/ci.yml/badge.svg)](https://github.com/mrgeorge/authentic/actions/workflows/ci.yml)
[![Chrome Web Store](https://img.shields.io/badge/Chrome_Web_Store-install-4285F4?logo=googlechrome&logoColor=white)](https://chromewebstore.google.com/detail/cpgmmackaikogdhgkmangkfmlnepbcpg)
[![Firefox Add-ons](https://img.shields.io/badge/Firefox_Add--ons-install-FF7139?logo=firefoxbrowser&logoColor=white)](https://addons.mozilla.org/firefox/addon/authentic-detect-ai-text/)
[![Hugging Face model](https://img.shields.io/badge/%F0%9F%A4%97_model-authentic--v1-FFD21E)](https://huggingface.co/mattneligeorge/authentic-v1)
[![Code: Apache 2.0](https://img.shields.io/badge/code-Apache_2.0-blue)](LICENSE)
[![Weights: CC BY-NC-SA 4.0](https://img.shields.io/badge/weights-CC_BY--NC--SA_4.0-lightgrey)](https://creativecommons.org/licenses/by-nc-sa/4.0/)

> **Written with Claude Code.** Most of the code and documentation in this repository were written with Claude Code.

Authentic is an open model that spots AI-written text, and a browser extension that runs it while you scroll.
It labels posts, comments and documents that read as AI-written and highlights the relevant passages. The model runs on your own GPU, so nothing leaves your computer.

- **Browser extension:** [Chrome Web Store](https://chromewebstore.google.com/detail/cpgmmackaikogdhgkmangkfmlnepbcpg)
  · [Firefox Add-ons](https://addons.mozilla.org/firefox/addon/authentic-detect-ai-text/)
- **Model:** [mattneligeorge/authentic-v1](https://huggingface.co/mattneligeorge/authentic-v1), and its 4-bit
  browser build, [authentic-v1-webgpu](https://huggingface.co/mattneligeorge/authentic-v1-webgpu)
- **Project site:** [authentic.mattneligeorge.com](https://authentic.mattneligeorge.com)

![Click a label to see which passages read as AI, the strength of the signal, and how much of the text reads as AI](extension/store/screenshots/2-details.png)

| | | |
|---|---|---|
| ![Labels sit in the post header as you scroll](extension/store/screenshots/1-feed.png) | ![Docs and articles are labeled section by section](extension/store/screenshots/6-doc.png) | ![The model runs on your GPU, inside your browser](extension/store/screenshots/4-private.png) |

## Quickstart

1. **Install the extension** from the [Chrome Web Store](https://chromewebstore.google.com/detail/cpgmmackaikogdhgkmangkfmlnepbcpg) or [Firefox Add-ons](https://addons.mozilla.org/firefox/addon/authentic-detect-ai-text/) on a computer with a GPU (see
   [extension/README.md](extension/README.md)). It's a ~1 GB download, with the model included.
   The browser's install dialog lists the sites where it is initially enabled (you can add or remove from this set): Facebook, GitHub, LinkedIn, Medium, Notion,
   Reddit, Substack, Threads, and X.
3. **Open a page with posts or articles** on one of those sites. While the model loads onto your GPU, labels say
   "Loading model" (a few seconds, once per browser session). Then each post or section of 75 words or more gets a
   label as it scrolls into view: **Reads as AI**, **Reads as part AI**, **Reads as human**, or **Unclear**. Shorter
   text gets no verdict
   ("Too short to tell").
4. **Click on a label** for the detail on the score and to see the passages highlighted that the model identified as appearing like AI.
5. **Optional:** pin Authentic from the puzzle-piece menu and click its icon to:
   - enable it for all sites (toggle Other Sites -> All others) or enable/disable for individual site.
   - see cumulative statistics about your feed under "Activity and settings."

## Why

- **An early signal while you read.** The frustrating moment is realizing, a few paragraphs in, that a post or a
  doc wasn't written by the person you thought. Authentic labels it as it scrolls into view, so you know before
  you start.
- **Local, so it can run on everything.** Scoring every post and page you read through a cloud API poses
  privacy concerns and requires extra resources. Here the model runs in the browser on your GPU (WebGPU): no server, no
  account, no telemetry, and no cost per page.
- **A fine-tuned LLM, for the best accuracy a laptop can run.** Heuristics such as em dashes or "it's not X, it's Y"
  are easy to fool and flag plenty of humans. Authentic fine-tunes a 2-billion-parameter language model
  (Qwen3.5-2B-Base, with LoRA and three small heads) that reads a typical post in about half a second on an M4
  Pro. It gives a calibrated verdict, an estimate of how much of the text AI wrote, and the passages that read as
  AI.

## Benchmarking

Share of AI texts caught when 1% of human texts are flagged (True Positive Rate at 1% False Positive Rate), full-precision model:

| Test set | Full text | First 100 words |
|---|---|---|
| Work documents by Claude Opus and Sonnet 5.5 (based on 420 human documents) | 95.2% | 85.9% |
| LinkedIn posts by 25 held-out authors (based on 300 human posts) | 87.0% | 85.9% |
| Of which: human drafts that AI polished | | 42.5–53.8% |

It flags 0.70% of 50,000 human web documents written before ChatGPT (false positives). Its weak spots are missing lightly polished human
drafts, text that AI edited many times over, and short text (there is no verdict under 75 words). The
[model card](docs/model-card.md) has the full results, the limitations and the intended use.

**The model's output is a signal to help with allocating your attention, not proof of how a text was written.**

## Where to look

| To… | See |
|---|---|
| Install the browser extension, or build and run it yourself (Chrome, Firefox and Edge) | [extension/README.md](extension/README.md) |
| Read about the model, its results and its limits | [docs/model-card.md](docs/model-card.md) |
| Run the model as a local server (Apple silicon) | [docs/model-card.md](docs/model-card.md#how-to-use-it) |
| Rebuild the training data | [docs/data.md](docs/data.md) |
| Train, calibrate and evaluate the model | [docs/reproducing.md](docs/reproducing.md) |
| Flip through examples with each run's labels against the ground truth | [docs/viewer.md](docs/viewer.md) |
| Compile the model for WebGPU | [tools/mlc/README.md](tools/mlc/README.md) |
| Contribute | [CONTRIBUTING.md](CONTRIBUTING.md) |

The modeling code is in `src/authentic/` (data, model, eval, detectors, server, viewer), and the browser extension is in
`extension/`.

## License

- **Code**, including the extension: [Apache License 2.0](LICENSE).
- **Model weights:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), for non-commercial use,
  because some of the training text is non-commercial or for research use only. See the
  [model card](docs/model-card.md#license).
- **Data** is not in this repository; each source keeps its own license ([docs/data.md](docs/data.md#licenses)).
