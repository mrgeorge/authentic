# Edge add-on listing (Microsoft Edge Add-ons)

> Written with Claude Code.

**On hold (14 December 2026).** The extension isn't listed on Edge Add-ons for now. Enrolling an Individual account
in Partner Center asks for a contact street address, and Microsoft's Edge team has said it knows no way for an
Individual account to hide the contact information on its developer profile
([MicrosoftEdge-Extensions#910](https://github.com/microsoft/MicrosoftEdge-Extensions/issues/910),
[#980](https://github.com/microsoft/MicrosoftEdge-Extensions/issues/980)). The maintainer won't publish a home address,
so Edge users install the Chrome Web Store version (Edge's "Allow extensions from other stores"). The privacy
policy's Edge paragraph below was taken back out of the site for the same reason. A listing could go ahead with a
non-residential address, if Microsoft accepts one
([#719](https://github.com/microsoft/MicrosoftEdge-Extensions/issues/719)), or a company account.

The text for the extension's page on Microsoft Edge Add-ons, field by field, entered in Microsoft Partner Center.
The name and the summary are the store builds' (`build.mjs`); the rest follows the Firefox listing
(`store/firefox/listing.md`), which in turn follows the repository's README and `store/NOTICE.md`. Publishing on Edge
Add-ons is free; Partner Center needs a Microsoft account.

## Package

- **File:** `release/authentic-edge-<version>.zip` (`npm run package:edge`, README, "Microsoft Edge"), about
  1.2 MB. It carries no weights: the first run downloads them from Hugging Face.
- **Visibility:** public. **Markets:** all.

## Properties

- **Category:** Productivity.
- **Privacy policy required:** yes. **Privacy policy URL:** https://authentic.mattneligeorge.com/privacy/ (with the
  Edge paragraph below added first).
- **Website:** https://authentic.mattneligeorge.com
- **Support contact:** https://github.com/mrgeorge/authentic/issues (or authentic@mattneligeorge.com)
- **Mature content:** no.

## Name

Authentic: Detect AI Text

## Short description

Labels posts and docs that read as AI-written. The model runs on your GPU, in your browser; text never leaves it.

## Description

Microsoft asks for 250 to 10,000 characters.

Authentic labels posts, comments and documents that read as AI-written as you scroll, and highlights the passages
that read that way. It is a free research preview.

**How it works**
- A detector model (fine-tuned from Qwen3.5-2B-Base, 4-bit) runs on your computer's GPU with WebGPU. The text you
  read is scored inside Microsoft Edge and is never sent anywhere.
- The first time it runs, it downloads the model once (about 1.1 GB) from Hugging Face and keeps it in the
  browser's cache. After that it loads from the cache, with no download.
- It runs on LinkedIn, X, Threads, Facebook, Reddit, Medium, Substack, GitHub and Notion. You can switch it on for
  other sites, one at a time, from the toolbar button; Edge asks you for access to each.

**What you see**
- A label in each post's header: "Reads as AI", "Reads as part AI", "Unclear", "Reads as human" or "Too short to
  tell" (under 75 words there is no verdict).
- Click it for the details: how strong the signal is, the share of the text that reads as AI-written or AI-edited,
  and the passages that read that way.

**Limits**
- A label is a signal to read more closely, not proof of how a text was written. Don't use it to judge people's
  writing.
- The bands are set so that at most about 1 in 100 human-written validation texts reads as AI. It misses some AI
  text, more often from tools it wasn't trained on: about 1 in 10 in one test. Text that AI lightly polished often
  reads as human.
- It is tuned for English work writing: posts, announcements, proposals, docs and emails.

**What it needs**
- Microsoft Edge 120 or later on a desktop with WebGPU: on by default on Windows, macOS and ChromeOS. On Linux, Edge
  is still turning WebGPU on GPU by GPU (edge://gpu shows whether yours has it).
- A GPU that supports 16-bit floats in WebGPU, about 1 GB of GPU memory, and about 1.1 GB of disk for the model.

The model is offered free of charge for non-commercial use (CC BY-NC-SA 4.0 for our changes; Apache 2.0 for the
parts from Qwen3.5-2B-Base). The extension's code is Apache 2.0 and open source:
https://github.com/mrgeorge/authentic

## Search terms

ai detection, ai text, chatgpt, linkedin, writing

## Images

- **Extension logo:** `icons/icon-128.png` (Microsoft's minimum is 128 × 128; it recommends 300 × 300).
- **Small promotional tile (440 × 280):** `store/promo/small-440x280.png`.
- **Large promotional tile (1400 × 560):** `store/promo/marquee-1400x560.png`.
- **Screenshots (1280 × 800, at most 6):** `store/screenshots/`, the same slides and captions as the Firefox
  listing, in its order. They name no browser.
- **YouTube video:** the store video (`store/video/authentic-demo.mp4`) if it is on YouTube.

## Notes for certification

> Authentic runs a 2B-parameter text classifier on the user's GPU with WebGPU, in an offscreen document. The
> package carries the compiled model library (engine/model.wasm, built with MLC-LLM and Apache TVM) but not the
> weights, which are too large for the package: on first use the extension downloads them (about 1.1 GB) from a
> pinned commit of https://huggingface.co/mattneligeorge/authentic-v1-webgpu, checks every file's SHA-256 against
> the list built into the extension (src/engine/webgpu-weights.json), and keeps them in the Cache API
> (unlimitedStorage). The weights are data, not code. No text the user reads leaves the browser, and the extension
> makes no other network requests. Source and build instructions: https://github.com/mrgeorge/authentic
> (extension/README.md, "Microsoft Edge").
>
> To test: open a LinkedIn, Reddit or X feed (or any page, after switching the site on from the toolbar button). The
> first load downloads the model, then posts get a label in their header. It needs a GPU with WebGPU and 16-bit
> float support; without one, the toolbar popup says what is missing.

## Privacy policy

For https://authentic.mattneligeorge.com/privacy/, add this paragraph beside the Firefox one, which it matches:

> **Microsoft Edge: the first run.** To keep the Edge version small enough for Edge's add-on store, it doesn't carry
> the model. The first time it runs, it downloads the model (about 1.1 GB) from huggingface.co, a
> fixed version of https://huggingface.co/mattneligeorge/authentic-v1-webgpu, and keeps it in Edge's cache. Like any
> download, this shows Hugging Face your IP address; its own privacy policy covers what it logs. The request carries
> no cookies, no text and nothing else about you. Later runs load the model from the cache and download nothing.
