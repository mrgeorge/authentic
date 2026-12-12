# Firefox add-on listing (addons.mozilla.org)

> Written with Claude Code.

The text for the add-on's page on addons.mozilla.org (AMO), field by field. The name and the summary are the Chrome
store build's (`build.mjs`); the rest follows the repository's README and `store/NOTICE.md`.

## Upload

- **Distribution:** listed (a public page on AMO, after review).
- **File:** `release/authentic-firefox-<version>.zip` (`npm run package:firefox`, README, "Firefox").
- **Source code:** yes, `release/authentic-firefox-<version>-source.zip` (`npm run source`), with
  `REVIEWER-NOTES.md` pasted into "Notes to reviewer".
- **Compatible with:** Firefox only. Leave **Firefox for Android** unchecked: it has no WebGPU, so the model can't
  run there.
- **Experimental:** leave unchecked. **Requires payment:** no.

## Name

Authentic: Detect AI Text

## URL

`authentic` (https://addons.mozilla.org/firefox/addon/authentic/); if it is taken, `authentic-detect-ai-text`.

## Summary

Labels posts and docs that read as AI-written. The model runs on your GPU in Firefox; text never leaves your browser.

## Description

Authentic labels posts, comments and documents that read as AI-written as you scroll, and highlights the passages
that read that way. It is a free research preview.

**How it works**
- A detector model (fine-tuned from Qwen3.5-2B-Base, 4-bit) runs on your computer's GPU with WebGPU. The text you
  read is scored inside Firefox and is never sent anywhere.
- The first time it runs, Firefox downloads the model once (about 1.1 GB) from Hugging Face and keeps it in its
  cache. After that it loads from the cache, with no download.
- It runs on LinkedIn, X, Threads, Facebook, Reddit, Medium, Substack, GitHub and Notion. You can switch it on for
  other sites, one at a time, from the toolbar button; Firefox asks you for access to each.

**What you see**
- A label in each post's header: "Reads as AI", "Unclear", "Reads as human" or "Too short to tell" (under 75
  words there is no verdict).
- Click it for the details: how strong the signal is, the share of the text that reads as AI-written or AI-edited,
  and the passages that read that way.

**Limits**
- A label is a signal to read more closely, not proof of how a text was written. Don't use it to judge people's
  writing.
- The bands are set so that at most about 1 in 100 human-written validation texts reads as AI. It misses some AI text, more
  often from tools it wasn't trained on: about 1 in 10 in one test. Text that AI lightly polished often reads as
  human.
- It is tuned for English work writing: posts, announcements, proposals, docs and emails.

**What it needs**
- Firefox 142 or later on a desktop with WebGPU: on by default on Windows, and on Macs with Apple silicon from
  Firefox 145 (147 on every Mac). On Linux, Firefox doesn't turn WebGPU on yet.
- A GPU that supports 16-bit floats in WebGPU, about 1 GB of GPU memory, and about 1.1 GB of disk for the model.

The model is offered free of charge for non-commercial use (CC BY-NC-SA 4.0 for our changes; Apache 2.0 for the
parts from Qwen3.5-2B-Base). The extension's code is Apache 2.0 and open source:
https://github.com/mrgeorge/authentic

## Categories

Social & Communication; Feeds, News & Blogging.

## Tags

ai detection, ai text, chatgpt, linkedin, writing

## Screenshots

`store/firefox/screenshots/` (1280 × 800), made by `AUTHENTIC_BROWSER=firefox node e2e/store-slides.mjs`. They are
the Chrome store's slides (`store/screenshots/`), except that `4-private.png` says the model runs inside Firefox.
Upload these six, in this order, with these captions:
1. `1-feed.png`: Labels on each post as you scroll.
2. `2-details.png`: Click a label to see which passages read as AI and how strong the signal is.
3. `6-doc.png`: Docs and articles get a label for each section.
4. `3-activity.png`: How much of your feed reads as AI, site by site (example data). Only counts are kept, on your
   computer.
5. `4-private.png`: The model runs on your GPU, inside Firefox. Text never leaves your browser.
6. `5-careful.png`: Calibrated to give at most 1 in 100 human texts an AI label.

## Support

- **Homepage:** https://authentic.mattneligeorge.com
- **Support email:** authentic@mattneligeorge.com
- **Support site:** https://github.com/mrgeorge/authentic/issues

## License

Apache License 2.0 (the add-on's code). The description gives the model's licence.

## Privacy policy

Paste this into AMO's privacy policy field. It describes the Firefox add-on only. The Chrome extension carries the
model in its package and downloads nothing, so its policy doesn't change.

For https://authentic.mattneligeorge.com/privacy/, add this paragraph, which names Firefox so it doesn't read as
applying to Chrome:

> **Firefox: the first run.** Firefox's add-on store doesn't take an add-on this size, so the Firefox version
> doesn't carry the model. The first time it runs, it downloads the model (about 1.1 GB) from huggingface.co, a
> fixed version of https://huggingface.co/mattneligeorge/authentic-v1-webgpu, and keeps it in Firefox's cache. Like
> any download, this shows Hugging Face your IP address; its own privacy policy covers what it logs. The request
> carries no cookies, no text and nothing else about you. Later runs load the model from the cache and download
> nothing. The Chrome extension carries the model inside it and downloads nothing.

The AMO policy:

> Authentic runs its model on your computer. The text it labels is scored inside your browser and is never sent
> anywhere: not to us, not to anyone else. There is no account, no analytics and no telemetry.
>
> **First run.** Firefox's add-on store doesn't take an add-on this size, so the first time Authentic runs it downloads
> the model (about 1.1 GB) from huggingface.co, a fixed version of
> https://huggingface.co/mattneligeorge/authentic-v1-webgpu, and keeps it in Firefox's cache. Like any download,
> this shows Hugging Face your IP address; its own privacy policy covers what it logs. The request carries no cookies,
> no text and nothing else about you. Later runs load the model from the cache and download nothing.
>
> **On your computer.** Your settings (which sites it runs on, highlight options) and, if you leave it on, counts of
> how many texts were labelled each way are kept in the add-on's storage in Firefox. They never leave your computer,
> and removing the add-on deletes them, along with the cached model.
