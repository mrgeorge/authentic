# The Authentic extension

> Written with Claude Code.

Install it from the [Chrome Web Store](https://chromewebstore.google.com/detail/cpgmmackaikogdhgkmangkfmlnepbcpg)
or [Firefox Add-ons](https://addons.mozilla.org/firefox/addon/authentic-detect-ai-text/).
Microsoft Edge has its own build for Edge Add-ons, not listed for now (`store/edge/listing.md` says why); Edge
installs the Chrome Web Store one. It is one extension with a download for each browser; this page is about building and running it
yourself. What changed in each version is in [CHANGELOG.md](CHANGELOG.md), and how a version is built, tested and
sent to the stores is in [RELEASING.md](RELEASING.md). Candidates for testing are on the repository's
[releases page](https://github.com/mrgeorge/authentic/releases).

It needs WebGPU and a GPU that supports 16-bit floats in WebGPU (Macs with Apple silicon, most recent Windows and
ChromeOS machines), with about 1 GB of GPU memory. In Chrome and Edge that means version 120 or later. Firefox turns
WebGPU on by default from version 141 on Windows and 145 on Apple silicon Macs ("Firefox", below). The Chrome
package is about 1 GB with the model inside; the Firefox and Edge ones download the model (about 1.1 GB) on first
use.

As you scroll, each post, article or doc section on screen gets a small badge ("Reads as AI-generated",
"Reads as part AI, part human", "Reads as human-written") with a signal-strength cue. Click a badge to see
span highlights and a card with the color key. The published build runs the model inside the extension on your
GPU (WebGPU). For development, the extension can also score through the `/score` server on your own machine. Either
way, text goes nowhere else.

## Run it

You need Node 22+ (`brew install node`) and the repo's Python env (`uv`).

1. **Start the scorer.** From the repo root (or this worktree), in its own terminal:

   ```bash
   uv run python -m authentic.server
   ```

   This is the **stub** backend on `http://127.0.0.1:8787`: fake but stable scores (the same text always gets the
   same verdict), made-up bands so every verdict turns up ("unclear" included), spans on sentence boundaries,
   and about 150 ms of latency per batch. It never touches the GPU.
   Options: `--port`, `--latency-ms`, `--mixed-involvement`, and `--extension-id` (see step 3).

2. **Build the extension.**

   ```bash
   cd extension && npm install && npm run build
   ```

3. **Load it in Chrome.**
   1. Open `chrome://extensions` and turn on **Developer mode** (top right).
   2. Click **Load unpacked** and choose the `extension/dist` folder.
   3. Optional: copy the extension's ID from its card and restart the server with
      `--extension-id <that id>`, so only this extension can call it. Without the flag, the server accepts any
      `chrome-extension://` origin and refuses web pages.
   4. Pin the extension from the puzzle-piece menu so its popup is one click away.

   After a rebuild (`npm run build`, or `npm run watch` while editing), click the reload icon on the
   extension's card, then reload the page.

4. **Try it on the fixture pages** (synthetic text, no real sites):

   ```bash
   cd extension && npm run fixtures
   ```

   Open <http://127.0.0.1:8790/>. Labeling is **off by default** on sites without an adapter, so open the
   extension's popup and switch it on for `127.0.0.1`. Then open the two feeds, the Notion-like doc and the article.

5. **Try it on real sites.** These are on by default (`src/shared/sites.json`), and each can be switched off in
   the options page or the popup's site list (one switch per site, each with the site's logo, covering its other domains: twitter.com with X, threads.net
   with Threads, notion.site with Notion):
   - LinkedIn: posts in the feed, on people's activity pages and on a post's own page, their comments and
     replies (each on its own; short ones show no chip), and articles (`/pulse/`, newsletters too).
   - X and Threads: every post, replies and quoted posts included. Most are under 75 words, so few get a verdict.
   - Facebook: post messages, but not comments.
   - Reddit: posts and comments.
   - GitHub: every Markdown body, including issue and pull request descriptions, comments, review comments,
     discussions and READMEs.
   - Substack and Medium: read by the generic article reader.
   - Notion.

   Any other site is off until you switch it on: from the popup while you're on it, by adding it under "Other
   sites" in the options page (a domain covers its subdomains), or for every site at once ("All others", in the options page or the popup, which
   greys out the list it covers). There, a page with an `<article>` is read as that article. Any other
   page (a forum, a Q&A page, docs, Wikipedia) is read as **passages**: runs of nearby text of about 180 words,
   each scored as it scrolls near and rescanned when scrolling stops. Teaser cards, link lists and the text of
   clickable controls (buttons, links, menu items and tabs, such as Google Calendar's event chips) are left out.

   Hacker News (news.ycombinator.com) is off until you switch it on too, but it has an adapter of its own: a
   submission's text (Ask HN, Show HN) gets its chip after the title, and each comment its chip at the end of
   its header line (short ones show no chip). arXiv (arxiv.org) is the same: on a listing of new papers each
   paper's abstract is read, with its chip at the end of the title, and on an abstract page the chip follows the
   title. The title, authors and subject lines are not read.

   An article over 500 words, anywhere, is scored in **sections** of about 350 words (about one model window),
   broken at paragraphs and headings, so the part on screen is labeled in seconds rather than after the whole
   text. A live blog (nytimes.com/live) is read post by post, reporter updates included, each post in sections
   when long; a post under 75 words gets a muted "Too short to tell" badge, so it reads as skipped on purpose.

   With the stub, every verdict is made up. If a site changes its markup, badges silently stop appearing there. Google Docs and Bluesky are left out. Docs draws its text on a canvas, so the text isn't in
   the page. Bluesky caps posts at 300 characters, under the 75-word minimum.

### The real model

Stop the stub server first (it uses the same port), then:

```bash
uv run python -m authentic.server --backend v1
```

This loads **v1-j** (`--run` picks another run under `runs/models/`), the model the in-browser build and the
store package also run, with its calibrated bands. P(AI) comes from 512-token
windows (stride 384, the highest window wins), and the token head gives the spans. Without a local training run,
download the published weights first: `uv run hf download mattneligeorge/authentic-v1 --local-dir runs/models/v1-j`.

The verdict comes from the run's **calibrated bands**, fitted by `authentic.model.fit_calibration`, stored with the
run in `runs/models/<run>/calibration.json` and read by `src/authentic/server/calibration.py`:

- **Length buckets** of 75–99, 100–149, 150–249 and 250+ words. Each has its own temperature, so the P(AI) the
  server reports, sigmoid(logit(p) / T), reads as a probability for texts of that length.
- **Three bands** on that scaled P(AI): "likely AI" above a threshold that at most 1% of validation humans
  exceed, "likely human" below one that at most 5% of validation AI texts fall under, and **unclear** (`unsure`)
  between. "Likely AI" splits into `ai` and `mixed` by involvement, as before.
- **The promises are averages** over validation's mix of text. On the test sets, clean human text lands at
  0–1.7% in "likely AI", and LinkedIn humans at 0 of 178 at 100 words. AI from other pipelines (RAID) is called
  "likely human" 10–12% of the time, so the card says so under every "Reads as human".
- **Short texts are unclear more often:** about 13% at 75 words, against 2–3% at 250+.
- The server refuses bands fitted on a different aggregation, window or stride. Runs without a
  `calibration.json` (v1-c) fall back to their one stored 1%-FPR threshold
  (`src/authentic/server/thresholds.py`), with no "unclear" band. So do `--no-calibration` and
  `--threshold T --threshold-aggregation max`.
- From a worktree without `runs/` and `data/`, add `--root /path/to/the/main/checkout`.
- The server **refuses to start** while any `authentic.model.train`, `authentic.eval` or `post_scores` process is
  running, because the GPU runs one model at a time. Once started, it doesn't check again, so stop it before
  starting a training or scoring job.
- On an M4 Pro, a batch of three 100-word posts takes about 0.5 s, spans included. Loading takes about 10 s.

### In the browser (no server)

The extension can run the model itself, on the GPU through WebGPU, so text never leaves the browser. Its main
build is **v1-j**, the surprisal-channel run, compiled with MLC as in `tools/mlc/README.md` (section 5; 4-bit
weights, 1.0 GB). Build it once and point the build at its outputs. None of them are committed; on the machine
that made them they are under `runs/mlc/`.

```bash
cd extension && AUTHENTIC_TVMJS=<tvm>/web/dist/tvmjs.bundle.js AUTHENTIC_MLC_WASM=<v1j-webgpu.wasm> AUTHENTIC_MLC_WEIGHTS=<v1-j q4 dir> npm run build
```

Built with v1-f's library and weights instead, it runs v1-f: the build takes whichever run it is given.

`AUTHENTIC_MLC_WEIGHTS` puts the weights inside `dist/engine/weights/`, hard-linked, so rebuilding stays quick.
Leave it out to load the weights from an http(s) folder instead: set that folder in the popup's "Weights" box. It
is fetched once into the browser's cache.

In the popup, choose **In this browser**. The first page then loads the model into an offscreen document of
the extension. While it loads, the toolbar button shows the percentage, waiting chips on the page read "Loading
model" with a bar that fills, and the popup has a bar too (`watchLoad` in `src/background/main.ts`). Loading takes about
3 s for v1-j (2 s for v1-f) from the built-in copy on an M4 Pro, and longer the first time from a URL.

- **How it scores.** `src/engine/` is the scorer the server runs, ported to TypeScript: canon-3 (canon-2
  after folding Greek and Cyrillic look-alikes back to Latin, against the homoglyph attack), the Qwen3.5
  tokenizer, 512-token windows every 384, the highest window's P(AI), the mean involvement, and token-head spans
  mapped back to the page's text. `test/engine.test.ts` checks it against the Python code
  (`scripts/make_parity.py`).
- **Fixed window lengths.** A build whose `authentic-model.json` sets `pool_mask` runs every window padded to 128,
  256, 384 or 512 tokens, with the padding masked out of the pooling, so tvmjs reuses its GPU buffers instead of
  allocating new ones for each window length (`src/engine/pad.ts`, `tools/mlc/README.md` section 5). Older
  builds run each window at its own length. Padding costs speed (about 20% in Chrome), so it is meant for Safari,
  where memory runs out without it ("Safari", below): the Safari build always pads, and the published Chrome, Firefox
  and Edge builds leave it off.
- **Which run, and its bands.** The weights folder's `authentic-model.json` (`tools/mlc/README.md`, section 5)
  names the run and its text form, and holds its verdict rules:
  - **Calibrated bands (v1-j).** These are the server's rules, fitted on this build's own 4-bit scores by
    `authentic.model.fit_calibration`. `tools/mlc/add_calibration.py`
    copies them in from `runs/models/v1-j/calibration-browser.json`.
    - Length buckets start at 75, 100, 150 and 250 words. Each has a temperature, and P(AI) is shown as
      sigmoid(logit(p) / T).
    - "Likely AI" is above a threshold at most 1% of validation humans exceed. "Likely human" is below one at
      most 5% of validation AI texts fall under. **Unclear** is in between.
    - The bands apply only to the v1-j q4 weights. `src/engine/score.ts` refuses bands fitted on a different
      aggregation, as the server does.
  - **One threshold (fallback).** A build without bands uses one threshold, with no "unclear" verdict. v1-j's
    threshold is 0.9076 at 1% FPR, from `tools/mlc/check_v1j.sh`. A folder with no `authentic-model.json` is v1-f,
    with its own refit threshold of 0.67118 (`V1F_WEBGPU`). Until a build has bands or a threshold, it gives no
    verdicts.
  - **Why the browser has its own bands.** 4-bit scores sit lower than MLX's, so the server's bands would not fit
    the browser build.
- **v1-j against v1-f, both in the browser:** it
  matches its MLX run within noise, and beats v1-f on AI text (TPR at 1% FPR 87.98 against 86.39), on polished
  drafts (80.3 against 76.5) and on spans (within-document AUROC 0.825 against 0.781). It is about 2.1× slower,
  506 ms a post against 236 on an M4 Pro: each window takes two passes, the frozen base model's and the
  detector's (`src/engine/surprisal.ts` makes the features in between).
- `AUTHENTIC_DIST=<dir>` builds into another folder than `dist/`, so two builds can sit side by side.
- **Agreement with the native build** (v1-f). On 60 validation texts it matches the same model run natively on Metal
  (`tools/mlc/score_texts.py`): identical verdicts, mean |ΔP(AI)| 0.001 (max 0.034), and 99.9% of span
  characters agreeing.
- **Freeing the GPU.** Switching back to **Local server** closes the offscreen document, which frees the GPU
  memory. While the browser backend is selected, the model stays loaded.

## Sharing it

The build to give other people runs only the in-browser engine, with the weights inside the package:

```bash
cd extension && AUTHENTIC_TVMJS=<tvmjs.bundle.js> AUTHENTIC_MLC_WASM=<model .wasm> AUTHENTIC_MLC_WEIGHTS=<weights dir> npm run package
```

That builds `dist-share/` and packs it as `release/authentic-<version>.zip`: about 1.1 GB with v1-j, under the
Chrome Web Store's 2 GB limit. It differs from the dev build in these ways (`build.mjs`, and `__SHARE__` in the code):

- **One scorer.** No local-server code, no `127.0.0.1` permission, no backend choice or weights URL in the popup.
- **Fewer sites.** The content script runs only on the default sites (`src/shared/sites.json`).
  - Switching another site on in the popup, or adding it in the options page, asks Chrome for that domain and its
    subdomains. The content script is then registered for it (`src/background/sites.ts`), and switching it off or
    removing it gives the access back. A listed site Chrome no longer allows gets an "Allow access" button.
  - "All others" in the options page asks for all sites at once.
- **Listing.** The store name, icons (`icons/`, from `scripts/make-icons.mjs`), and `NOTICE.md` with the Apache 2.0
  text for Qwen3.5 and TVM.

To try it, load `dist-share/` unpacked, or send the zip: testers unzip it, turn on Developer mode at
`chrome://extensions`, and choose **Load unpacked**. The privacy policy is at
https://authentic.mattneligeorge.com/privacy/.

`node e2e/share-smoke.mjs` checks the build without a GPU (permissions, popup, the message when WebGPU is missing);
`--gpu` also loads the model and scores two synthetic posts. `node e2e/store-screenshots.mjs` remakes the captures
in `store/captures/` with the real model on the GPU, and `node e2e/store-slides.mjs` (no GPU) frames them with
headlines into the store's screenshots in `store/screenshots/` (the Chrome Web Store takes five; `6-doc.png` is a
spare). Mozilla's store gets the same slides, so none of them names a browser.
`node e2e/store-activity.mjs` (any build, no GPU) captures the activity view over a made-up week, which the slide
and the video mark as example data. `node e2e/store-video.mjs` (GPU and ffmpeg) records the extension labeling
`fixtures/store-video-feed.html` (parody posts full of AI tells) and the doc page live, and makes the store's promo
video, `store/video/authentic-demo.mp4`, for YouTube.

## Firefox

The Firefox build is the same as the Chrome store build ("Sharing it"): the in-browser engine only, no **Local
server** option, and the store name and notices. One difference: it carries no weights. Mozilla's add-on store
(AMO) takes packages of at most 200 MB, so the first load downloads the weights from Hugging Face instead (below).

```bash
cd extension && AUTHENTIC_BROWSER=firefox AUTHENTIC_TVMJS=<tvmjs.bundle.js> AUTHENTIC_MLC_WASM=<model .wasm> npm run build
```

That builds `dist-firefox/` (`AUTHENTIC_MLC_WEIGHTS` is ignored). Load it in Firefox at
`about:debugging#/runtime/this-firefox` with **Load Temporary Add-on…**, choosing `dist-firefox/manifest.json` (it
stays until Firefox quits), or run `npx web-ext run -s dist-firefox`. It runs on the adapted sites; others are
switched on from the popup, which asks Firefox for access to each.

- **Weights from Hugging Face.** The weights are `mattneligeorge/authentic-v1-webgpu` on Hugging Face, pinned to one
  commit. `src/engine/webgpu-weights.json` names the repository and commit, and lists each file's SHA-256 and size.
  - The first load downloads them (1.1 GB) into the Cache API, 4 files at a time, from
    `https://huggingface.co/<repo>/resolve/<commit>/`. That happens only after the GPU checks pass, so a computer
    that can't run the model downloads nothing. Later loads read the cache.
  - A file is kept only once its size and SHA-256 match, and its cache entry is marked with the SHA-256
    (`VerifiedCache` in `src/engine/weights.ts`, which is also tvmjs's artifact cache for the load). An entry
    without the mark, or of the wrong size, is dropped. A file that doesn't match fails the load with an error that
    names it (both hashes in full). The next text to score loads again, keeping the files that matched and
    downloading the rest. A file only partly downloaded is never put in the cache.
  - A bad connection doesn't fail the load at once (`DOWNLOAD_POLICY`). When a file's download drops, or brings no
    bytes for 60 s, it tries again after a wait (1, 2, 4, 8 s), asking with a Range request for only the bytes still
    missing; Hugging Face answers those with 206. Only tries that bring nothing count: after 5 in a row the load
    fails. A server that ignores the range sends the whole file, which starts it over. A file pieced together from
    several tries is still hashed whole, and if it doesn't match it is downloaded once more in one go before the load
    fails.
  - Up to 4 files download at once, largest first, each held in memory until it is checked and stored. Only the
    first, `params_shard_0.bin` (254 MB), is large; the rest are at most 33 MB, so the downloads hold about 350 MB at
    the peak.
  - The requests send no cookies and no referrer, and skip the HTTP cache, so there is one copy on disk.
  - The manifest asks for `unlimitedStorage`, so Firefox doesn't evict the 1.1 GB.
  - While it downloads, the page's waiting chips read "Downloading model". Their tooltip and the toolbar button's
    say that only the first load downloads the model (about 1.1 GB) and later loads read Firefox's cache, and the
    popup counts the megabytes. The download is the first 90% of the progress bar; loading onto the GPU is the
    rest. A load from the cache reads as in Chrome.
  - To use new weights, upload them to the Hugging Face repository and put the new commit and checksums in
    `webgpu-weights.json`. Old cache entries are then dropped, since their marks no longer match.
- **WebGPU.** Firefox turns it on by default from version 141 on Windows and 145 on Apple Silicon Macs (147 on
  every Mac). On Linux and Android it is still off unless you turn it on, so there the in-browser scorer reports
  that WebGPU is missing. The manifest asks for Firefox 142, the first version whose Android build reads
  `data_collection_permissions` (`web-ext lint` warns otherwise); the add-on is listed for desktop only.
- **Nine storage buffers.** Firefox on a Mac lets a shader bind 9 storage buffers, where tvmjs asks for 10, so the
  build lowers tvmjs's request to what the GPU offers (`forFirefox` in `build.mjs`). The four kernels that bind 10
  are KV-cache attention the engine never calls, since every window starts a fresh sequence.
- **Where the model runs.** Firefox has no offscreen documents, but its background page has a DOM and WebGPU. So
  the engine (`src/engine/host.ts`) runs in the background page (`src/background/engine-inline.ts`), not in an
  offscreen document (`engine-offscreen.ts`). The build is **Manifest V2** for this: only a V2 background page
  can stay loaded, and with it the model in GPU memory, until Firefox quits.
- **The same code.** The build turns every `chrome.` in the source into Firefox's promise-based `browser.`,
  and `action` falls back to V2's `browserAction`. The manifest is rewritten from `manifest.json` (`toFirefox` in
  `build.mjs`), with other sites under V2's `optional_permissions`. The wording is the same in every build: it says
  "your browser", not a browser's name ("Microsoft Edge", below). Firefox shows a permission prompt only if it is
  asked within the click's own handler, before any `await`, so the popup and options page ask first.
- **Testing it.** `node e2e/firefox-engine.mjs` is `e2e/browser-engine.mjs` for Firefox: it loads `dist-firefox/`
  into an installed Firefox over Marionette (Playwright's Firefox can't load add-ons), allows it on 127.0.0.1 as
  the popup would, waits for badges on the
  fixture pages and writes the engine's scores to `e2e/out/firefox-engine/browser.json`. It needs a GPU. Each run
  starts from a fresh profile and so downloads the weights; `PROFILE=<dir>` keeps the profile, and the second run on
  it should load from the cache (it prints which). In
  Firefox 162 on an M4 Pro, the 13 texts get the same verdicts as in Chrome, P(AI) within 0.0001 and the same
  spans. Loading took about 4 s from a built-in copy of the weights (2.5 s in Chrome), and scoring is about 2× slower.
- **GPU waits cost 100 ms.** Firefox checks for finished GPU work every 100 ms, so each wait for the GPU takes that
  long, even when it is idle (Chrome: under 0.1 ms). tvmjs's own loader waits after every one of the model's 695
  tensors, which took 70 s. The engine loads the weights with its own loader (`src/engine/load.ts`), which waits
  once for every 64 MB it writes to the GPU: 17 waits for v1's 1,084 MB.
- **Lint.** `npx web-ext lint -s dist-firefox` reports no errors. It warns about `innerHTML` twice, in the popup
  and the options page: both are the static globe icon in `src/shared/controls.ts`.

### Submitting it to Mozilla

A release does this for you ([RELEASING.md](RELEASING.md)): it builds the package from the tagged commit and the
stores workflow uploads it. The steps below are what it runs, for building one by hand.

```bash
cd extension && AUTHENTIC_TVMJS=<tvmjs.bundle.js> AUTHENTIC_MLC_WASM=<model .wasm> npm run package:firefox
```

```bash
cd extension && npm run source
```

The first is `AUTHENTIC_BROWSER=firefox npm run build -- --zip`: it builds `dist-firefox/` and packs it as
`release/authentic-firefox-<version>.zip`, about 1.2 MB, the file to upload. It stops if the zip is over 200 MB.
The second packs the source archive AMO asks for with bundled code, `release/authentic-firefox-<version>-source.zip`:
the whole repository at the current commit (`git archive`, `scripts/source-archive.mjs`). It refuses to run with
uncommitted changes, so build the package from the same commit.

`store/firefox/` has the rest:
- `REVIEWER-NOTES.md`, for AMO's "Notes to reviewer": how to build the package, where the engine files come from,
  and why the downloaded weights are data.
- `listing.md`: the listing's text, categories, screenshots (`store/screenshots/`) and privacy policy, for desktop
  Firefox only.

## Microsoft Edge

Edge is built on Chromium, so the Edge build is the Chrome store build ("Sharing it"), Manifest V3 with the engine in
an offscreen document, with one difference:

```bash
cd extension && AUTHENTIC_BROWSER=edge AUTHENTIC_TVMJS=<tvmjs.bundle.js> AUTHENTIC_MLC_WASM=<model .wasm> npm run build
```

- **No weights in the package.** Edge Add-ons publishes no package limit, but its upload page is reported to fail
  above about 35 MB, and the weights are 1.1 GB. So, as in Firefox, the first load downloads them from Hugging Face,
  pinned and checked file by file ("Firefox", above: everything under **Weights from Hugging Face** holds here, with
  the download running in the offscreen document). The manifest adds `unlimitedStorage` so Edge doesn't evict them.
  `AUTHENTIC_MLC_WEIGHTS` is ignored. `__DOWNLOAD__` (`src/shared/flavor.d.ts`) marks the code for it.

The wording needs no Edge version. Microsoft's certification refuses a ported extension that says Chrome, so the
manifest's description and everything the extension shows say "your browser" or "the browser" in every build, not
a browser's name. The one exception is the Linux hint for a missing WebGPU, which points to `chrome://gpu` and
`edge://gpu` (Firefox's says WebGPU is off there). `test/build.test.ts` checks every store build for this.

That builds `dist-edge/`. Load it at `edge://extensions` with **Developer mode** on and **Load unpacked**.
`node e2e/share-smoke.mjs dist-edge` checks it without a GPU, and `--gpu` downloads the weights into a fresh
profile, loads them and scores two posts. Both run in Playwright's Chromium, not Edge itself, which shares its
extension and WebGPU code.

### Submitting it to Microsoft

A release does this for you ([RELEASING.md](RELEASING.md)): it builds the package from the tagged commit and the
stores workflow uploads it. The steps below are what it runs, for building one by hand.

```bash
cd extension && AUTHENTIC_TVMJS=<tvmjs.bundle.js> AUTHENTIC_MLC_WASM=<model .wasm> npm run package:edge
```

That builds `dist-edge/` and packs it as `release/authentic-edge-<version>.zip`, about 1.2 MB, the file to upload in
Microsoft Partner Center. It warns if the zip is over 35 MB. `store/edge/listing.md` has the listing's fields, the
certification notes and the privacy policy's Edge paragraph. Publishing on Edge Add-ons is free.

## Safari

An experimental build for Safari 26 and later on macOS. It isn't published anywhere: Safari takes extensions only
inside a macOS app, made and signed with Xcode.

```bash
cd extension && AUTHENTIC_BROWSER=safari AUTHENTIC_TVMJS=<tvmjs.bundle.js> AUTHENTIC_MLC_WASM=<padded model .wasm> npm run build
```

It is the Firefox build ("Firefox", above) with two differences:

- **Same shape as Firefox's.** Manifest V2, the engine in a persistent background page, the `browser` namespace, and
  the weights downloaded from Hugging Face on first use. Safari offers the 10 storage buffers tvmjs asks for, so
  tvmjs is left as it is.
- **Always padded.** WebKit kills an extension page that stays above 4 GB. Without fixed window lengths, the
  engine's GPU memory grows with every new window length, because Safari keeps destroyed buffers until a garbage
  collection that may not come in time. So `__PAD__` (`src/shared/flavor.d.ts`) turns padding on whatever
  `authentic-model.json` says. `AUTHENTIC_MLC_WASM` must be a wasm compiled with the pooling bias
  (`tools/mlc/README.md`, "Fixed window lengths"), and the build refuses one without it.

That builds `dist-safari/`. To try it without Xcode, open Safari's Settings › Advanced, turn on "Show features for
web developers", then in Settings › Developer click **Add Temporary Extension…** and choose the folder. Safari
removes a temporary extension when it quits or after 24 hours, and reloading it from Settings deletes its storage,
so the weights are downloaded again. With Xcode, `xcrun safari-web-extension-packager dist-safari` (formerly
`safari-web-extension-converter`) makes the app project. `npm run package:safari` also packs the folder as
`release/authentic-safari-<version>.zip`. `store/safari/listing.md` has the Mac App Store listing, the app's help
screen, the review notes and the steps to submit it.

In testing (Safari 27.2 on an M4 Pro), it scored like Chrome, and its memory stayed flat at about 2.5 GB over
114 texts. It is about three times slower than Chrome. The page's memory while loading, measured with `footprint`
once a second in a fresh page:

- **From the cache:** a peak of 1.75–1.86 GB, settling at 1.55 GB (1.42 GB of it the model on the GPU). With
  tvmjs's own loader it was 6.4–6.8 GB, 4.2–4.4 GB of that discarded copies of the weights (ArrayBuffers), so
  the engine loads the weights with its own (`src/engine/load.ts`).
- **The first load,** which downloads the weights: a peak of 1.55–1.60 GB, settling at 1.54 GB, as from the
  cache. The download checks each file's SHA-256 before it goes in the cache, so it gathers the file in memory: each
  of the four downloads at a time reuses one buffer for all its files (about 350 MB in all), and reads the network
  into one reused 1 MB buffer. With a new buffer for every file and every piece, Safari sometimes left up to 1.3 GB of
  them uncollected: in five runs the page peaked at 1.6–4.4 GB and settled at 1.5–2.9 GB.

Long texts used to crash Safari's GPU process ("map async was not successful") when another program was using the
GPU. Safari 27.2 kills it when a batch of GPU work hasn't finished 3 s after it was sent, counting the time the batch
waits behind earlier work (WebKit bug 333642, fixed in WebKit since, but not in Safari 27.2). The engine sent a
window's whole first pass at once, and a window padded to 512 tokens (texts of 385 tokens and more) took 3.7 s while a
training job shared the GPU. So the Safari build waits for the GPU after each model call (`settle` in
`src/engine/host.ts`). Under the same load, the longest single call then took 2.7 s, and three rounds of 21 test
texts, long ones included, scored without a crash and exactly as before. A call that takes over 3 s on its own, on a
slower Mac or a busier GPU, would still crash it. Untested: Macs with less memory, iPhone and iPad, and a packaged
app.

## What you'll see

- **Badges.** On the post sites the badge is a chip in the post's header, so it sits in the page like part of it: after
  the author's (or commenter's) name and degree on LinkedIn, at the end of the name's line on Facebook, X and Reddit,
  after the username on Threads, after the comment author on GitHub, after the title and at the end of each comment's
  header line on Hacker News, at the end of each paper's title on arXiv. If a header isn't found it floats beside the
  post, as it does on Notion and articles. The top level has four verdicts: "Reads as AI" and "Reads as part AI"
  (AI-generated and mixed) as a pink-purple pill, "Reads as human" as a teal one, and "Unclear" as a blue one when the
  score falls between the bands. A dashed outline and hollow dot mean a weak signal. Chips follow the page's own light
  or dark background, not the OS setting. Units under 75 words are never sent: they get a muted "Too short to tell" chip
  in a post's header, and on live-blog posts, but nothing on X and Threads (nearly every post there is short) or in
  articles and passages. While a unit is being scored it shows a pulsing gray dot ("Reading…"). A hollow gray dot
  ("Scorer offline") means the scorer isn't reachable; the toolbar icon then shows "off", and the unit is retried after
  a few seconds. "Show badges for", under Advanced in the options page, picks which verdicts get a badge (all of them
  by default). A text whose verdict is unticked gets no badge and no highlights, but is still scored and counted in
  the activity view. The "Reading…" and "Scorer offline" badges always show.
- **The card** (click a badge) says the verdict in full: "Reads as AI-generated" or "Reads as part AI, part
  human". It also shows the signal strength (how far the score is past the band it crossed, with a
  three-bar meter) and a scale from 0 to 100% split into the human, unclear and AI ranges for the text's length,
  with the score pinned on it. An ⓘ beside it explains the calibration: the length bucket and what each range
  promises on validation texts. Below that is a bar showing what share of the words reads as AI-generated,
  AI-assisted or human, with its own ⓘ saying the passages carry more uncertainty than the label. Under "Reads as
  human" it adds that AI text from other tools is missed more often. The bar doubles as the color key for the
  highlights. When a text reads as AI but no passage is marked (the document head and the token head are
  separate, so they can disagree), the card says so in place of the bar, since a bar at 100% human would
  contradict the label.
- **Highlights** appear when you click a badge, or all the time with "Always show highlights" (under Advanced in
  the options page). Purple marks text that reads as AI-generated and amber marks AI-assisted (edited or
  polished). Human-written text is left unmarked. They're drawn with the CSS Custom Highlight API, so the page's
  own DOM is never changed.
- **Activity** is in the options page ("Activity and settings" in the popup). It shows how many texts and words
  were read, and what share of the scored ones fell in each verdict. You can choose the last hour, today or the
  last 7 days, overall or by site.
  - It stores only counts, never text: per text, when, the site, a 16-hex-digit prefix of its SHA-256 (so a repeat
    counts once), its word count and its verdict (`src/shared/activity.ts`).
  - Rows are kept for 8 days, at most 40,000.
  - You can switch it off or clear it there.

## Layout

```
src/content/    main.ts (observers, units, messaging), adapters.ts (LinkedIn, X, Threads, Facebook, Reddit,
                GitHub, Notion, generic article and passages),
                text.ts (text extraction + offset->Range mapping), overlay.ts (badges, card), highlights.ts
src/background/ main.ts (server or in-browser engine, ports), scheduler.ts (priority queue, batching, cache, drops),
                engine-offscreen.ts / engine-inline.ts (where the engine runs: Chrome / Firefox)
src/engine/     the in-browser scorer: canon2.ts (canon-2, canon-3), tokenizer.ts (Qwen3.5 BPE), spans.ts (alignment, spans,
                verdict), score.ts (windows, the pipeline), host.ts (runs the MLC build on WebGPU with tvmjs)
src/offscreen/  Chrome's offscreen document, which hosts the engine
src/popup/      this site's switch, every site's switch (default sites, "All others",
                added sites), backend choice and status, server port
src/options/    activity view, default sites, other sites (added one by one, or all), and Advanced:
                always-show-highlights and which verdicts get a badge
src/shared/     /score types (mirror src/authentic/server/schema.py), settings, sites.json, activity log, all
                user-facing wording, controls (switches and site icons for the popup and options page)
fixtures/       synthetic feed, article, forum and Notion-like pages
icons/          the extension's icons (scripts/make-icons.mjs)
store/          the share build's notices, screenshots and promo tiles; firefox/: AMO's listing and reviewer notes
```

## Tests

```bash
cd extension && npm test
```

```bash
cd extension && npm run e2e
```

```bash
uv run pytest -q tests/test_server.py
```

`npm test` includes the engine's parity tests. The tokenizer's parity tests need Qwen3.5-2B-Base's
`tokenizer.json`: they look in the Hugging Face cache, or at `AUTHENTIC_TOKENIZER`, and are skipped with a warning
if neither has it. After changing canon-2 or canon-3, the span rules or the tokenizer, regenerate the expected outputs with
`uv run python extension/scripts/make_parity.py`.

The in-browser backend has its own end-to-end run. It needs a GPU and an engine build, so it's kept out of
`npm run e2e`:

```bash
cd extension && node e2e/browser-engine.mjs <out dir> [texts.json]
```

It checks that badges appear on the fixture pages with the browser backend. Then it scores those texts, the long
parity texts and any extra texts you pass through the engine directly, and writes `texts.json` and `browser.json`.
`tools/mlc/score_texts.py` scores the same texts natively and compares the two.

- `npm test`: 35 unit tests (vitest + jsdom) covering the adapters on the fixtures, text extraction,
  offset-to-Range mapping (including a randomized check), the scheduler and the wording guardrails.
- `npm run e2e`: builds, then loads `dist/` into headless Chromium (Playwright; run
  `npx playwright install chromium` once). It drives the fixtures against a stub server on port 8798, through
  a proxy that records every batch. 31 checks, with screenshots in `e2e/out/`.
- `uv run pytest`: the server's tests (stub, schema, origins, GPU guard, offset mapping).
