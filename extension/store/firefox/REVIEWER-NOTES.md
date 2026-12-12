# Notes for the addons.mozilla.org reviewer

> Written with Claude Code.

Paste this into "Notes to reviewer" when uploading `release/authentic-firefox-<version>.zip`, with
`release/authentic-firefox-<version>-source.zip` as the source code.

---

Authentic labels text on web pages that reads as AI-written. The model runs in Firefox on the user's GPU
(WebGPU); the text it reads is never sent anywhere.

**Source and build.** The source archive is the public repository https://github.com/mrgeorge/authentic at the
commit this package was built from, made with `git archive` (`npm run source`). The add-on's own code is
TypeScript in `extension/src/`, bundled by esbuild 0.28 (`extension/build.mjs`) into `background.js`,
`content.js`, `popup.js` and `options.js`. The bundles are not minified: esbuild only drops the branches for other
builds, so names and most comments stay readable. To build it (we use Node 22 and npm 10; it also needs `zip`):

```bash
cd extension
npm ci
AUTHENTIC_BROWSER=firefox AUTHENTIC_TVMJS=<tvmjs.bundle.js> AUTHENTIC_MLC_WASM=<model.wasm> npm run build -- --zip
```

That writes `dist-firefox/` and `release/authentic-firefox-<version>.zip`. To check the bundles without building
the two engine files below, pass the package's own copies: unzip the package into `pkg/`, then

```bash
AUTHENTIC_BROWSER=firefox AUTHENTIC_TVMJS=pkg/engine/tvmjs.bundle.js AUTHENTIC_MLC_WASM=pkg/engine/model.wasm npm run build
```

```bash
diff -r pkg dist-firefox
```

The two folders come out the same.

**The engine files: `engine/tvmjs.bundle.js` and `engine/model.wasm`.** These are the third-party runtime that
runs the model, built from source as `tools/mlc/README.md` (section 4) describes:
- `engine/tvmjs.bundle.js` is Apache TVM's web runtime (Apache 2.0), from `mlc-ai/relax` tag v0.20.0 (commit
  b628d91), built with emscripten 4.0.23: `cd tvm/web && make && npm install && npm run bundle`, giving
  `web/dist/tvmjs.bundle.js`. `build.mjs` changes one line of it (`forFirefox`), so that it asks the GPU for
  as many storage buffers per shader stage as it offers, up to 10, rather than exactly 10 (Firefox on Macs offers 9):
  `const requiredMaxStorageBuffersPerShaderStage = 10;` becomes
  `const requiredMaxStorageBuffersPerShaderStage = Math.min(10, adapter.limits.maxStorageBuffersPerShaderStage);`.
- `engine/model.wasm` is the model's library, compiled by MLC LLM v0.20.0 (Apache 2.0) with
  `python -m mlc_llm compile <mlc-chat-config.json> --device webgpu`: TVM's runtime compiled to WebAssembly, plus
  the model's GPU kernels as WGSL shaders. It holds no weights. The extension loads it with
  `WebAssembly.instantiate`, which is what the manifest's `'wasm-unsafe-eval'` is for; there is no `eval` and no
  remote code.

**The model's weights are downloaded data, not code.** Mozilla's store takes packages of at most 200 MB, and the
weights are 1.1 GB, so the first run downloads them once into the Cache API (`extension/src/engine/weights.ts`):
- From `https://huggingface.co/mattneligeorge/authentic-v1-webgpu/resolve/<commit>/<file>`, pinned to one commit
  in `extension/src/engine/webgpu-weights.json`, which is in the package's bundle.
- The files are 4-bit tensors (`params_shard_*.bin`), their shapes and types (`tensor-cache.json`), the tokenizer's
  vocabulary (`tokenizer.json`) and the model's settings (`authentic-model.json`). They are read as numbers and
  JSON, never run.
- Each file must have the SHA-256 and size listed in `webgpu-weights.json` before it is kept or used. A file that
  doesn't match, or a download that is cut off, is not kept, and the load fails with an error.
- The requests carry no cookies and no referrer (`credentials: "omit"`, `referrerPolicy: "no-referrer"`).
- They are the add-on's only network requests. Hugging Face sees the user's IP address, as with any download, and
  nothing else: no text, no identifier. The listing's privacy policy says so.

**No user data leaves the browser.** The text on pages is scored inside the background page and the results stay
in memory. Settings and optional counts of verdicts are kept in `storage.local`. So
`data_collection_permissions` is `["none"]`.

**Permissions.**
- `storage`: settings and counts.
- `unlimitedStorage`: the 1.1 GB of downloaded weights in the Cache API, so that Firefox doesn't evict them and
  download them again.
- `activeTab` and `scripting`: to run the content script on a site the user switches on from the popup.
- The content script runs on the sites listed in the manifest. Other sites are optional permissions, asked for one
  at a time when the user switches them on.

**Manifest V2.** The model takes about 1 GB of GPU memory and seconds to load. A persistent background page keeps
it loaded; a V3 background page is unloaded when idle.

**Lint.** `web-ext lint` warns twice about `innerHTML` (in `popup.js` and `options.js`). Both are the same
assignment of a constant SVG icon (`GLOBE` in `extension/src/shared/controls.ts`), never page or user text.
