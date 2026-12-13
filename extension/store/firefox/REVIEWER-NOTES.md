# Notes for the addons.mozilla.org reviewer

> Written with Claude Code.

Paste everything below the line into "Notes to reviewer" when uploading `release/authentic-firefox-<version>.zip`,
with `release/authentic-firefox-<version>-source.zip` as the source code. The field takes 3,000 characters and cuts
off the rest, so keep it under that (`npm test` checks).

---

Authentic labels text on web pages that reads as AI-written. The model runs on the user's GPU (WebGPU); page text is
never sent anywhere.

SOURCE AND BUILD
The source archive is https://github.com/mrgeorge/authentic at the build commit (git archive). The add-on's code is
TypeScript in extension/src/, bundled but not minified by esbuild 0.28 (extension/build.mjs). With Node 22, npm 10
and zip:

    cd extension && npm ci
    AUTHENTIC_BROWSER=firefox AUTHENTIC_TVMJS=<tvmjs.bundle.js> AUTHENTIC_MLC_WASM=<model.wasm> npm run build -- --zip

To check the bundles without building the engine files: unzip the package into pkg/, run the same build without
--zip using pkg/engine/tvmjs.bundle.js and pkg/engine/model.wasm, then diff -r pkg dist-firefox. They are identical.

ENGINE FILES (Apache 2.0, built as tools/mlc/README.md section 4 describes)
- engine/tvmjs.bundle.js: Apache TVM's web runtime, mlc-ai/relax v0.20.0 (b628d91), emscripten 4.0.23. build.mjs
changes one line so it asks for min(10, the GPU's limit) storage buffers per shader stage rather than exactly 10
(Firefox on Macs offers 9).
- engine/model.wasm: compiled by MLC LLM v0.20.0 (mlc_llm compile --device webgpu): TVM's runtime plus the model's
WGSL shaders, no weights. Loaded with WebAssembly.instantiate, hence 'wasm-unsafe-eval'. No eval, no remote code.

WEIGHTS ARE DATA, NOT CODE
The weights (1.1 GB) exceed the 200 MB limit, so the first run downloads them into the Cache API
(src/engine/weights.ts) from huggingface.co/mattneligeorge/authentic-v1-webgpu, pinned to one commit in
src/engine/webgpu-weights.json. They are tensors, a tokenizer and settings, read as numbers and JSON, never run. Each
file must match its listed SHA-256 and size before it is kept or used. The requests send no cookies or referrer and
are the add-on's only network requests. Hugging Face sees the IP address and nothing else, as the privacy policy says.

DATA
Page text is scored in the background page and results stay in memory. Settings and optional verdict counts are in
storage.local. data_collection_permissions is none.

PERMISSIONS
storage: settings and counts. unlimitedStorage: so Firefox doesn't evict the cached weights. activeTab, scripting:
to run on a site the user switches on from the popup. Other sites are optional permissions, asked for one at a time.

MV2: a persistent background page keeps the model (about 1 GB of GPU memory) loaded; an MV3 one is unloaded when idle.

LINT: both innerHTML warnings are one assignment of a constant SVG icon (GLOBE in src/shared/controls.ts), never page
or user text.
