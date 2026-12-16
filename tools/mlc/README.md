# v1 in the browser: MLC-LLM / tvmjs on WebGPU

> Written with Claude Code.

These tools compile a trained v1 run (Qwen3.5-2B-Base + LoRA + our three heads) with MLC-LLM, so it runs in the
browser on WebGPU with no local server. The heads are compiled into the model as a `score` function. One call takes a
sequence's embeddings and returns:
- the doc logits `[1, 2]` (sigmoid gives p_ai and involvement);
- the token-head logits `[1, n, 3]`.

Only a few KB come back from the GPU per window.

Nothing here is committed output: weights, the compiled wasm and every score file stay local (they derive from
`runs/`). The working folder below is any scratch directory, `$W`.

## 1. Toolchain (macOS 26, Apple silicon)

Use the **stable** pair from the `v0.9.dev0` release of `mlc-ai/package`, which was built together on
2026-07-13 from tag v0.20.0 of both `mlc-ai/relax` (TVM) and `mlc-ai/mlc-llm`. Despite the 0.20 version, it includes
Qwen3.5. The nightly pair (`mlc_ai_nightly_cpu` 0.26.dev246 with `mlc_llm_nightly_cpu` 0.26.dev6) doesn't match
itself and fails to compile.

```bash
uv venv --python 3.12 $W/.venv
```

```bash
uv pip install --python $W/.venv/bin/python mlc_ai_cpu-0.20.0-py3-none-macosx_26_0_arm64.whl mlc_llm_cpu-0.20.0.dev0-py3-none-macosx_26_0_arm64.whl "apache-tvm-ffi==0.1.11" psutil pytest
```

- **Re-sign the dylibs.** delocate broke the wheels' code signatures, and macOS kills `import tvm` with "Code
  Signature Invalid". Run `codesign --force -s - <file>` on every `.dylib`/`.so` under `site-packages/{tvm,mlc_llm,tvm_ffi}`.
- **Pin `apache-tvm-ffi` to 0.1.11.** 0.1.12 and later abort or are missing symbols.
- **Add the heads to the model:**

  ```bash
  python patch_heads.py $W/.venv/lib/python3.12/site-packages/mlc_llm/model/qwen35/qwen35_model.py
  ```

## 2. Weights

Use the repo env (`uv run`) for anything that imports `authentic`.

1. `python merge_lora.py runs/models/v1-f <Qwen3.5-2B-Base HF dir> $W/merged` merges the LoRA into the base model and
   writes F32 linears plus `heads.safetensors`.
2. `python make_source.py $W/merged $W/src` builds the MLC source folder: the heads renamed to `authentic.*`, plus a
   safetensors index.
3. With the MLC venv:
   - `python -m mlc_llm convert_weight $W/src --quantization q4f16_1 --device cpu -o $W/q4` (0.99 GB, 10 s; the heads
     stay float32 and the final norm's +1 is folded in);
   - `python -m mlc_llm gen_config $W/src --quantization q4f16_1 --conv-template qwen2 --context-window-size 4096 --prefill-chunk-size 512 -o $W/q4`.

## 3. Native Metal (same numbers as the browser, faster to evaluate)

```bash
python -m mlc_llm compile $W/q4/mlc-chat-config.json --device metal -o $W/v1f-metal.dylib
```

- **Score the validation set:**
  1. `prep_seqs.py <val.parquet> <tokenizer dir> seqs.pkl` (repo env) writes the windows and first 100 words exactly as
     MLX reads them.
  2. `score_mlc.py $W/v1f-metal.dylib $W/q4 seqs.pkl out.parquet` (MLC venv) scores them.
- **Inside `score_mlc.py`:** for each sequence it calls `embed` then `score`. The paged KV cache
  (`create_tir_paged_kv_cache`) and the RNN state (`create_rnn_state`) each get
  `kv_state_add_sequence` / `begin_forward` / `end_forward` / `remove_sequence`.
- **Compare with MLX:**
  - `mlx_win_ai.py` gives MLX window scores for the long AI rows (MLX's stored window scores cover humans only).
  - `analyze_val.py` refits the 1%-FPR thresholds and compares TPR.
- **Spans:** `prep_spans.py` → `score_mlc.py ... --tokens` → `spans_compare.py`, which uses `authentic.eval.spans`' own
  metrics against MLX's cached token predictions.

## 4. WebGPU

The compile links TVM's web runtime, which has to be built from the same TVM source:
- `mlc-ai/relax` tag v0.20.0 (commit b628d91), with submodules;
- `mlc-ai/mlc-llm` tag v0.20.0, with the `3rdparty/tokenizers-cpp` submodule.

Use **emscripten 4.0.23** via emsdk, the version TVM's CI pins. Homebrew's emscripten 7.x fails, first on libc++
headers and then at link time.

```bash
cd tvm/web && make && npm install && npm run bundle
```

```bash
cd mlc-llm/web && TVM_SOURCE_DIR=<tvm> make
```

```bash
TVM_SOURCE_DIR=<tvm> MLC_LLM_SOURCE_DIR=<mlc-llm> TVM_LIBRARY_PATH=<tvm>/web/dist/wasm python -m mlc_llm compile $W/q4/mlc-chat-config.json --device webgpu -o $W/v1f-webgpu.wasm
```

`TVM_LIBRARY_PATH` is how the compiler finds `wasm_runtime.bc` and friends. The build takes 28 s and gives a 6.9 MB wasm.

**The harness** is `web/index.html`, which uses plain tvmjs: instantiate, `initWebGPU`, `fetchTensorCache`,
`createVirtualMachine`, `asyncLoadWebGPUPipelines`, then the same call sequence as on Metal.
- **Ids:** pass sequence ids as `new tvmjs.Scalar(0, "int64")`; a plain JS number arrives as a float and aborts.
- **Serve and run:** put `tvmjs.bundle.js` (from `tvm/web/dist`), `model.wasm`, `weights/` (= `$W/q4`) and `seqs.json`
  (the prep pickle's `jobs` and `seqs`) in one folder. Serve it with `node web/serve.mjs <folder> <port>` and run
  `node web/run.mjs http://127.0.0.1:<port>/index.html <chrome profile dir> result.json`, which opens headed Chrome with
  WebGPU.
- **Convert:** `web_to_parquet.py` turns the result into the same parquet as `score_mlc.py`.
- **The extension:** `extension/README.md`, "In the browser". To check it against this build, run
  `score_texts.py <lib> <weights> texts.json metal.json browser.json`. It scores the texts that
  `extension/e2e/browser-engine.mjs` wrote with the native library, using the server's pipeline, and compares
  them with the extension's results.

## 5. Surprisal-channel runs (v1-j)

v1-g onwards add a surprisal channel: the frozen base model (LoRA off) gives, at each token, the surprisal and the
entropy over the whole 248,320-token vocabulary. Those features feed two small heads: `s_tok` per token and `s_doc`
per window. Merging the LoRA would need a second copy of the 16 adapted layers for the base pass. So for these runs
the adapters stay unmerged. One set of 4-bit base weights serves both passes, and the rank-16 adapters are added on
top in float32.

- **Weights.** `make_source_lora.py runs/models/v1-j <Qwen3.5-2B-Base HF dir> $W/src` (repo env) symlinks the base
  checkpoint and writes three files:
  - `authentic-heads.safetensors`, which includes `s_tok`/`s_doc`;
  - `authentic-lora.safetensors`, with each adapter as `<linear>_lora_a` [r, in] and `_lora_b` [out, r]. That is
    nn.Linear's layout: MLC's low-batch GEMV schedule fails on [in, out] with "Memory verification failed ...
    directly accessed by host memory";
  - `authentic-model.json`, with the run, its text form (canon-3), the LoRA layers, rank and scale, and later the
    engine's threshold.
- **Model.** The same `patch_heads.py` handles both kinds of run. It reads `authentic-model.json` through
  `AUTHENTIC_MODEL`, because MLC's config drops keys it doesn't know. Without it, it builds v1-f's `score`.
- **Convert and compile.** Export `AUTHENTIC_MODEL=$W/src/authentic-model.json` for every `mlc_llm` command:
  `convert_weight` and `gen_config` as in section 2, then `cp $W/src/authentic-model.json $W/q4/`, then `compile`
  as in sections 3 and 4. The build is 1.0 GB of weights; the Metal library is 5.9 MB and the wasm 8.8 MB. A CPU
  (llvm) build is impossible, because the gated-delta-net kernel is GPU-only, so numbers come only from Metal or
  WebGPU.
- **Calls per window.** Instead of `score`, a surprisal build exports four functions:
  1. `trunk(embeds)` runs layers 0–7, where nothing is adapted, and returns their output `h0`.
  2. `base_top(h0)` runs layers 8–23 with the adapters off, plus the final norm.
  3. `vocab_stats(h, positions, next_ids)` returns, for up to 128 positions at a time, the log-sum-exp over the
     vocabulary, the next token's logit and the mean logit under the softmax. The full 512 × 248k logits never
     exist at once: a chunk is 127 MB of float32, within the 1 GB binding tvmjs asks for.
  4. `score_top(h0, tok_feats, doc_stats)` runs layers 8–23 again with the adapters on, then the heads.

  The KV cache and RNN state are reset between the two top passes. Layers 0–7 run once.
- **Fixed window lengths.** With `"pool_mask": true` in `authentic-model.json` (make_source_lora.py writes it;
  add it by hand to an older `$W/src/authentic-model.json` before converting and compiling), `score_top` takes one
  more input, `pool_bias`: 0 at real tokens and -1e30 at padding, added to the attention pooling's logits. The
  extension then pads every window with token 0 to 128, 256, 384 or 512 tokens, and calls `vocab_stats` on whole
  128-position chunks. Without fixed lengths, tvmjs's pooled allocator kept a new set of GPU buffers for every
  window length; Safari keeps destroyed buffers' memory too long to empty the pool, and went past its 4 GB limit
  (`extension/src/engine/pad.ts`). The padding is exact in principle: the model is causal, the token head reads
  only the real rows, and the bias masks the pooling as training does (train.Detector). The weights don't change,
  only the wasm, but check a new build with `check_v1j.sh` before shipping it, and keep the json and the wasm
  together: an engine given a flag the wasm wasn't compiled with calls it with the wrong arguments.
  The check on v1-j (2026-12-15) found it exact in practice too. Across the 5,179 validation texts, their 100-word
  cuts and the 742 splices, window scores moved by at most 2.1e-08 against the unpadded build, and every accuracy
  figure and the refit threshold came out the same. The cost is speed: the padded positions are computed too.
  In Chrome on an M4 Pro, the 60-post feed took 41.7 s, against 34.8 s unpadded.
  So the published build leaves `pool_mask` off. Chrome and Firefox don't need the padding, and the flag is for a
  Safari build (`AUTHENTIC_BROWSER=safari`), which turns padding on in its own package rather than through the
  shared json, and refuses a wasm compiled without the bias (`extension/README.md`, "Safari").
- **Features.** `extension/src/engine/surprisal.ts` turns the stats into the 6 token features and 6 window stats
  (train.surprisal_features). Its parity fixture comes from `extension/scripts/make_parity.py`.
- **The check.** `zsh check_v1j.sh` is one command, and it waits for a free GPU before each GPU step.
  1. `prep_check.py` writes the validation texts, the splices and a fixed bench sample into the check folder
     (local only).
  2. It builds the extension twice, once with v1-f and once with v1-j.
  3. `extension/e2e/check-engine.mjs` scores every validation text (whole, and its first 100 words) and every splice
     (with token probabilities) through the extension's offscreen engine. The output is resumable JSONL.
  4. `mlx_windows.py` gives MLX's max-over-windows scores for the rows longer than one window.
  5. `check_engine.py` compares the engine with MLX and prints markdown. It covers AUROC and TPR@1% at each
     engine's own threshold (windows, first 512 tokens, first 100 words), TPR on mostly-AI texts, and the
     splices' within-document AUROC. It writes the refit threshold into `$W/q4/authentic-model.json`.
  6. It measures the speed of both builds on the same texts.

  The report lands in `$C/report.md`. The Python steps run in the main checkout's environment (`uv run --no-sync
  --project`), because that is where `runs/` and `data/` are.
- **Bands.** `authentic.model.fit_calibration` fits length-bucket bands on the check's raw engine scores
  into `runs/models/<run>/calibration-browser.json`. To copy them into the
  build, where the extension reads them in place of the single threshold, run
  `python add_calibration.py runs/models/v1-j/calibration-browser.json $W/q4/authentic-model.json`. Rebuild the
  extension afterwards.
