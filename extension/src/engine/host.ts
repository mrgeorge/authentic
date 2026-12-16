// The in-browser engine: a v1 run itself, compiled by MLC to WebGPU (tools/mlc/README.md), run with tvmjs. It
// loads the model on first use, then scores what the background asks for. Text never leaves the extension. It runs
// in an offscreen document in Chrome and Edge (src/offscreen/main.ts), and in Firefox's background page itself
// (src/background/engine-inline.ts), since Firefox has no offscreen documents and its background page has a DOM.
//
// engine/tvmjs.bundle.js and engine/model.wasm are built into the extension (build.mjs). The weights are the
// MLC folder (tensor-cache.json, params_shard_*.bin, tokenizer.json, and authentic-model.json for runs after
// v1-f): built in too (modelUrl ""), or any http(s) folder, which is fetched once into the Cache API. The Firefox
// and Edge builds have no built-in copy: modelUrl "" there is the pinned Hugging Face folder, downloaded on the first load
// and checked file by file against its SHA-256 (weights.ts). They go onto the GPU through engine/load.ts, a shard at
// a time as a stream, rather than through tvmjs's loader (load.ts says why).
//
// v1-f's build has one `score` call per window. A surprisal-channel build (v1-j) has two passes per window over one
// set of base weights (tools/mlc/README.md, section 5): trunk, base_top and vocab_stats give the frozen base
// model's statistics, engine/surprisal.ts turns them into features, and score_top runs the adapted layers and heads.
// A build whose authentic-model.json sets pool_mask runs every window padded to one of a few fixed lengths, so
// tvmjs reuses its GPU buffers rather than making new ones for each length (engine/pad.ts says why).

import { engineInfo, runText, scoreText, type AuthenticModel, type EngineInfo, type ModelOutput, type Runner } from "./score";
import { padIds, padRows, paddedLength, poolBias, vocabChunks } from "./pad";
import { DOC_STATS, SURPRISAL_FEATURES, surprisalFeatures } from "./surprisal";
import { QwenTokenizer } from "./tokenizer";
import type { EngineStatus, RawResponse, RawResult, ScoreResponse, ToOffscreen } from "../shared/types";
import { UNSUPPORTED, downloadText, loadingText, unsupported } from "../shared/wording";
import { HOSTED_WEIGHTS, PINNED, VerifiedCache } from "./weights";
import { ShardWriter, WrongLength, pieces, type TensorCacheList, type TensorSink } from "./load";

/* eslint-disable @typescript-eslint/no-explicit-any */
declare const tvmjs: any; // engine/tvmjs.bundle.js, loaded by offscreen.html (background.html in Firefox)

const BUILT_IN = "engine/weights/";
/** The weights for modelUrl "": inside the extension, except in Firefox and Edge, whose stores take far smaller
 * packages (src/engine/weights.ts). */
const DEFAULT_WEIGHTS = __DOWNLOAD__ ? HOSTED_WEIGHTS : BUILT_IN;
const CACHE_SCOPE = "authentic-model";

interface Engine {
  run: Runner;
  tokenizer: QwenTokenizer;
  info: EngineInfo;
  /** Frees the model's GPU memory (tvmjs destroys the device); the engine is unusable afterwards. */
  dispose(): void;
}

const WEIGHTS_SHARE = 0.95; // of the load progress: fetching weights; the rest is compiling GPU shaders
const DOWNLOAD_SHARE = 0.9; // of the load progress, when the load downloads the weights first (Firefox's and Edge's first)
const STAGING_BYTES = 4 << 20; // bytes per write to the GPU while loading the weights (load.ts)
// Bytes written to the GPU between waits for it while loading. writeBuffer copies its data when it is called, so the
// waits aren't needed for correctness; they keep the uploads the browser has queued (and its copies of them) to
// about this much. They are few because each one takes 100 ms in Firefox (README, "Firefox").
const SYNC_BYTES = 64 << 20;
const VOCAB_CHUNK = 128; // positions per vocab_stats call: 128 x 248,320 float32 logits is 127 MB on the GPU

let status: EngineStatus = { state: "idle", progress: 0, text: "not loaded" };
let loaded: { url: string; engine: Promise<Engine> } | null = null;

const resolveUrl = (modelUrl: string) => {
  const u = new URL(modelUrl || DEFAULT_WEIGHTS, location.href).href;
  return u.endsWith("/") ? u : u + "/";
};

/**
 * tvmjs asks for the GPU with powerPreference "high-performance". Chrome on Windows ignores that option and warns
 * each time it is passed (crbug.com/369219127), and the warning shows on chrome://extensions as an error of
 * ours. So on Windows, leave the option out. Nothing else in this document asks for an adapter.
 */
function quietPowerPreference() {
  const gpu = (navigator as any).gpu;
  if (!gpu || gpu.requestAdapter.quiet || !/Windows/.test(navigator.userAgent)) return;
  const request = gpu.requestAdapter.bind(gpu);
  const quiet = (options: Record<string, unknown> = {}) => {
    const { powerPreference: _ignored, ...rest } = options;
    return request(rest);
  };
  quiet.quiet = true;
  gpu.requestAdapter = quiet;
}

async function load(url: string): Promise<Engine> {
  status = { state: "loading", progress: 0, text: "starting WebGPU", modelUrl: url };
  const lib = await fetch("engine/model.wasm").catch(() => null);
  if (!lib?.ok || typeof tvmjs === "undefined") {
    throw new Error("this build has no in-browser engine (build with AUTHENTIC_TVMJS and AUTHENTIC_MLC_WASM)");
  }
  const wasm = new Uint8Array(await lib.arrayBuffer());
  const tvm = await tvmjs.instantiate(wasm, tvmjs.createPolyfillWASI(), (m: string) => console.debug("[tvm]", m));
  quietPowerPreference();
  const gpu = await tvmjs.detectGPUDevice().catch((e: Error) => {
    const m = String(e?.message ?? e);
    throw new Error(/compatible GPU/.test(m) ? UNSUPPORTED.noGPU : m);
  });
  if (!gpu) throw new Error(UNSUPPORTED.noWebGPU);
  if (!gpu.device.features.has("shader-f16")) {
    throw new Error(UNSUPPORTED.noF16);
  }
  const ai = gpu.adapterInfo ?? {};
  status.adapter = [ai.vendor, ai.architecture].filter(Boolean).join(" ") || "unknown adapter";
  tvm.initWebGPU(gpu.device);
  // the pinned Hugging Face weights (Firefox and Edge), downloaded once and checked; only after the GPU checks above, so a
  // computer that can't run the model downloads nothing
  const verified = __DOWNLOAD__ && url === HOSTED_WEIGHTS ? new VerifiedCache(url, PINNED.files, CACHE_SCOPE) : null;
  let downloaded = 0; // the share of the progress the download took
  if (__DOWNLOAD__ && verified) {
    try {
      const bytes = await verified.ensureAll((done, total) => {
        status = { ...status, progress: (DOWNLOAD_SHARE * done) / total, text: downloadText(done, total), download: true };
      });
      if (bytes) downloaded = DOWNLOAD_SHARE;
    } finally {
      status = { ...status, download: undefined };
    }
  }
  const dev = tvm.webgpu();
  const direct = url.startsWith(chrome.runtime.getURL(""));

  /** A file of the weights folder: from the checked cache (the pinned weights), from inside the extension (built
   * in; the Cache API refuses extension URLs), or else from the Cache API, fetched into it the first time. Null if
   * `optional` and the folder has no such file. */
  const file = async (name: string, optional = false): Promise<Response | null> => {
    const key = url + name;
    if (__DOWNLOAD__ && verified) return optional && !verified.has(name) ? null : verified.response(key);
    if (direct) {
      const r = await fetch(key).catch(() => null);
      if (r?.ok) return r;
      if (optional) return null;
      throw new Error(`${key}: not in this build`);
    }
    const cache = await caches.open(CACHE_SCOPE);
    let r = await cache.match(key);
    if (!r) {
      const f = await fetch(key);
      if (!f.ok) {
        if (optional && f.status === 404) return null;
        throw new Error(`${key}: HTTP ${f.status}`);
      }
      await cache.put(key, f);
      r = await cache.match(key);
      if (!r) throw new Error(`${key}: the browser's cache didn't keep it`);
    }
    return r;
  };
  /** A JSON file of the weights folder; null if `optional` and the folder has none. */
  const json = async (name: string, optional = false): Promise<unknown> => {
    // the checked cache also checks the file's size
    if (__DOWNLOAD__ && verified) return optional && !verified.has(name) ? null : verified.fetchWithCache(url + name, "json");
    const r = await file(name, optional);
    return r && r.json();
  };

  // The weights, streamed onto the GPU a shard at a time (load.ts), into tvmjs's tensor cache, where
  // getParamsFromCacheByName finds them below.
  const list = (await json("tensor-cache.json")) as TensorCacheList;
  const total = list.records.reduce((n, shard) => n + shard.nbytes, 0);
  const staging = new Uint8Array(STAGING_BYTES);
  const sink: TensorSink<any> = {
    open: (r) => tvm.withNewScope(() => tvm.detachFromCurrentScope(tvm.empty(r.shape, r.dtype, dev))),
    write: (t, offset, bytes) => tvm.lib.webGPUContext.copyRawBytesToBuffer(bytes, t.getDataPtr(), offset, bytes.length),
    close: (r, t) => {
      tvm.tensorCacheUpdate(r.name, t, false);
      t.dispose();
    },
  };
  let read = 0; // bytes of the shards read
  let written = 0; // bytes written to the GPU, by the shards before this one
  let synced = 0;
  const progress = () => {
    // the weights take nearly all of the progress after the download, if there was one; the GPU shaders the rest
    const p = downloaded + (1 - downloaded) * WEIGHTS_SHARE * (read / total);
    status = { ...status, progress: Math.max(status.progress, p), text: loadingText(read, total) };
  };
  progress();
  for (const shard of list.records) {
    const writer = new ShardWriter(shard, staging, sink);
    const r = await file(shard.dataPath);
    if (!r?.body) throw new Error(`${url + shard.dataPath}: no body`);
    try {
      for await (const piece of pieces(r.body)) {
        writer.push(piece);
        read += piece.length;
        if (written + writer.bytesWritten - synced >= SYNC_BYTES) {
          synced = written + writer.bytesWritten;
          await dev.sync();
        }
        progress();
      }
      writer.finish();
    } catch (e) {
      if (__DOWNLOAD__ && verified && e instanceof WrongLength) throw await verified.damaged(url + shard.dataPath);
      throw e;
    }
    written += writer.bytesWritten;
  }
  await dev.sync();
  tvm.cacheMetadata = { ...tvm.cacheMetadata, ...list.metadata };

  // tvmjs reports the GPU shaders from 0 to 1, after the weights
  tvm.registerInitProgressCallback((r: { progress: number; text: string }) => {
    if (!/GPU shader modules/.test(r.text)) return;
    const p = downloaded + (1 - downloaded) * (WEIGHTS_SHARE + (1 - WEIGHTS_SHARE) * r.progress);
    status = { ...status, progress: Math.max(status.progress, p), text: r.text };
  });

  const tokenizer = new QwenTokenizer((await json("tokenizer.json")) as ConstructorParameters<typeof QwenTokenizer>[0]);
  const info = engineInfo((await json("authentic-model.json", true)) as AuthenticModel | null);

  status = { ...status, text: "compiling GPU pipelines" };
  tvm.beginScope();
  const vm = tvm.detachFromCurrentScope(tvm.createVirtualMachine(dev));
  await tvm.asyncLoadWebGPUPipelines(vm.getInternalModule());
  const md = JSON.parse(vm.getFunction("_metadata")().toString());
  const params = tvm.detachFromCurrentScope(tvm.getParamsFromCacheByName(md.params.map((p: { name: string }) => p.name)));
  const S = (...v: number[]) => tvm.makeShapeTuple(v);
  const seq0 = new tvmjs.Scalar(0, "int64");
  const g = (n: string) => tvm.detachFromCurrentScope(tvm.getGlobalFunc(n));
  const add = g("vm.builtin.kv_state_add_sequence");
  const remove = g("vm.builtin.kv_state_remove_sequence");
  const begin = g("vm.builtin.kv_state_begin_forward");
  const end = g("vm.builtin.kv_state_end_forward");
  const fn = (name: string) => {
    try {
      return tvm.detachFromCurrentScope(vm.getFunction(name));
    } catch {
      throw new Error(`model.wasm has no "${name}": it was compiled for a different run than the weights (${info.model})`);
    }
  };
  const embed = fn("embed");
  const [score, trunk, baseTop, vocabStats, scoreTop] = info.surprisal
    ? [null, fn("trunk"), fn("base_top"), fn("vocab_stats"), fn("score_top")]
    : [fn("score"), null, null, null, null];
  const kv = tvm.detachFromCurrentScope(vm.getFunction("create_tir_paged_kv_cache")(S(1), S(4096), S(512), S(16), S(0)));
  const rnn = tvm.detachFromCurrentScope(vm.getFunction("create_rnn_state")(S(1), S(1)));
  tvm.endScope();

  // One window at a time: the KV cache and RNN state hold one sequence.
  const open = (n: number) => {
    for (const st of [kv, rnn]) {
      add(st, seq0);
      begin(st, S(0), S(n));
    }
  };
  const close = () => {
    end(rnn);
    end(kv);
    remove(kv, seq0);
    remove(rnn, seq0);
  };
  /** The heads' outputs, read back: [1, 2] doc logits and [1, len, 3] token logits, of which the first n rows. */
  const readOut = async (r: { get(i: number): unknown }, n: number, len: number): Promise<ModelOutput> => {
    const doc = tvm.empty([1, 2], "float32", tvm.cpu()).copyFrom(r.get(0));
    const tok = tvm.empty([1, len, 3], "float32", tvm.cpu()).copyFrom(r.get(1));
    await dev.sync();
    return { doc: Float32Array.from(doc.toArray()), tok: Float32Array.from(tok.toArray()).slice(0, n * 3) };
  };

  /** A GPU array that keeps its buffer for the engine's life: one per input of a padded build (pad.ts), since a
   * buffer made for one call is destroyed at its end. Called inside a scope. */
  const kept = (shape: number[], dtype: string) => tvm.detachFromCurrentScope(tvm.empty(shape, dtype, dev));
  const perLength = new Map<number, { ids: any; bias: any; feats: any }>();
  const chunkInputs: { positions: any; next: any }[] = []; // one per vocab_stats call of a window, so none is rewritten before the GPU reads it
  let docStats: any = null;

  /** A window's ids on the GPU: padded to a fixed length with its pooling bias (pad.ts), or as they are for a build
   * without the pooling mask. */
  const place = (ids: Int32Array) => {
    const n = ids.length;
    if (!info.poolMask) return { n, len: n, ids: tvm.empty([n], "int32", dev).copyFrom(ids), bias: null, feats: null };
    const len = paddedLength(n);
    let k = perLength.get(len);
    if (!k) {
      k = { ids: kept([len], "int32"), bias: kept([1, len, 1], "float32"), feats: info.surprisal ? kept([1, len, SURPRISAL_FEATURES], "float32") : null };
      perLength.set(len, k);
    }
    k.ids.copyFrom(padIds(ids, len));
    k.bias.copyFrom(poolBias(n, len));
    return { n, len, ...k };
  };
  const embedded = (ids: unknown, len: number) => {
    const e = embed(ids, params);
    return e.view([1, len, e.shape[1]]);
  };
  /** The model's extra input, last before the weights, in a build with the pooling mask. */
  const masked = (bias: unknown) => (info.poolMask ? [bias, params] : [params]);

  const runPlain = async (ids: Int32Array) => {
    tvm.beginScope();
    try {
      const w = place(ids);
      const e3 = embedded(w.ids, w.len);
      open(w.len);
      const r = score(e3, kv, rnn, ...masked(w.bias));
      close();
      return await readOut(r, w.n, w.len);
    } finally {
      tvm.endScope();
    }
  };

  /** The base model's vocab_stats at every position of a window but its last, as (n - 1) x 3. */
  const statsOf = async (hb: unknown, ids: Int32Array): Promise<Float32Array> => {
    const n = ids.length;
    const parts: [number, number, unknown][] = [];
    if (info.poolMask) {
      // every call at the full chunk length, so its 127 MB of logits reuse one buffer
      vocabChunks(ids, VOCAB_CHUNK).forEach((c, i) => {
        chunkInputs[i] ??= { positions: kept([VOCAB_CHUNK], "int32"), next: kept([VOCAB_CHUNK], "int32") };
        const k = chunkInputs[i];
        k.positions.copyFrom(c.positions);
        k.next.copyFrom(c.next);
        parts.push([c.start, c.count, tvm.empty([VOCAB_CHUNK, 3], "float32", tvm.cpu()).copyFrom(vocabStats(hb, k.positions, k.next, params))]);
      });
    } else {
      for (let a = 0; a < n - 1; a += VOCAB_CHUNK) {
        const c = Math.min(VOCAB_CHUNK, n - 1 - a);
        const pos = tvm.empty([c], "int32", dev).copyFrom(Int32Array.from({ length: c }, (_, i) => a + i));
        const next = tvm.empty([c], "int32", dev).copyFrom(ids.slice(a + 1, a + 1 + c));
        parts.push([a, c, tvm.empty([c, 3], "float32", tvm.cpu()).copyFrom(vocabStats(hb, pos, next, params))]);
      }
    }
    await dev.sync();
    const stats = new Float32Array(Math.max(n - 1, 0) * 3);
    for (const [a, c, t] of parts) stats.set((t as { toArray(): Float32Array }).toArray().subarray(0, c * 3), a * 3);
    return stats;
  };

  const runSurprisal = async (ids: Int32Array) => {
    tvm.beginScope();
    try {
      // pass 1, LoRA off: the layers below the adapters once (h0 serves both passes), then the base model's top
      const w = place(ids);
      const e3 = embedded(w.ids, w.len);
      open(w.len);
      const h0 = trunk(e3, kv, rnn, params).get(0);
      const hb = baseTop(h0, kv, rnn, params).get(0);
      close();
      // its statistics over the vocabulary, a chunk of positions at a time (position t predicts ids[t + 1])
      const f = surprisalFeatures(await statsOf(hb, ids), w.n, info.featureScale);
      // pass 2, LoRA on: the adapted layers again from h0, then the heads with the features
      let tf, ds;
      if (info.poolMask) {
        tf = w.feats.copyFrom(padRows(f.tok, w.n, SURPRISAL_FEATURES, w.len));
        docStats ??= kept([1, DOC_STATS], "float32");
        ds = docStats.copyFrom(f.doc);
      } else {
        tf = tvm.empty([1, w.n, SURPRISAL_FEATURES], "float32", dev).copyFrom(f.tok);
        ds = tvm.empty([1, DOC_STATS], "float32", dev).copyFrom(f.doc);
      }
      open(w.len);
      const r = scoreTop(h0, tf, ds, kv, rnn, ...masked(w.bias));
      close();
      return await readOut(r, w.n, w.len);
    } finally {
      tvm.endScope();
    }
  };
  const runOnce = info.surprisal ? runSurprisal : runPlain;
  let queue: Promise<unknown> = Promise.resolve();
  const run: Runner = (ids) => {
    const next = queue.then(() => runOnce(ids));
    queue = next.catch(() => {});
    return next;
  };
  await run(new Int32Array([0, 1, 2, 3])); // warm-up
  status = { ...status, state: "ready", progress: 1, text: "ready", model: info.model, version: info.version };
  return { run, tokenizer, info, dispose: () => tvm.dispose() };
}

/** The engine for these weights, loading them if needed. After a failed load, `retry` loads again (a scoring
 * request); without it (the popup's status polls) the failure stands, so it can be shown rather than restarted.
 * A failure that won't change until Chrome restarts (no WebGPU, no usable GPU, no 16-bit floats) is never retried:
 * on such a computer every visible post would otherwise recompile the engine every few seconds. */
function engine(modelUrl: string, retry = true): Promise<Engine> {
  const url = resolveUrl(modelUrl);
  if (loaded?.url !== url || (retry && status.state === "error" && !unsupported(status.error))) {
    loaded = { url, engine: load(url) };
    loaded.engine.catch((e) => {
      status = { ...status, state: "error", error: String(e?.message ?? e), text: "failed to load" };
    });
  }
  return loaded.engine;
}

/** Lets the model go, freeing GPU memory: what closing the offscreen document does in Chrome. The next request
 * loads it again. */
export async function unloadEngine(): Promise<void> {
  const was = loaded;
  loaded = null;
  status = { state: "idle", progress: 0, text: "not loaded" };
  if (was) (await was.engine.catch(() => null))?.dispose();
}

/** Answers one request from the background: EngineStatus for "status", ScoreResponse | RawResponse otherwise.
 * Scoring failures come back as {error}, not as a rejection, so they cross a message channel intact. */
export async function handleEngine(msg: ToOffscreen): Promise<unknown> {
  if (msg.type === "status") {
    if (msg.load) engine(msg.modelUrl, false).catch(() => {});
    return status;
  }
  try {
    return msg.type === "score" ? await score(msg) : await raw(msg);
  } catch (e) {
    return { error: String((e as Error)?.message ?? e) };
  }
}

async function score(msg: Extract<ToOffscreen, { type: "score" }>): Promise<ScoreResponse> {
  const { run, tokenizer, info } = await engine(msg.modelUrl);
  const results = [];
  for (const it of msg.items) results.push(await scoreText(it.id, it.text, tokenizer, run, info));
  return { results, model: info.model, version: info.version, backend: "browser" };
}

async function raw(msg: Extract<ToOffscreen, { type: "raw" }>): Promise<RawResponse> {
  const { run, tokenizer, info } = await engine(msg.modelUrl);
  const results: RawResult[] = [];
  for (const it of msg.items) {
    const t = performance.now();
    const r = await runText(it.text, tokenizer, run, msg.words);
    const out: RawResult = { id: it.id, windows: r.windows, n_tok: r.offsets.length, sha256: await sha256(r.text), ms: performance.now() - t };
    if (msg.tokens) {
      const cp = codePoints(r.text);
      out.probs = Array.from(r.tokProbs);
      out.start = r.offsets.map(([a]) => cp[a]);
      out.end = r.offsets.map(([, b]) => cp[b]);
    }
    results.push(out);
  }
  return { results, model: info.model, version: info.version, threshold: info.threshold, adapter: status.adapter };
}

/** For each UTF-16 index of `text` (and its length), the code-point index: Python's string offsets. */
function codePoints(text: string): Int32Array {
  const out = new Int32Array(text.length + 1);
  let k = 0;
  for (let i = 0; i < text.length; i++) {
    out[i] = k;
    const c = text.charCodeAt(i);
    if (!(c >= 0xd800 && c <= 0xdbff && i + 1 < text.length)) k++;
  }
  out[text.length] = k;
  return out;
}

async function sha256(text: string): Promise<string> {
  const d = new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text)));
  return Array.from(d, (b) => b.toString(16).padStart(2, "0")).join("");
}
