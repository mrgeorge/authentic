// The v1 scoring pipeline around a model runner, mirroring `V1Backend` + `Scorer` (src/authentic/server/backends.py):
// canon-3 -> tokens -> 512-token windows every 384 -> P(AI) the highest window's, involvement the windows' mean,
// token-head softmax averaged over the windows holding each token -> spans in raw-text offsets.
// The runner is whatever executes the compiled model (WebGPU in the offscreen document; a fake in tests).

import type { OperatingPoint, ScoreResult } from "../shared/types";
import { canonical3 } from "./canon2";
import { enoughSignal, mapTokenSpans, MIXED_INVOLVEMENT, nWords, round4, strength, verdict, windows, type Range } from "./spans";
import type { QwenTokenizer } from "./tokenizer";

export interface ModelOutput {
  doc: ArrayLike<number>; // [2] logits: P(AI), involvement
  tok: ArrayLike<number>; // [n x 3] logits, row-major
}

/** Runs the model on one window of token ids. */
export type Runner = (ids: Int32Array) => Promise<ModelOutput>;

export interface EngineInfo {
  model: string;
  version: string;
  threshold: number | null; // P(AI) threshold at 1% FPR, set on the max-over-windows scores of this build
  fpr: number;
  bands: Bands | null; // when present, verdicts come from these instead of `threshold`
  surprisal: boolean; // runs with the surprisal channel take two passes per window (engine/surprisal.ts)
  featureScale: number;
  poolMask: boolean; // the model takes a pooling mask, so windows are padded to a few fixed lengths (engine/pad.ts)
}

/** `authentic-model.json` in a build's weights folder (tools/mlc/make_source_lora.py; v1-f builds have none). */
export interface AuthenticModel {
  run: string;
  normalize: string;
  surprisal: boolean;
  feature_scale?: number;
  pool_mask?: boolean; // score/score_top take a pooling bias (tools/mlc/patch_heads.py)
  threshold?: number; // written by tools/mlc/check_v1j.py once refit on this build's validation scores
  fpr?: number;
  calibration?: CalibrationFile; // a copy of runs/models/<run>/calibration-browser.json (fit_calibration)
}

/** Per length bucket, a temperature for P(AI) and conformal bands on the scaled score (fit_calibration). */
export interface CalibrationFile {
  alpha_human: number; // at most this share of validation humans land in "likely AI"
  alpha_ai: number; // at most this share of validation AI texts land in "likely human"
  aggregation?: Record<string, string>;
  buckets: { min_words: number; temperature: number; ai_above: number; human_below: number }[];
}

export interface Bucket {
  min_words: number;
  max_words: number | null; // the next bucket's min_words - 1; null for the last
  temperature: number;
  ai_above: number;
  human_below: number;
}

export interface Bands {
  alpha_human: number;
  alpha_ai: number;
  buckets: Bucket[]; // ascending min_words
}

// The bands hold only for scores aggregated as they were fitted: from 250 words the max over these windows
// (runText's), one window below. Mirrors calibration.load in src/authentic/server/calibration.py.
const WINDOWED_FROM = "250";
const AGGREGATION = "max over 512-token windows, stride 384";

/** A build's calibration, checked as the server checks its own. */
export function readBands(c: CalibrationFile, run: string): Bands {
  const agg = c.aggregation?.[WINDOWED_FROM];
  if (agg !== AGGREGATION) throw new Error(`${run}: bands fitted on ${JSON.stringify(c.aggregation)}, but this engine scores ${WINDOWED_FROM}+ word texts as the ${AGGREGATION}`);
  const rows = [...c.buckets].sort((a, b) => a.min_words - b.min_words);
  if (!rows.length) throw new Error(`${run}: calibration has no buckets`);
  const buckets = rows.map((r, i) => {
    const { temperature: t, ai_above: hi, human_below: lo } = r;
    if (!(t > 0 && Number.isFinite(hi) && Number.isFinite(lo) && 0 < lo && lo <= hi && hi < 1)) {
      throw new Error(`${run}: bucket ${r.min_words} has unusable bands`);
    }
    return { min_words: r.min_words, max_words: i + 1 < rows.length ? rows[i + 1].min_words - 1 : null, temperature: t, ai_above: hi, human_below: lo };
  });
  return { alpha_human: c.alpha_human, alpha_ai: c.alpha_ai, buckets };
}

/** The bucket with the largest min_words at or below `n` words; none under the smallest. */
export function bucketFor(b: Bands, n: number): Bucket | null {
  let k: Bucket | null = null;
  for (const x of b.buckets) if (x.min_words <= n) k = x;
  return k;
}

/** authentic.model.calibration.apply_temperature: sigmoid(logit(p) / t), logit clipped at 1e-7. */
export function scaleP(p: number, t: number): number {
  const q = Math.min(Math.max(p, 1e-7), 1 - 1e-7);
  return 1 / (1 + Math.exp(-(Math.log(q) - Math.log1p(-q)) / t));
}

/** Bands.decide: above ai_above "ai", below human_below "human", else "unsure" (on the scaled score). */
export function band(k: Bucket, scaled: number): "ai" | "human" | "unsure" {
  if (scaled > k.ai_above) return "ai";
  return scaled < k.human_below ? "human" : "unsure";
}

// v1-f compiled with MLC (q4f16_1, WebGPU): threshold refit on full validation.
export const V1F_WEBGPU: EngineInfo = {
  model: "authentic-v1-f",
  version: "v1-f/canon3/windowed-max/mlc-q4f16_1-webgpu",
  threshold: 0.67118,
  fpr: 0.01,
  bands: null,
  surprisal: false,
  featureScale: 5,
  poolMask: false,
};

/** What a build's weights folder says about itself; v1-f's builds predate the file. `pad` forces fixed-length windows
 * (the Safari build, whose wasm build.mjs checks for the pooling bias) whatever the file says. */
export function engineInfo(m: AuthenticModel | null, pad = __PAD__): EngineInfo {
  if (!m) return V1F_WEBGPU;
  if (m.normalize !== "canon-3") throw new Error(`${m.run} reads ${m.normalize}; this engine implements canon-3`);
  return {
    model: `authentic-${m.run}`,
    version: `${m.run}/canon3/windowed-max/mlc-q4f16_1-webgpu`,
    threshold: m.threshold ?? null,
    fpr: m.fpr ?? 0.01,
    bands: m.calibration ? readBands(m.calibration, m.run) : null,
    surprisal: !!m.surprisal,
    featureScale: m.feature_scale ?? 5,
    poolMask: pad || !!m.pool_mask,
  };
}

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

export interface RawScores {
  p_ai: number;
  involvement: number;
  windows: { p: number; inv: number }[]; // per window, in order: the first is the first 512 tokens
  text: string; // the canonical text the tokens index
  tokProbs: Float64Array; // n_tok x 3
  offsets: Range[];
}

/** Python's `" ".join(text.split(" ")[:n])` (train.first_words). */
export const firstWords = (text: string, n: number) => text.split(" ").slice(0, n).join(" ");

/** Model scores for raw text that has enough words; `words` cuts the canonical text to its first words first. */
export async function runText(raw: string, tok: QwenTokenizer, run: Runner, words?: number): Promise<RawScores> {
  const text = words ? firstWords(canonical3(raw), words) : canonical3(raw);
  const { ids, offsets } = tok.encode(text);
  const n = ids.length;
  const sum = new Float64Array(n * 3);
  const count = new Float64Array(n);
  let p = -Infinity;
  let inv = 0;
  const ws = n ? windows(n) : [];
  const perWindow: RawScores["windows"] = [];
  for (const [s, e] of ws) {
    const out = await run(Int32Array.from(ids.slice(s, e)));
    const w = { p: sigmoid(out.doc[0]), inv: sigmoid(out.doc[1]) };
    perWindow.push(w);
    p = Math.max(p, w.p);
    inv += w.inv;
    for (let t = 0; t < e - s; t++) {
      const l0 = out.tok[t * 3];
      const l1 = out.tok[t * 3 + 1];
      const l2 = out.tok[t * 3 + 2];
      const m = Math.max(l0, l1, l2);
      const e0 = Math.exp(l0 - m);
      const e1 = Math.exp(l1 - m);
      const e2 = Math.exp(l2 - m);
      const z = e0 + e1 + e2;
      const k = (s + t) * 3;
      sum[k] += e0 / z;
      sum[k + 1] += e1 / z;
      sum[k + 2] += e2 / z;
      count[s + t]++;
    }
  }
  for (let t = 0; t < n; t++) for (let c = 0; c < 3; c++) sum[t * 3 + c] /= count[t];
  return { p_ai: ws.length ? p : 0, involvement: ws.length ? inv / ws.length : 0, windows: perWindow, text, tokProbs: sum, offsets };
}

export function operatingPoint(info: EngineInfo & { threshold: number }): OperatingPoint {
  // a build without bands (v1-f): one threshold, refit on this build's own scores, no `unsure`
  return { threshold: info.threshold, fpr: info.fpr, human_below: null, fnr: null, temperature: null, bucket_min_words: null, bucket_max_words: null, aggregation: "max", calibrated: false };
}

/** The server's `_band_point`: what a verdict in bucket `k` was decided against. */
export function bandPoint(b: Bands, k: Bucket): OperatingPoint {
  return {
    threshold: k.ai_above,
    fpr: b.alpha_human,
    human_below: k.human_below,
    fnr: b.alpha_ai,
    temperature: k.temperature,
    bucket_min_words: k.min_words,
    bucket_max_words: k.max_words,
    aggregation: "max",
    calibrated: true,
  };
}

/** One /score result, computed in the browser: the build's bands when it has them (as the server's `Scorer`),
 * else its single threshold. */
export async function scoreText(id: string, raw: string, tok: QwenTokenizer, run: Runner, engine: EngineInfo): Promise<ScoreResult> {
  const { threshold, bands } = engine;
  if (threshold === null && !bands) throw new Error(`${engine.model}: this build has no threshold yet (tools/mlc/check_v1j.sh fits it)`);
  const n = nWords(raw);
  const k = bands ? bucketFor(bands, n) : null;
  const plain = bands ? bandPoint(bands, bands.buckets[0]) : operatingPoint({ ...engine, threshold: threshold! });
  const common = { id, n_words: n, model: engine.model, version: engine.version };
  if (!enoughSignal(n) || (bands && !k)) {
    return { ...common, operating_point: plain, verdict: "not_enough_signal", strength: null, p_ai: null, involvement: null, spans: [] };
  }
  const r = await runText(raw, tok, run);
  const inv = round4(r.involvement);
  const spans = mapTokenSpans(raw, r.tokProbs, r.offsets);
  if (!bands || !k) {
    const p = round4(r.p_ai);
    return { ...common, operating_point: plain, verdict: verdict(p, inv, threshold!), strength: strength(p, threshold!), p_ai: p, involvement: inv, spans };
  }
  const p = round4(scaleP(r.p_ai, k.temperature)); // P(AI) scaled unrounded, as the server does
  const b = band(k, p);
  return {
    ...common,
    operating_point: bandPoint(bands, k),
    verdict: b === "ai" ? (inv >= MIXED_INVOLVEMENT ? "ai" : "mixed") : b,
    strength: b === "unsure" ? null : strength(p, b === "ai" ? k.ai_above : k.human_below),
    p_ai: p,
    involvement: inv,
    spans,
  };
}
