// The /score response format (mirrors src/authentic/server/schema.py) and the extension's internal messages.

export type Verdict = "ai" | "mixed" | "unsure" | "human" | "not_enough_signal";
export type SpanClass = "human" | "ai_assisted" | "ai_generated";
export type Strength = "weak" | "moderate" | "strong";

export interface Span {
  start: number; // [start, end) character offsets into the text as sent
  end: number;
  cls: SpanClass;
  confidence: number;
}

/** What the verdict was decided against. With bands (the server's calibrated v1 backend, a browser build that
 * has them, and the stub's made-up ones): "likely AI" above `threshold`, "likely human" below `human_below`,
 * `unsure` between, per length bucket. Without (v1-f in the browser): one threshold, no `unsure`. */
export interface OperatingPoint {
  threshold: number;
  fpr: number; // at most this share of validation humans score above `threshold`
  human_below?: number | null;
  fnr?: number | null; // at most this share of validation AI texts score below `human_below`
  temperature?: number | null; // p_ai as sent is sigmoid(logit(raw) / temperature)
  bucket_min_words?: number | null;
  bucket_max_words?: number | null; // null: no upper end
  aggregation: "max" | "first512" | null; // how window scores became P(AI) when the threshold was set
  calibrated: boolean; // p_ai reads as a probability within its bucket
}

export interface ScoreResult {
  id: string;
  verdict: Verdict;
  strength: Strength | null;
  p_ai: number | null;
  involvement: number | null;
  operating_point: OperatingPoint;
  spans: Span[];
  n_words: number;
  model: string;
  version: string;
}

export type Backend = "stub" | "v1" | "browser";

export interface ScoreResponse {
  results: ScoreResult[];
  model: string;
  version: string;
  backend: Backend;
}

export interface Health {
  status: "ok";
  backend: Backend;
  model: string;
  version: string;
  min_words: number;
  max_items: number;
  max_chars: number;
}

/** Content script -> background, over a long-lived port. */
export type ToBackground =
  | { type: "want"; hash: string; text: string; priority: Priority }
  | { type: "priority"; hash: string; priority: Priority }
  | { type: "drop"; hash: string }
  // a text was read: scored, or too short to score (src/shared/activity.ts); counts only, never the text
  | { type: "seen"; hash: string; site: string; words: number; verdict: Verdict };

/** Background -> content script. */
export type ToContent =
  | { type: "result"; hash: string; result: ScoreResult }
  | { type: "error"; hash: string; error: string }
  // the in-browser model is loading (progress 0-1), or no longer is (null): waiting chips show it
  | { type: "loading"; progress: number | null; download?: boolean };

/** 0: in the viewport, 1: near it (scored after everything in view). */
export type Priority = 0 | 1;

/** One-off requests (popup -> background). */
export type Request = { type: "health" } | { type: "stats" };

/** The in-browser engine's state, as the offscreen document reports it. */
export interface EngineStatus {
  state: "idle" | "loading" | "ready" | "error";
  progress: number; // 0..1 while loading
  text: string;
  error?: string;
  adapter?: string; // the WebGPU adapter, e.g. "apple metal-3"
  model?: string; // once ready: the engine's model and version (EngineInfo)
  version?: string;
  modelUrl?: string;
  download?: boolean; // the first load is downloading the weights (the Firefox and Edge builds, src/engine/weights.ts)
}

/** Background -> offscreen document (the in-browser engine). Replies: ScoreResponse | {error}, EngineStatus. */
export type ToOffscreen =
  | { target: "offscreen"; type: "score"; modelUrl: string; items: { id: string; text: string }[] }
  | { target: "offscreen"; type: "status"; modelUrl: string; load: boolean }
  // the engine's raw outputs, for checking a build against MLX (tools/mlc/check_v1j.sh); nothing in the extension sends it
  | { target: "offscreen"; type: "raw"; modelUrl: string; items: { id: string; text: string }[]; words?: number; tokens?: boolean };

/** One text's raw engine outputs. `start`/`end` are token offsets in code points of the canonical text (as Python
 * counts), `probs` the token head's softmax averaged over windows (n_tok x 3), both only when asked for. */
export interface RawResult {
  id: string;
  windows: { p: number; inv: number }[];
  n_tok: number;
  sha256: string; // of the canonical text, to match Python's normalizer
  ms: number;
  probs?: number[];
  start?: number[];
  end?: number[];
}

export interface RawResponse {
  results: RawResult[];
  model: string;
  version: string;
  threshold: number | null;
  adapter?: string;
}
