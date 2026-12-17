// Every user-facing description of a result. Guardrail: "reads as", never "written by"; always show
// uncertainty; a badge is a signal to read more closely, not proof.

import type { ScoreResult, Span, SpanClass, Strength, Verdict } from "./types";

/** The badge's tone: AI-generated and mixed share the AI color, and the chip's words tell them apart ("Reads
 * as AI", "Reads as part AI"), as the card's title does. One label for both made a mixed text's chip claim more
 * than its card. A score between the bands is "unclear", in its own neutral tone. Short text gets a muted state. */
export type Tone = "ai" | "human" | "unsure" | "idle";

export const CHIP_LABEL: Record<Verdict, string> = {
  ai: "Reads as AI",
  mixed: "Reads as part AI",
  unsure: "Unclear",
  human: "Reads as human",
  not_enough_signal: "Too short to tell",
};

export function tone(v: Verdict): Tone {
  return v === "ai" || v === "mixed" ? "ai" : v === "human" ? "human" : v === "unsure" ? "unsure" : "idle";
}

export const VERDICT_LABEL: Record<Verdict, string> = {
  ai: "Reads as AI-generated",
  mixed: "Reads as part AI, part human",
  unsure: "Unclear: between AI and human",
  human: "Reads as human-written",
  not_enough_signal: "Too short to tell",
};

/** Labels for "no verdict": too short, or a score between the bands. They don't say "reads as". */
export const NO_VERDICT: Verdict[] = ["unsure", "not_enough_signal"];

export const STRENGTH_LABEL: Record<Strength, string> = {
  weak: "weak signal",
  moderate: "moderate signal",
  strong: "strong signal",
};

export const STRENGTH_BARS: Record<Strength, number> = { weak: 1, moderate: 2, strong: 3 };

export const CLASS_LABEL: Record<SpanClass, string> = {
  ai_generated: "Reads as AI-generated",
  ai_assisted: "Reads as AI-assisted (edited or polished)",
  human: "Reads as human-written",
};

/** Legend rows under the card's mix bar (its heading says "Where it reads as AI"). */
export const LEGEND_LABEL: Record<SpanClass, string> = {
  ai_generated: "AI-generated",
  ai_assisted: "AI-assisted (edited)",
  human: "Human (unmarked)",
};

export const NOT_PROOF = "A signal to read more closely, not proof.";

export function badgeLabel(r: ScoreResult): string {
  return CHIP_LABEL[r.verdict];
}

/** A waiting chip while the in-browser model loads (progress 0-1). */
export const LOADING_LABEL = "Loading model";
/** The chip while the first load downloads the model (the Firefox and Edge builds, src/engine/weights.ts). */
export const DOWNLOADING_LABEL = "Downloading model";
/** About how much the first load downloads: the weights in src/engine/webgpu-weights.json (a test checks it). */
export const DOWNLOAD_SIZE = "1.1 GB";
export function loadingTitle(progress: number, download = false): string {
  if (download) {
    return `Downloading the model: ${Math.floor(progress * 100)}%. Only the first load downloads it (about ${DOWNLOAD_SIZE}); after that it loads from the browser's cache.`;
  }
  return `Loading the model onto your GPU: ${Math.floor(progress * 100)}%. It loads once, then stays loaded while the browser is open.`;
}

/** The popup's line while the first load downloads the model: how much of it has come. */
export function downloadText(done: number, total: number): string {
  const mb = (n: number) => Math.round(n / 1e6).toLocaleString("en");
  return `Downloading the model from huggingface.co: ${mb(done)} of ${mb(total)} MB. Only the first load downloads it; after that it loads from the browser's cache.`;
}

/** The load's status while the weights go onto the GPU (src/engine/load.ts). */
export function loadingText(done: number, total: number): string {
  const mb = (n: number) => Math.round(n / 1e6).toLocaleString("en");
  return `Loading the model onto the GPU: ${mb(done)} of ${mb(total)} MB`;
}

const DOWNLOAD_FAILED = "the model's download from huggingface.co failed";
/** Why the download failed (src/engine/weights.ts). */
export function downloadFailed(detail: string): string {
  return `${DOWNLOAD_FAILED}: ${detail}`;
}
export function isDownloadFailure(error: string | undefined): boolean {
  return !!error?.startsWith(DOWNLOAD_FAILED);
}

export const SHORT_TITLE = "Under 75 words: too little text to tell. Nothing was sent to the scorer.";

/** Hover text and the first line of the card: verdict plus uncertainty. */
export function badgeTitle(r: ScoreResult): string {
  if (r.verdict === "not_enough_signal") return `Too short to tell (under 75 words). ${NOT_PROOF}`;
  if (r.verdict === "unsure") return `Unclear: the score falls between the ranges that read as AI and as human. ${NOT_PROOF}`;
  return `${VERDICT_LABEL[r.verdict]}, ${STRENGTH_LABEL[r.strength ?? "weak"]}. ${NOT_PROOF}`;
}

const pct = (x: number) => `${Math.round(x * 100)}%`;

/** "100–149 words", "250 words or more": the length bucket whose bands applied. */
export function bucketWords(r: ScoreResult): string {
  const { bucket_min_words: a, bucket_max_words: b } = r.operating_point;
  if (a == null) return "";
  return b == null ? `${a} words or more` : `${a}–${b} words`;
}

/** A score as the card shows it: a percentage when calibrated (it reads as a probability then), else 0–1. */
export function scoreText(x: number, calibrated: boolean): string {
  if (!calibrated) return x.toFixed(2);
  return x >= 0.995 ? ">99%" : x < 0.005 ? "<1%" : `${Math.round(x * 100)}%`;
}

export interface ScaleRange {
  tone: Tone;
  label: string;
  from: number;
  to: number;
}

/** The card's score scale: 0 to 1 split into the ranges that read as human, unclear and AI for this text's
 * length bucket (or, without a human band, below and above the one threshold), and where this score falls. */
export function scoreScale(r: ScoreResult): { ranges: ScaleRange[]; at: number; text: string } | null {
  if (r.p_ai == null) return null;
  const op = r.operating_point;
  const ranges: ScaleRange[] =
    op.human_below == null
      ? [
          { tone: "idle", label: "Not flagged", from: 0, to: op.threshold },
          { tone: "ai", label: "AI", from: op.threshold, to: 1 },
        ]
      : [
          { tone: "human", label: "Human", from: 0, to: op.human_below },
          { tone: "unsure", label: "Unclear", from: op.human_below, to: op.threshold },
          { tone: "ai", label: "AI", from: op.threshold, to: 1 },
        ];
  return { ranges, at: Math.min(1, Math.max(0, r.p_ai)), text: scoreText(r.p_ai, op.calibrated) };
}

/** What the scale means, for the card's info tip: the length bucket, what a calibrated score is, each range's
 * error rate on validation texts, and what sets the strength. */
export function calibrationLines(r: ScoreResult): string[] {
  if (r.p_ai == null) return [];
  const op = r.operating_point;
  const s = (x: number) => scoreText(x, op.calibrated);
  const words = bucketWords(r);
  const lines: string[] = [];
  if (op.calibrated) {
    lines.push(
      `Calibrated for texts of ${words || "this length"}: a score is about the share of validation texts with ` +
        "that score that were AI-written.",
    );
  } else {
    lines.push(
      `Scores are not calibrated yet, so read them as a ranking, not a probability${words ? ` (texts of ${words})` : ""}.`,
    );
  }
  if (op.human_below == null) {
    lines.push(`Above ${s(op.threshold)} reads as AI: about ${pct(op.fpr)} of human-written validation texts score that high.`);
  } else {
    lines.push(
      `Above ${s(op.threshold)} reads as AI: at most about ${pct(op.fpr)} of human-written validation texts score that high.`,
      `Below ${s(op.human_below)} reads as human: about ${pct(op.fnr ?? 0.05)} of AI-written validation texts score that low.`,
      "In between is unclear.",
    );
  }
  if (r.strength) lines.push("How far past the line a score lands sets the signal's strength: weak, moderate or strong.");
  return lines;
}

/** The info tip beside "Where it reads as AI": the passages carry more uncertainty than the label. */
export const SPANS_TIP =
  "Passage highlights carry more uncertainty than the document label: use them as " +
  "pointers to where to look, not findings about each sentence.";

/** The caveat for "reads as human": the miss rate is higher on AI text unlike what the detector was trained on
 * (10–12% on one test set's AI from other tools, against about 5% on validation). */
export const MISS_LINE =
  "The detector misses some AI-written text, more often from tools it wasn't trained on: about 1 in 10 in one test.";

export function caveatLine(r: ScoreResult): string {
  return r.verdict === "human" ? MISS_LINE : "";
}

/** The card's line, in place of the mix bar, when the text reads as AI but the token head marked no passage as
 * AI (the document head and the token head are separate, so they can disagree). A bar
 * at 100% human would contradict the label above it. */
export const NO_AI_PASSAGES = "No passage stands out as AI: the label comes from the text as a whole.";

export function noAiPassages(r: ScoreResult): boolean {
  return (r.verdict === "ai" || r.verdict === "mixed") && !r.spans.some((s) => s.cls !== "human");
}

export function involvementLine(r: ScoreResult): string {
  if (r.involvement == null || r.verdict === "human" || r.verdict === "unsure") return "";
  return `The document-level estimate of AI's share of the writing is about ${Math.round(r.involvement * 10) * 10}%.`;
}

/** Share of the text's words in each span class (whitespace-separated words, as the server counts them). */
export function spanMix(text: string, spans: Span[]): Record<SpanClass, number> {
  const words: Record<SpanClass, number> = { ai_generated: 0, ai_assisted: 0, human: 0 };
  for (const s of spans) words[s.cls] += text.slice(s.start, s.end).split(/\s+/).filter(Boolean).length;
  const total = words.ai_generated + words.ai_assisted + words.human;
  if (!total) return words;
  return {
    ai_generated: words.ai_generated / total,
    ai_assisted: words.ai_assisted / total,
    human: words.human / total,
  };
}

/** Whole percentages that add up to 100 (largest remainder), for the mix legend. */
export function percentages(mix: Record<SpanClass, number>): Record<SpanClass, number> {
  const keys = Object.keys(mix) as SpanClass[];
  const total = keys.reduce((a, k) => a + mix[k], 0);
  if (!total) return { ai_generated: 0, ai_assisted: 0, human: 0 };
  const raw = keys.map((k) => (mix[k] / total) * 100);
  const out = raw.map(Math.floor);
  const order = raw.map((v, i) => [v - Math.floor(v), i] as const).sort((a, b) => b[0] - a[0]);
  for (let i = 0; i < 100 - out.reduce((a, b) => a + b, 0); i++) out[order[i][1]]++;
  return Object.fromEntries(keys.map((k, i) => [k, out[i]])) as Record<SpanClass, number>;
}

/** Why the in-browser model can't run on this computer. These don't change until the browser restarts, so the engine
 * doesn't retry them, and the badge doesn't promise a retry. */
export const UNSUPPORTED = {
  noWebGPU: "WebGPU is not available in this browser",
  noGPU: "WebGPU found no usable GPU in this browser",
  noF16: "this GPU doesn't support 16-bit floats in WebGPU (shader-f16)",
} as const;

export function unsupported(error: string | undefined): boolean {
  return Object.values(UNSUPPORTED).some((m) => m === error);
}

/** The popup's line when the in-browser model fails to start: the reason, then what the model needs. The wording
 * names no browser, so one text serves every build. On Linux, Chromium browsers (Chrome, Edge) are still turning
 * WebGPU on one kind of GPU at a time, so say where to check; Firefox has it off there
 * (ChromeOS and Android report "Linux" too, and are left out). */
export function engineFailure(error: string | undefined, userAgent: string): string {
  const reason = error ? `${error[0].toUpperCase()}${error.slice(1)}.` : "The model didn't start.";
  // the engine loads again with the next text to score, keeping the files it has already downloaded
  if (isDownloadFailure(error)) return `${reason} It tries again with the next post to label.`;
  const needs =
    error === UNSUPPORTED.noF16
      ? "The model needs it."
      : "The model needs a browser with WebGPU and a GPU that supports 16-bit floats in WebGPU.";
  const linux = /Linux/.test(userAgent) && !/CrOS|Android/.test(userAgent);
  const where = !linux
    ? ""
    : __FIREFOX__
      ? " On Linux, this browser doesn't turn WebGPU on yet."
      : " On Linux, WebGPU is still being turned on GPU by GPU: chrome://gpu (edge://gpu in Edge) shows whether yours has it.";
  return `${reason} ${needs}${where}`;
}
