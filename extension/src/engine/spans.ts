// Token-head output -> spans in raw-text offsets, and the verdict rules: ports of `map_token_spans` /
// `raw_word_probs` (src/authentic/server/backends.py), `align_words` / `_tokens_to_words`
// (src/authentic/eval/spans.py) and src/authentic/server/verdict.py, which are the reference.
// test/engine.test.ts checks them against Python on synthetic fixtures. Offsets are UTF-16 (JS string indices).

import type { Span, SpanClass, Strength, Verdict } from "../shared/types";
import { canonical3, pySplit, PY_WS } from "./canon2";

export const CLASSES: SpanClass[] = ["human", "ai_assisted", "ai_generated"];
export const MIN_WORDS = 75; // src/authentic/server/schema.py
export const MIXED_INVOLVEMENT = 0.5;
export const MIN_RUN = 8; // verdict.MIN_RUN: runs shorter than this fold after the sentence vote
// verdict.SENTENCE_END: a sentence ends after a word ending in . ! or ? (closing quotes and brackets allowed)
const SENTENCE_END = /[.!?]["'\u201d\u2019)\]]*$/u;
const WORD = new RegExp(`[^${PY_WS}]+`, "gu");
const NON_WORD = /[^\p{L}\p{N}_]+/gu; // Python's \W

export type Range = [number, number];

export function wordOffsets(text: string): Range[] {
  return [...text.matchAll(WORD)].map((m) => [m.index, m.index + m[0].length]);
}

export const nWords = (text: string) => pySplit(text).length;
export const enoughSignal = (n: number) => n >= MIN_WORDS;

function logit(p: number): number {
  const q = Math.min(Math.max(p, 1e-6), 1 - 1e-6);
  return Math.log(q) - Math.log1p(-q);
}

export function strength(p: number, threshold: number): Strength {
  const d = Math.abs(logit(p) - logit(threshold));
  return d < 1 ? "weak" : d < 2.5 ? "moderate" : "strong";
}

export function verdict(p: number, inv: number, threshold: number, mixed = MIXED_INVOLVEMENT): Verdict {
  if (p <= threshold) return "human";
  return inv >= mixed ? "ai" : "mixed";
}

/** Python's round(x, 4) on the exact binary value (ties, which need x exactly representable, aside). */
export const round4 = (x: number) => Number(x.toFixed(4));

// ------------------------------------------------------------------------------------ difflib port

type Block = [number, number, number];
type Opcode = ["replace" | "delete" | "insert" | "equal", number, number, number, number];

/** difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes(). */
export function opcodes(a: string[], b: string[]): Opcode[] {
  const b2j = new Map<string, number[]>();
  b.forEach((x, j) => {
    const l = b2j.get(x);
    if (l) l.push(j);
    else b2j.set(x, [j]);
  });
  const longest = (alo: number, ahi: number, blo: number, bhi: number): Block => {
    let besti = alo;
    let bestj = blo;
    let bestsize = 0;
    let j2len = new Map<number, number>();
    for (let i = alo; i < ahi; i++) {
      const next = new Map<number, number>();
      for (const j of b2j.get(a[i]) ?? []) {
        if (j < blo) continue;
        if (j >= bhi) break;
        const k = (j2len.get(j - 1) ?? 0) + 1;
        next.set(j, k);
        if (k > bestsize) {
          besti = i - k + 1;
          bestj = j - k + 1;
          bestsize = k;
        }
      }
      j2len = next;
    }
    while (besti > alo && bestj > blo && a[besti - 1] === b[bestj - 1]) {
      besti--;
      bestj--;
      bestsize++;
    }
    while (besti + bestsize < ahi && bestj + bestsize < bhi && a[besti + bestsize] === b[bestj + bestsize]) bestsize++;
    return [besti, bestj, bestsize];
  };
  const queue: [number, number, number, number][] = [[0, a.length, 0, b.length]];
  const blocks: Block[] = [];
  while (queue.length) {
    const [alo, ahi, blo, bhi] = queue.pop()!;
    const [i, j, k] = longest(alo, ahi, blo, bhi);
    if (k) {
      blocks.push([i, j, k]);
      if (alo < i && blo < j) queue.push([alo, i, blo, j]);
      if (i + k < ahi && j + k < bhi) queue.push([i + k, ahi, j + k, bhi]);
    }
  }
  blocks.sort((x, y) => x[0] - y[0] || x[1] - y[1] || x[2] - y[2]);
  const merged: Block[] = [];
  let [i1, j1, k1] = [0, 0, 0];
  for (const [i2, j2, k2] of blocks) {
    if (i1 + k1 === i2 && j1 + k1 === j2) k1 += k2;
    else {
      if (k1) merged.push([i1, j1, k1]);
      [i1, j1, k1] = [i2, j2, k2];
    }
  }
  if (k1) merged.push([i1, j1, k1]);
  merged.push([a.length, b.length, 0]);
  const out: Opcode[] = [];
  let i = 0;
  let j = 0;
  for (const [ai, bj, size] of merged) {
    const tag = i < ai && j < bj ? "replace" : i < ai ? "delete" : j < bj ? "insert" : "";
    if (tag) out.push([tag, i, ai, j, bj]);
    i = ai + size;
    j = bj + size;
    if (size) out.push(["equal", ai, i, bj, j]);
  }
  return out;
}

// ------------------------------------------------------------------------------------ words and spans

const key = (w: string) => w.toLowerCase().replace(NON_WORD, "");

/** align_words: the normalized text, its word spans, and for each the index of the raw word it came from (-1: none). */
export function alignWords(raw: string, rawWords: Range[]): { text: string; words: Range[]; toRaw: Int32Array } {
  const text = canonical3(raw);
  const words = wordOffsets(text);
  const a = rawWords.map(([s, e]) => key(canonical3(raw.slice(s, e))));
  const b = words.map(([s, e]) => key(text.slice(s, e)));
  const toRaw = new Int32Array(words.length).fill(-1);
  for (const [op, i1, i2, j1, j2] of opcodes(a, b)) {
    for (let j = j1; j < j2; j++) {
      if (op === "equal") toRaw[j] = i1 + (j - j1);
      else if (op === "replace") toRaw[j] = i1 + Math.floor(((j - j1) * (i2 - i1)) / (j2 - j1));
      else if (op === "insert") toRaw[j] = Math.max(i1 - 1, 0);
    }
  }
  return { text, words, toRaw };
}

/** _tokens_to_words: each word gets the mean of the tokens overlapping it (NaN if none). */
export function tokensToWords(scores: ArrayLike<number>, offsets: Range[], words: Range[]): Float64Array {
  const out = new Float64Array(words.length).fill(NaN);
  let j = 0;
  words.forEach(([a, b], wi) => {
    while (j < offsets.length && offsets[j][1] <= a) j++;
    let sum = 0;
    let n = 0;
    for (let k = j; k < offsets.length && offsets[k][0] < b; k++) {
      if (!Number.isNaN(scores[k])) {
        sum += scores[k];
        n++;
      }
    }
    if (n) out[wi] = sum / n;
  });
  return out;
}

/** raw_word_probs: token class probabilities (n_tok x 3, row-major) -> per raw word (NaN rows: unscored). */
export function rawWordProbs(nRaw: number, normWords: Range[], toRaw: Int32Array, tokProbs: Float64Array, offsets: Range[]): Float64Array[] {
  const nTok = offsets.length;
  const canon = CLASSES.map((_, c) => {
    const col = new Float64Array(nTok);
    for (let t = 0; t < nTok; t++) col[t] = tokProbs[t * 3 + c];
    return tokensToWords(col, offsets, normWords);
  });
  const num = Array.from({ length: nRaw }, () => new Float64Array(3));
  const den = new Float64Array(nRaw);
  for (let w = 0; w < normWords.length; w++) {
    const r = toRaw[w];
    if (r < 0 || canon.some((col) => Number.isNaN(col[w]))) continue;
    for (let c = 0; c < 3; c++) num[r][c] += canon[c][w];
    den[r]++;
  }
  return num.map((row, r) => (den[r] > 0 ? row.map((v) => v / den[r]) : new Float64Array(3).fill(NaN)));
}

function runs(labels: number[]): [number, number, number][] {
  const out: [number, number, number][] = [];
  labels.forEach((lab, i) => {
    const last = out.at(-1);
    if (last && last[0] === lab) last[2] = i + 1;
    else out.push([lab, i, i + 1]);
  });
  return out;
}

/** sentence_ids: a sentence number per word; a new sentence starts after a word ending in . ! or ?, or across a line break. */
export function sentenceIds(text: string, words: Range[]): number[] {
  let cur = 0;
  return words.map(([a], i) => {
    if (i) {
      const [pa, pb] = words[i - 1];
      if (SENTENCE_END.test(text.slice(pa, pb)) || text.slice(pb, a).includes("\n")) cur++;
    }
    return cur;
  });
}

/** sentence_vote: each word gets its sentence's mean class probabilities (summed in word order). */
export function sentenceVote(probs: Float64Array[], ids: number[]): Float64Array[] {
  const n = ids.length ? ids[ids.length - 1] + 1 : 0;
  const sums = Array.from({ length: n }, () => new Float64Array(3));
  const counts = new Float64Array(n);
  ids.forEach((s, i) => {
    for (let c = 0; c < 3; c++) sums[s][c] += probs[i][c];
    counts[s]++;
  });
  const means = sums.map((row, s) => row.map((v) => v / counts[s]));
  return ids.map((s) => means[s]);
}

/** smooth: fold runs shorter than `minRun` words into their longer neighbour, shortest (then first) first. */
export function smooth(labels: number[], minRun: number): number[] {
  const out = [...labels];
  for (;;) {
    const rs = runs(out);
    const short = rs.filter((r) => r[2] - r[1] < minRun);
    if (rs.length < 2 || !short.length) return out;
    const pick = short.reduce((m, r) => (r[2] - r[1] < m[2] - m[1] || (r[2] - r[1] === m[2] - m[1] && r[1] < m[1]) ? r : m));
    const k = rs.indexOf(pick);
    const nb = [k - 1, k + 1].filter((j) => j >= 0 && j < rs.length).map((j) => rs[j]);
    const target = nb.reduce((m, r) => (r[2] - r[1] > m[2] - m[1] ? r : m))[0];
    out.fill(target, pick[1], pick[2]);
  }
}

/** spans_from_word_probs: unscored words take their nearest scored neighbour's probabilities; each sentence takes the
 * most likely class of its words' mean probabilities; runs shorter than `minRun` words fold into a neighbour. */
export function spansFromWordProbs(text: string, words: Range[], probs: Float64Array[], minRun = MIN_RUN): Span[] {
  const ok = probs.map((p) => !p.some(Number.isNaN));
  const idx = ok.flatMap((v, i) => (v ? [i] : []));
  if (!idx.length) return [];
  const filled = words.map((_, i) => {
    let best = idx[0];
    for (const j of idx) if (Math.abs(i - j) < Math.abs(i - best)) best = j;
    return probs[best];
  });
  const argmax = (p: Float64Array) => (p[1] > p[0] ? (p[2] > p[1] ? 2 : 1) : p[2] > p[0] ? 2 : 0);
  const labels = smooth(sentenceVote(filled, sentenceIds(text, words)).map(argmax), minRun);
  return runs(labels).map(([lab, a, b]) => {
    let s = 0;
    for (let i = a; i < b; i++) s += filled[i][lab];
    return { start: words[a][0], end: words[b - 1][1], cls: CLASSES[lab], confidence: round4(s / (b - a)) };
  });
}

/** map_token_spans: spans in raw-text offsets from token-head probabilities on canonical3(raw). */
export function mapTokenSpans(raw: string, tokProbs: Float64Array, offsets: Range[], minRun = MIN_RUN): Span[] {
  const rawWords = wordOffsets(raw);
  const { words, toRaw } = alignWords(raw, rawWords);
  return spansFromWordProbs(raw, rawWords, rawWordProbs(rawWords.length, words, toRaw, tokProbs, offsets), minRun);
}

/** train.windows: [start, end) token windows every `stride` tokens, the last one flush with the end. */
export function windows(n: number, size = 512, stride = 384): Range[] {
  if (n <= size) return [[0, n]];
  const out: Range[] = [];
  for (let s = 0; s < n - size; s += stride) out.push([s, s + size]);
  out.push([n - size, n]);
  return out;
}
