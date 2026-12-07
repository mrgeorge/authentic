// The surprisal channel's inputs (v1-g onwards, `surprisal` in a run's config): a port of the part of
// `surprisal_features` in src/authentic/model/train.py that follows the base model's pass. The compiled model's
// `vocab_stats` gives, at each position t of a window, the frozen base model's log-sum-exp over the vocabulary,
// the logit of token t+1, and the mean logit under its own softmax (sum of p * logit). From those:
// - per token (n x 6): surprisal and entropy, and each one's mean over centred 16- and 64-token windows;
// - per window (6): mean and spread of surprisal, entropy and their difference.
// All divided by FEATURE_SCALE. Token 0 has no prediction: its features are zero and it is left out of the stats.
// test/engine.test.ts checks this against the Python code on synthetic inputs (scripts/make_parity.py).

export const SURPRISAL_FEATURES = 6;
export const DOC_STATS = 6;
export const FEATURE_SCALE = 5; // train.FEATURE_SCALE

/** train.moving_mean for one row: the mean of `v` over valid positions in [t - w/2, t + w - w/2). */
export function movingMean(v: Float64Array, valid: Uint8Array, width: number): Float64Array {
  const n = v.length;
  const c = new Float64Array(n + 1);
  const k = new Float64Array(n + 1);
  for (let t = 0; t < n; t++) {
    c[t + 1] = c[t] + (valid[t] ? v[t] : 0);
    k[t + 1] = k[t] + valid[t];
  }
  const out = new Float64Array(n);
  const lo = Math.floor(width / 2);
  const hi = width - lo;
  for (let t = 0; t < n; t++) {
    const a = Math.min(Math.max(t - lo, 0), n);
    const b = Math.min(Math.max(t + hi, 0), n);
    out[t] = (c[b] - c[a]) / Math.max(k[b] - k[a], 1);
  }
  return out;
}

/**
 * `stats`: (n - 1) x 3, row t = [log-sum-exp, logit of ids[t + 1], sum of p * logit] at position t.
 * Returns the token features (n x 6, row-major) and the window's stats (6), as the score_top function takes them.
 */
export function surprisalFeatures(stats: ArrayLike<number>, n: number, scale = FEATURE_SCALE): { tok: Float32Array; doc: Float32Array } {
  if (stats.length !== Math.max(n - 1, 0) * 3) throw new Error(`surprisal stats: ${stats.length} values for ${n} tokens`);
  const s = new Float64Array(n);
  const e = new Float64Array(n);
  const valid = new Uint8Array(n);
  for (let t = 1; t < n; t++) {
    const lse = stats[(t - 1) * 3];
    s[t] = (lse - stats[(t - 1) * 3 + 1]) / scale; // surprisal of token t
    e[t] = (lse - stats[(t - 1) * 3 + 2]) / scale; // entropy of the prediction for token t
    valid[t] = 1;
  }
  const cols = [s, e, movingMean(s, valid, 16), movingMean(e, valid, 16), movingMean(s, valid, 64), movingMean(e, valid, 64)];
  const tok = new Float32Array(n * SURPRISAL_FEATURES);
  for (let t = 1; t < n; t++) for (let j = 0; j < SURPRISAL_FEATURES; j++) tok[t * SURPRISAL_FEATURES + j] = cols[j][t];

  const count = Math.max(n - 1, 1);
  const meanStd = (f: (t: number) => number): [number, number] => {
    let m = 0;
    for (let t = 1; t < n; t++) m += f(t);
    m /= count;
    let v = 0;
    for (let t = 1; t < n; t++) v += (f(t) - m) ** 2;
    return [m, Math.sqrt(v / count)];
  };
  const doc = Float32Array.from([
    ...meanStd((t) => s[t]),
    ...meanStd((t) => e[t]),
    ...meanStd((t) => s[t] - e[t]),
  ]);
  return { tok, doc };
}
