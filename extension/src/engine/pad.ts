// Fixed window lengths for the WebGPU engine. tvmjs runs the model with TVM's pooled allocator, which keeps each GPU
// buffer it frees for reuse by a later request of the same size, and never gives it back. Every distinct window
// length asks for its own sizes, so scoring posts of varying length kept adding buffers to the pool. Emptying the
// pool destroys them, and WebKit keeps a destroyed buffer's memory until the bind groups that used it are garbage
// collected, which pushed an extension page past WebKit's 4 GB limit within a few batches. With every window padded
// to one of a few lengths, the same buffers are reused from the second window of each length on, and none is
// destroyed. Padding costs Chrome about 20% in speed, so the published builds don't pad (README, "Fixed window
// lengths").
//
// The padding doesn't change any score. Training pads the same way (train.encode: right-padded with token 0), and
// the model is causal, so a real token's hidden state never sees the pads after it; the token head reads only
// the real rows. The document head's attention pooling would see them, so the compiled model takes a bias that
// takes the pad positions out of its softmax, as train.Detector masks them with -inf (tools/mlc/patch_heads.py,
// `pool_mask`). Only builds whose authentic-model.json sets pool_mask are padded.

/** Window lengths, in tokens. Multiples of 128, so a window is padded by at most 127 tokens: a post at the 75-word
 * minimum (about 100 tokens) runs as 128, and a 512-token window runs as itself. Each length holds its own set of
 * pooled buffers, so fewer lengths would use less memory and more padding; four is a middle ground. */
export const PAD_LENGTHS = [128, 256, 384, 512] as const;

/** train.encode's padding token. */
export const PAD_ID = 0;

/** The pooling bias at a pad position. exp() of it underflows to exactly 0 in float32, as -inf does in training,
 * without an infinity in the GPU's arithmetic. */
export const MASKED = -1e30;

/** The length a window of `n` tokens runs as. */
export function paddedLength(n: number): number {
  for (const len of PAD_LENGTHS) if (n <= len) return len;
  throw new Error(`a window of ${n} tokens is longer than ${PAD_LENGTHS[PAD_LENGTHS.length - 1]}`);
}

/** `ids` followed by PAD_ID up to `len`. */
export function padIds(ids: ArrayLike<number>, len: number): Int32Array {
  if (ids.length > len) throw new Error(`${ids.length} ids don't fit in ${len}`);
  const out = new Int32Array(len).fill(PAD_ID);
  out.set(ids);
  return out;
}

/** The pooling bias for `n` real tokens in a window of `len`: 0, then MASKED. */
export function poolBias(n: number, len: number): Float32Array {
  if (n < 1 || n > len) throw new Error(`${n} real tokens in a window of ${len}`);
  return new Float32Array(len).fill(MASKED, n);
}

/** `rows` rows of `cols` values each, followed by zero rows up to `len` (the surprisal features of the pads). */
export function padRows(x: Float32Array, rows: number, cols: number, len: number): Float32Array {
  if (x.length !== rows * cols || rows > len) throw new Error(`${x.length} values as ${rows} x ${cols}, padded to ${len} rows`);
  const out = new Float32Array(len * cols);
  out.set(x);
  return out;
}

/** One vocab_stats call: rows `start` to `start + count` of the stats, from `positions` and `next` of a fixed
 * length (the chunk), whose rows past `count` are padding to be dropped. */
export interface VocabChunk {
  start: number;
  count: number;
  positions: Int32Array;
  next: Int32Array;
}

/**
 * The vocab_stats calls for a window of `ids`: position t predicts ids[t + 1], for t from 0 to n - 2, `chunk`
 * positions a call. Every call has exactly `chunk` positions, the last padded with position 0 (any position in
 * the window will do: its row is dropped), so the logits buffer, the largest the model asks for, always has the
 * same size.
 */
export function vocabChunks(ids: ArrayLike<number>, chunk: number): VocabChunk[] {
  const out: VocabChunk[] = [];
  const last = ids.length - 1; // positions with a next token
  for (let start = 0; start < last; start += chunk) {
    const count = Math.min(chunk, last - start);
    const positions = new Int32Array(chunk);
    const next = new Int32Array(chunk).fill(PAD_ID);
    for (let i = 0; i < count; i++) {
      positions[i] = start + i;
      next[i] = ids[start + i + 1];
    }
    out.push({ start, count, positions, next });
  }
  return out;
}
