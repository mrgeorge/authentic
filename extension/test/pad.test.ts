import { describe, expect, it } from "vitest";
import { MASKED, PAD_ID, PAD_LENGTHS, padIds, padRows, paddedLength, poolBias, vocabChunks } from "../src/engine/pad";
import { windows } from "../src/engine/spans";

describe("fixed window lengths", () => {
  it("runs each window as the shortest length that holds it", () => {
    expect(paddedLength(1)).toBe(128);
    expect(paddedLength(128)).toBe(128);
    expect(paddedLength(129)).toBe(256);
    expect(paddedLength(385)).toBe(512);
    expect(paddedLength(512)).toBe(512);
    expect(() => paddedLength(513)).toThrow();
  });

  it("covers every window the engine makes", () => {
    for (const n of [1, 90, 511, 512, 513, 900, 5000]) for (const [s, e] of windows(n)) expect(PAD_LENGTHS).toContain(paddedLength(e - s));
  });

  it("pads ids with train.encode's token and masks the pads out of the pooling", () => {
    expect([...padIds([5, 6, 7], 6)]).toEqual([5, 6, 7, PAD_ID, PAD_ID, PAD_ID]);
    expect(() => padIds([1, 2, 3], 2)).toThrow();
    expect([...poolBias(2, 4)]).toEqual([0, 0, Math.fround(MASKED), Math.fround(MASKED)]);
    expect(() => poolBias(0, 4)).toThrow();
    // the bias takes the pads out of a float32 softmax exactly
    const w = Float32Array.from([1.5, -2, 30, 30].map((x, i) => x + poolBias(2, 4)[i]));
    const m = Math.max(...w);
    const e = w.map((x) => Math.exp(x - m));
    expect([e[2], e[3]]).toEqual([0, 0]);
  });

  it("pads the surprisal features with zero rows", () => {
    expect([...padRows(Float32Array.from([1, 2, 3, 4]), 2, 2, 3)]).toEqual([1, 2, 3, 4, 0, 0]);
    expect(() => padRows(Float32Array.from([1, 2, 3]), 2, 2, 3)).toThrow();
  });

  it("asks vocab_stats for whole chunks and keeps the real rows", () => {
    const ids = Int32Array.from({ length: 6 }, (_, i) => 100 + i); // 5 positions with a next token
    const cs = vocabChunks(ids, 4);
    expect(cs.map((c) => [c.start, c.count, c.positions.length])).toEqual([
      [0, 4, 4],
      [4, 1, 4],
    ]);
    expect([...cs[0].positions]).toEqual([0, 1, 2, 3]);
    expect([...cs[0].next]).toEqual([101, 102, 103, 104]);
    expect([...cs[1].positions]).toEqual([4, 0, 0, 0]);
    expect([...cs[1].next]).toEqual([105, PAD_ID, PAD_ID, PAD_ID]);
    expect(vocabChunks([7], 4)).toEqual([]);
  });
});
