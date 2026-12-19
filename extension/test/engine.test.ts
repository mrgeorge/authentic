// The browser engine against the Python reference: test/fixtures/engine-parity.json comes from
// scripts/make_parity.py (regenerate it when canon-2 or canon-3, the span rules or the tokenizer change).
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { canonical2, canonical3, foldLookalikes } from "../src/engine/canon2";
import { band, bucketFor, engineInfo, firstWords, readBands, runText, scaleP, scoreText, V1F_WEBGPU, type CalibrationFile, type Runner } from "../src/engine/score";
import { alignWords, mapTokenSpans, nWords, opcodes, sentenceIds, strength, verdict, windows, wordOffsets, type Range } from "../src/engine/spans";
import { surprisalFeatures } from "../src/engine/surprisal";
import { QwenTokenizer } from "../src/engine/tokenizer";

interface Case {
  raw: string;
  canon: string; // canon-3, what the engine reads
  canon2: string;
  ids: number[];
  offsets: Range[];
  n_words: number;
  raw_words: Range[];
  norm_words: Range[];
  to_raw: number[];
  sentence_ids: number[];
  tok_probs?: number[];
  spans?: { start: number; end: number; cls: string; confidence: number }[];
}
const fx = JSON.parse(readFileSync(join(__dirname, "fixtures/engine-parity.json"), "utf8")) as {
  cases: Case[];
  tokenizer: { text: string; ids: number[]; offsets: Range[] }[];
  opcodes: { a: string[]; b: string[]; opcodes: [string, number, number, number, number][] }[];
  rules: { p: number; inv: number; t: number; verdict: string; strength: string }[];
};
const show = (s: string) => JSON.stringify(s.slice(0, 80));

describe("canon-2", () => {
  it.each(fx.cases.map((c, i) => [i, c] as const))("case %i", (_, c) => {
    expect(canonical2(c.raw), show(c.raw)).toBe(c.canon2);
  });
});

describe("canon-3", () => {
  it.each(fx.cases.map((c, i) => [i, c] as const))("case %i", (_, c) => {
    expect(canonical3(c.raw), show(c.raw)).toBe(c.canon);
  });

  it("is canon-2 on every case without the attack", () => {
    const folded = fx.cases.filter((c) => foldLookalikes(c.raw) !== c.raw);
    for (const c of fx.cases) if (foldLookalikes(c.raw) === c.raw) expect(c.canon).toBe(c.canon2);
    expect(folded.length).toBeGreaterThan(40); // the fixtures do hold attacked texts
  });

  // tests/test_canonical.py's three cases
  it("folds the homoglyph attack back to Latin", () => {
    const clean = "The committee approved the new policy on Tuesday, and the rollout begins next month.";
    const from = "aeopcxyiTA";
    const to = "аеорсхуіТΑ"; // Cyrillic and Greek look-alikes
    const attacked = [...clean].map((c) => (from.includes(c) ? to[from.indexOf(c)] : c)).join("");
    expect(attacked).not.toBe(clean);
    expect(canonical3(attacked)).toBe(canonical2(clean));
  });

  it("leaves text without the attack as canon-2", () => {
    for (const text of [
      "We measure Fe Kα lines and the Jc(B) curve at 4 K.",
      "Привет, это обычный текст. And this sentence is English.",
      "Plain English with no other scripts at all.",
    ]) {
      expect(canonical3(text)).toBe(canonical2(text));
    }
  });

  it("keeps genuine Cyrillic words inside an attacked text", () => {
    const out = foldLookalikes([...Array(10).fill("wоrd"), "привет"].join(" "));
    expect(out).toContain("word");
    expect(out).toContain("привет");
  });
});

describe("words and alignment", () => {
  it("matches Python on every case", () => {
    for (const c of fx.cases) {
      expect(nWords(c.raw), show(c.raw)).toBe(c.n_words);
      const rw = wordOffsets(c.raw);
      expect(rw, show(c.raw)).toEqual(c.raw_words);
      const { words, toRaw } = alignWords(c.raw, rw);
      expect(words, show(c.raw)).toEqual(c.norm_words);
      expect([...toRaw], show(c.raw)).toEqual(c.to_raw);
    }
  });

  it("difflib opcodes", () => {
    for (const s of fx.opcodes) expect(opcodes(s.a, s.b)).toEqual(s.opcodes);
  });
});

describe("spans", () => {
  it("split sentences as Python does", () => {
    for (const c of fx.cases) expect(sentenceIds(c.raw, wordOffsets(c.raw)), show(c.raw)).toEqual(c.sentence_ids);
  });

  it("map token probabilities to the same raw-text spans", () => {
    for (const c of fx.cases.filter((c) => c.tok_probs)) {
      // confidence is a mean rounded to 4 places; numpy sums in a different order, so allow one unit of rounding
      const got = mapTokenSpans(c.raw, Float64Array.from(c.tok_probs!), c.offsets);
      expect(got.map(({ confidence, ...s }) => s), show(c.raw)).toEqual(c.spans!.map(({ confidence, ...s }) => s));
      got.forEach((s, i) => expect(Math.abs(s.confidence - c.spans![i].confidence)).toBeLessThan(1.5e-4));
    }
  });
});

describe("verdict rules", () => {
  it("verdict and strength", () => {
    for (const r of fx.rules) {
      expect(verdict(r.p, r.inv, r.t)).toBe(r.verdict);
      expect(strength(r.p, r.t)).toBe(r.strength);
    }
  });

  it("windows", () => {
    expect(windows(0)).toEqual([[0, 0]]);
    expect(windows(512)).toEqual([[0, 512]]);
    expect(windows(513)).toEqual([[0, 512], [1, 513]]);
    expect(windows(1000)).toEqual([[0, 512], [384, 896], [488, 1000]]);
    expect(windows(896)).toEqual([[0, 512], [384, 896]]);
  });
});

// tokenizer.json is the base model's and is not committed: AUTHENTIC_TOKENIZER, or the Hugging Face cache.
function findTokenizer(): string | null {
  if (process.env.AUTHENTIC_TOKENIZER) return process.env.AUTHENTIC_TOKENIZER;
  const snaps = join(homedir(), ".cache/huggingface/hub/models--Qwen--Qwen3.5-2B-Base/snapshots");
  if (!existsSync(snaps)) return null;
  for (const s of readdirSync(snaps)) if (existsSync(join(snaps, s, "tokenizer.json"))) return join(snaps, s, "tokenizer.json");
  return null;
}
const tokPath = findTokenizer();
if (!tokPath) console.warn("SKIPPED tokenizer parity: no tokenizer.json (set AUTHENTIC_TOKENIZER)");

describe.skipIf(!tokPath)("Qwen3.5 tokenizer", () => {
  const tok = tokPath ? new QwenTokenizer(JSON.parse(readFileSync(tokPath, "utf8"))) : (null as never);

  it("ids and offsets match `tokenizers` on canon-3 text", () => {
    for (const c of fx.cases) {
      const enc = tok.encode(c.canon);
      expect(enc.ids, show(c.canon)).toEqual(c.ids);
      expect(enc.offsets, show(c.canon)).toEqual(c.offsets);
    }
  });

  it("ids and offsets match on raw text: NFC and added tokens", () => {
    for (const c of fx.tokenizer) {
      const enc = tok.encode(c.text);
      expect(enc.ids, show(c.text)).toEqual(c.ids);
      if (c.text === c.text.normalize("NFC")) expect(enc.offsets, show(c.text)).toEqual(c.offsets);
      // `tokenizers` maps a composed character to its first source character only; ours spans the cluster
      else enc.offsets.forEach(([s, e], i) => expect(s <= c.offsets[i][0] && e >= c.offsets[i][1], `${show(c.text)} token ${i}`).toBe(true));
    }
  });

  it("scores through windows with a fake runner", async () => {
    const c = fx.cases.find((c) => c.ids.length > 512)!;
    const seen: Range[] = [];
    let pos = 0;
    const run: Runner = async (ids) => {
      seen.push([pos, ids.length]);
      pos++;
      const tokLogits = new Float32Array(ids.length * 3).fill(0);
      return { doc: [pos === 2 ? 3 : -1, 0], tok: tokLogits };
    };
    const r = await runText(c.raw, tok, run);
    expect(seen.length).toBe(windows(c.ids.length).length);
    expect(r.windows.length).toBe(seen.length);
    expect(r.windows[1].p).toBeCloseTo(1 / (1 + Math.exp(-3)), 6);
    expect(r.text).toBe(c.canon);
    expect(r.p_ai).toBeCloseTo(1 / (1 + Math.exp(-3)), 6); // the highest window's
    expect(r.involvement).toBeCloseTo(0.5, 6);
    expect([...r.tokProbs.slice(0, 3)].map((x) => +x.toFixed(6))).toEqual([0.333333, 0.333333, 0.333333]);

    const short = fx.cases.find((c) => c.n_words > 0 && c.n_words < 75)!;
    const res = await scoreText("x", short.raw, tok, run, V1F_WEBGPU);
    expect(res.verdict).toBe("not_enough_signal");
    const full = await scoreText("y", c.raw, tok, async (ids) => ({ doc: [2, 2], tok: new Float32Array(ids.length * 3) }), V1F_WEBGPU);
    expect(full).toMatchObject({ verdict: "ai", p_ai: 0.8808, involvement: 0.8808, operating_point: { threshold: 0.67118, aggregation: "max" } });
    expect(full.spans.length).toBeGreaterThan(0);
  });
});

// scripts/make_surprisal_parity.py: train.surprisal_features on synthetic logits, and the three numbers per position
// the compiled vocab_stats would return for them
const sx = JSON.parse(readFileSync(join(__dirname, "fixtures/surprisal-parity.json"), "utf8")) as {
  feature_scale: number;
  cases: { n: number; stats: number[]; tok: number[]; doc: number[] }[];
};

describe("surprisal channel", () => {
  it("makes train.surprisal_features' token features and window stats", () => {
    expect(sx.cases.some((c) => c.n === 1) && sx.cases.some((c) => c.n === 512)).toBe(true);
    for (const c of sx.cases) {
      const f = surprisalFeatures(c.stats, c.n, sx.feature_scale);
      expect(f.tok.length).toBe(c.n * 6);
      let worst = 0;
      for (let i = 0; i < c.tok.length; i++) worst = Math.max(worst, Math.abs(f.tok[i] - c.tok[i]));
      for (let i = 0; i < 6; i++) worst = Math.max(worst, Math.abs(f.doc[i] - c.doc[i]));
      expect(worst, `n=${c.n}`).toBeLessThan(2e-5);
    }
  });

  it("leaves token 0 out", () => {
    const f = surprisalFeatures([10, 4, 9, 10, 8, 9], 3);
    expect([...f.tok.slice(0, 6)]).toEqual([0, 0, 0, 0, 0, 0]);
    expect(f.tok[6]).toBeCloseTo(6 / 5, 6); // surprisal of token 1: lse - its logit
    expect(f.tok[7]).toBeCloseTo(1 / 5, 6); // entropy: lse - mean logit
    expect(f.doc[0]).toBeCloseTo((6 / 5 + 2 / 5) / 2, 6);
    expect(() => surprisalFeatures([1, 2], 3)).toThrow();
  });

  it("reads a build's authentic-model.json", () => {
    expect(engineInfo(null)).toBe(V1F_WEBGPU);
    const j = engineInfo({ run: "v1-j", normalize: "canon-3", surprisal: true, feature_scale: 5 });
    expect(j).toMatchObject({ model: "authentic-v1-j", version: "v1-j/canon3/windowed-max/mlc-q4f16_1-webgpu", threshold: null, surprisal: true });
    expect(() => engineInfo({ run: "x", normalize: "canon-1", surprisal: false })).toThrow();
    expect([V1F_WEBGPU.poolMask, j.poolMask]).toEqual([false, false]); // builds before the pooling mask run unpadded
    expect(engineInfo({ run: "v1-j", normalize: "canon-3", surprisal: true, pool_mask: true }).poolMask).toBe(true);
    // padding follows the file: without pool_mask, windows run at their own lengths
    expect(engineInfo({ run: "v1-j", normalize: "canon-3", surprisal: true }).poolMask).toBe(false);
  });

});

// v1-j's browser bands (runs/models/v1-j/calibration-browser.json, from authentic.model.fit_calibration)
const V1J_BANDS: CalibrationFile = {
  alpha_human: 0.01,
  alpha_ai: 0.05,
  aggregation: { "250": "max over 512-token windows, stride 384", else: "first N words, one window" },
  buckets: [
    { min_words: 100, temperature: 1.6393602854007432, ai_above: 0.853569056594235, human_below: 0.1393466801973753 },
    { min_words: 75, temperature: 1.8267138879110343, ai_above: 0.8972224468688477, human_below: 0.12362788012638813 },
    { min_words: 150, temperature: 1.529908895583712, ai_above: 0.8438695248583259, human_below: 0.14985335767733357 },
    { min_words: 250, temperature: 1.2938655472707719, ai_above: 0.8424332547943721, human_below: 0.3211965721770018 },
  ],
};

describe("calibrated bands", () => {
  const bands = readBands(V1J_BANDS, "v1-j");

  // [raw P(AI), words, bucket, scaled P(AI), band, strength], from authentic.server.calibration and verdict.strength
  const ref: [number, number, number, number, string, string | null][] = [
    [0.99, 80, 75, 0.9252, "ai", "weak"],
    [0.5, 80, 75, 0.5, "unsure", null],
    [0.02, 80, 75, 0.1062, "human", "weak"],
    [0.9, 120, 100, 0.7925, "unsure", null],
    [0.3, 120, 100, 0.3736, "unsure", null],
    [0.97, 200, 150, 0.9065, "ai", "weak"],
    [0.2, 300, 250, 0.2551, "human", "weak"],
    [0.6, 300, 250, 0.5777, "unsure", null],
    [0.9999, 1000, 250, 0.9992, "ai", "strong"],
    [0.001, 99, 75, 0.0223, "human", "moderate"],
  ];
  it.each(ref)("p %f at %i words matches the server", (p, n, min, scaled, b, st) => {
    const k = bucketFor(bands, n)!;
    expect(k.min_words).toBe(min);
    const s = Number(scaleP(p, k.temperature).toFixed(4));
    expect(s).toBe(scaled);
    expect(band(k, s)).toBe(b);
    if (st) expect(strength(s, b === "ai" ? k.ai_above : k.human_below)).toBe(st);
  });

  it("sorts buckets and gives each its upper end", () => {
    expect(bands.buckets.map((k) => [k.min_words, k.max_words])).toEqual([[75, 99], [100, 149], [150, 249], [250, null]]);
    expect(bucketFor(bands, 74)).toBeNull();
    expect(bucketFor(bands, 249)!.min_words).toBe(150);
  });

  it("refuses bands fitted on other scores, or unusable ones", () => {
    expect(() => readBands({ ...V1J_BANDS, aggregation: { "250": "first 512 tokens" } }, "x")).toThrow(/fitted on/);
    expect(() => readBands({ ...V1J_BANDS, aggregation: undefined }, "x")).toThrow(/fitted on/);
    const bad = { ...V1J_BANDS, buckets: [{ ...V1J_BANDS.buckets[0], human_below: 0.9 }] };
    expect(() => readBands(bad, "x")).toThrow(/unusable/);
  });

  it("are read from a build's authentic-model.json", () => {
    const j = engineInfo({ run: "v1-j", normalize: "canon-3", surprisal: true, threshold: 0.9076, calibration: V1J_BANDS });
    expect(j.bands?.buckets.length).toBe(4);
    expect(j.threshold).toBe(0.9076);
    expect(V1F_WEBGPU.bands).toBeNull();
  });
});

describe.skipIf(!tokPath)("a surprisal build's runner", () => {
  const tok = tokPath ? new QwenTokenizer(JSON.parse(readFileSync(tokPath, "utf8"))) : (null as never);

  it("won't give verdicts before the build has a threshold", async () => {
    const c = fx.cases.find((c) => c.n_words >= 75)!;
    const info = engineInfo({ run: "v1-j", normalize: "canon-3", surprisal: true });
    const run: Runner = async (ids) => ({ doc: [0, 0], tok: new Float32Array(ids.length * 3) });
    await expect(scoreText("x", c.raw, tok, run, info)).rejects.toThrow(/no threshold/);
    const ok = await scoreText("x", c.raw, tok, run, { ...info, threshold: 0.4 });
    expect(ok).toMatchObject({ verdict: "ai", model: "authentic-v1-j", operating_point: { threshold: 0.4 } });
  });

  it("decides with the build's bands when it has them, as the server's Scorer", async () => {
    const info = engineInfo({ run: "v1-j", normalize: "canon-3", surprisal: true, threshold: 0.9076, calibration: V1J_BANDS });
    const c = fx.cases.find((c) => c.n_words >= 75)!;
    const k = bucketFor(info.bands!, nWords(c.raw))!;
    const at = (logit: number, inv: number): Runner => async (ids) => ({ doc: [logit, inv], tok: new Float32Array(ids.length * 3) });
    const lg = (p: number) => Math.log(p / (1 - p));

    const ai = await scoreText("a", c.raw, tok, at(lg(0.9999), 2), info);
    expect(ai).toMatchObject({ verdict: "ai", p_ai: Number(scaleP(0.9999, k.temperature).toFixed(4)) });
    expect(ai.operating_point).toEqual({
      threshold: k.ai_above, fpr: 0.01, human_below: k.human_below, fnr: 0.05, temperature: k.temperature,
      bucket_min_words: k.min_words, bucket_max_words: k.max_words, aggregation: "max", calibrated: true,
    });
    expect((await scoreText("m", c.raw, tok, at(lg(0.9999), -2), info)).verdict).toBe("mixed");
    const unsure = await scoreText("u", c.raw, tok, at(0, 2), info);
    expect(unsure).toMatchObject({ verdict: "unsure", strength: null, p_ai: 0.5 });
    expect((await scoreText("h", c.raw, tok, at(lg(0.001), 2), info)).verdict).toBe("human");

    const short = fx.cases.find((c) => c.n_words > 0 && c.n_words < 75)!;
    const none = await scoreText("s", short.raw, tok, at(5, 5), info);
    expect(none).toMatchObject({ verdict: "not_enough_signal", p_ai: null, operating_point: { bucket_min_words: 75, calibrated: true } });
  });

  it("cuts the canonical text to its first words as train.first_words does", async () => {
    expect(firstWords("a b  c d", 3)).toBe("a b ");
    const c = fx.cases.find((c) => c.canon.split(" ").length > 120)!;
    const run: Runner = async (ids) => ({ doc: [0, 0], tok: new Float32Array(ids.length * 3) });
    const r = await runText(c.raw, tok, run, 100);
    expect(r.text).toBe(c.canon.split(" ").slice(0, 100).join(" "));
  });
});
