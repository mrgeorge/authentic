import { describe, expect, it } from "vitest";
import { LRU, Scheduler } from "../src/background/scheduler";
import type { ScoreResult } from "../src/shared/types";

const result = (id: string): ScoreResult => ({
  id, verdict: "human", strength: "weak", p_ai: 0.1, involvement: 0, n_words: 80, model: "m", version: "v",
  operating_point: { threshold: 0.6, fpr: 0.01, aggregation: null, calibrated: false }, spans: [],
});

const opts = { batchSize: 3, maxChars: 100, cacheSize: 10 };

describe("Scheduler", () => {
  it("batches in-view units before near ones, then in the order asked", () => {
    const s = new Scheduler(opts);
    s.want("tab", "n1", "near one", 1);
    s.want("tab", "v1", "view one", 0);
    s.want("tab", "n2", "near two", 1);
    s.want("tab", "v2", "view two", 0);
    expect(s.nextBatch().map((b) => b.hash)).toEqual(["v1", "v2", "n1"]);
    expect(s.nextBatch().map((b) => b.hash)).toEqual(["n2"]);
    expect(s.nextBatch()).toEqual([]);
  });

  it("re-ranks on priority changes", () => {
    const s = new Scheduler(opts);
    s.want("tab", "a", "a", 1);
    s.want("tab", "b", "b", 1);
    s.setPriority("tab", "b", 0);
    expect(s.nextBatch()[0].hash).toBe("b");
  });

  it("caps a batch by characters, but always sends at least one", () => {
    const s = new Scheduler(opts);
    s.want("tab", "big", "x".repeat(150), 0);
    s.want("tab", "small", "y".repeat(10), 0);
    expect(s.nextBatch().map((b) => b.hash)).toEqual(["big"]);
    expect(s.nextBatch().map((b) => b.hash)).toEqual(["small"]);
  });

  it("serves repeats from the cache by text hash", () => {
    const s = new Scheduler(opts);
    s.want("tab", "h", "text", 0);
    s.nextBatch();
    expect(s.complete("h", result("h"))).toEqual(["tab"]);
    expect(s.want("other-tab", "h", "text", 0)).toEqual(result("h"));
    expect(s.pending).toBe(0);
  });

  it("drops units scrolled far away, unless another tab still wants them", () => {
    const s = new Scheduler(opts);
    s.want("t1", "h", "text", 1);
    s.want("t2", "h", "text", 1);
    s.drop("t1", "h");
    expect(s.pending).toBe(1);
    s.drop("t2", "h");
    expect(s.pending).toBe(0);
    s.want("t1", "k", "text", 1);
    s.dropClient("t1");
    expect(s.pending).toBe(0);
  });

  it("joins a request already in flight instead of sending it twice", () => {
    const s = new Scheduler(opts);
    s.want("t1", "h", "text", 0);
    expect(s.nextBatch()).toHaveLength(1);
    s.want("t2", "h", "text", 0);
    expect(s.pending).toBe(0);
    expect(s.complete("h", result("h")).sort()).toEqual(["t1", "t2"]);
  });

  it("caches nothing on failure", () => {
    const s = new Scheduler(opts);
    s.want("t1", "h", "text", 0);
    s.nextBatch();
    expect(s.fail("h")).toEqual(["t1"]);
    expect(s.want("t1", "h", "text", 0)).toBeUndefined();
    expect(s.pending).toBe(1);
  });
});

describe("LRU", () => {
  it("evicts the least recently used", () => {
    const c = new LRU<string, number>(2);
    c.set("a", 1);
    c.set("b", 2);
    c.get("a");
    c.set("c", 3);
    expect([c.get("a"), c.get("b"), c.get("c")]).toEqual([1, undefined, 3]);
  });
});
