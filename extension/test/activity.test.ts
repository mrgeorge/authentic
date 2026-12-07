import { describe, expect, it } from "vitest";
import { addEvents, bucketOf, KEEP_MS, MAX_EVENTS, spanStart, summarize, type ActivityEvent } from "../src/shared/activity";

const H = 3600_000;
const ev = (t: number, site: string, h: string, words: number, v: ActivityEvent["v"]): ActivityEvent => ({ t, site, h, words, v });

describe("activity log", () => {
  const now = Date.UTC(2026, 11, 2, 15);

  it("drops old rows and repeats within the hour, keeps a repeat after it", () => {
    const log = addEvents([ev(now - KEEP_MS - 1, "a.com", "old", 100, "ai"), ev(now - 2 * H, "a.com", "x", 100, "ai")], [
      ev(now - 90 * 60_000, "a.com", "x", 100, "ai"), // 30 min after the first: the same read
      ev(now, "a.com", "x", 100, "ai"), // two hours after: read again
      ev(now, "b.com", "x", 100, "ai"), // another site: its own read
    ], now);
    expect(log.map((e) => `${e.site} ${e.t}`)).toEqual([`a.com ${now - 2 * H}`, `a.com ${now}`, `b.com ${now}`]);
  });

  it("keeps at most MAX_EVENTS, the newest", () => {
    const many = Array.from({ length: MAX_EVENTS + 5 }, (_, i) => ev(now - 1000 + i / 100, "a.com", String(i), 1, "short"));
    const log = addEvents([], many, now);
    expect(log).toHaveLength(MAX_EVENTS);
    expect(log.at(-1)!.h).toBe(String(MAX_EVENTS + 4));
  });

  it("maps verdicts to buckets", () => {
    expect(bucketOf("not_enough_signal")).toBe("short");
    expect(bucketOf("unsure")).toBe("unsure");
  });
});

describe("activity summary", () => {
  it("counts each text once per site, with its latest verdict, within the window", () => {
    const now = Date.UTC(2026, 11, 2, 15);
    const log = [
      ev(now - 3 * H, "a.com", "1", 100, "unsure"),
      ev(now - 2 * H, "a.com", "1", 100, "ai"), // the same text, rescored: counts once, as "ai"
      ev(now - 30 * 60_000, "a.com", "2", 200, "human"),
      ev(now - 10 * 60_000, "b.com", "3", 40, "short"),
      ev(now - 10 * 60_000, "b.com", "4", 90, "mixed"),
    ];
    const { all, sites } = summarize(log, now - 4 * H);
    expect(all.texts).toBe(4);
    expect(all.words).toBe(430);
    expect(all.by.ai).toEqual({ texts: 1, words: 100 });
    expect(all.by.unsure.texts).toBe(0);
    expect(all.by.short).toEqual({ texts: 1, words: 40 });
    expect(sites.map(([s, t]) => [s, t.texts])).toEqual([["a.com", 2], ["b.com", 2]]);
    expect(summarize(log, now - H).all.texts).toBe(3);
  });

  it("windows: an hour, since local midnight, seven days", () => {
    const now = new Date(2026, 11, 2, 15, 30).getTime();
    expect(spanStart("hour", now)).toBe(now - H);
    expect(spanStart("today", now)).toBe(new Date(2026, 11, 2).getTime());
    expect(spanStart("week", now)).toBe(now - 7 * 24 * H);
  });
});
