// What the extension has read, for the activity view in the options page: one row per text scored (or too
// short to score), with when, which site, a short hash of the text, its length and its verdict. Never the text.
// Kept in chrome.storage.local on this machine only, for a week and a day, and cleared from the options page.

import type { Verdict } from "./types";

export type Bucket = "ai" | "mixed" | "unsure" | "human" | "short";
export const BUCKETS: Bucket[] = ["ai", "mixed", "unsure", "human", "short"];

export interface ActivityEvent {
  t: number; // ms since the epoch
  site: string; // hostname without www.
  h: string; // the first 16 hex digits of the text's SHA-256: the same text read twice counts once
  words: number;
  v: Bucket;
}

export const KEEP_MS = 8 * 24 * 3600_000;
export const MAX_EVENTS = 40_000;
const REPEAT_MS = 3600_000; // the same text on the same site within an hour is one read, not a new one

export const bucketOf = (v: Verdict): Bucket => (v === "not_enough_signal" ? "short" : v);

/** The log with `events` added: older than KEEP_MS dropped, repeats within an hour dropped, at most MAX_EVENTS. */
export function addEvents(log: ActivityEvent[], events: ActivityEvent[], now: number): ActivityEvent[] {
  const out = log.filter((e) => now - e.t < KEEP_MS);
  const last = new Map<string, number>();
  for (const e of out) last.set(`${e.site} ${e.h}`, e.t);
  for (const e of events) {
    const k = `${e.site} ${e.h}`;
    const seen = last.get(k);
    if (seen !== undefined && e.t - seen < REPEAT_MS) continue;
    last.set(k, e.t);
    out.push(e);
  }
  return out.length > MAX_EVENTS ? out.slice(out.length - MAX_EVENTS) : out;
}

export type Span = "hour" | "today" | "week";
export const SPAN_LABEL: Record<Span, string> = { hour: "Last hour", today: "Today", week: "Last 7 days" };

/** Where a time window starts: an hour ago, local midnight, or seven days ago. */
export function spanStart(span: Span, now: number): number {
  if (span === "hour") return now - 3600_000;
  if (span === "week") return now - 7 * 24 * 3600_000;
  const d = new Date(now);
  d.setHours(0, 0, 0, 0);
  return d.getTime();
}

export interface Tally {
  texts: number;
  words: number;
  by: Record<Bucket, { texts: number; words: number }>;
}

const emptyTally = (): Tally => ({
  texts: 0,
  words: 0,
  by: Object.fromEntries(BUCKETS.map((b) => [b, { texts: 0, words: 0 }])) as Tally["by"],
});

/** Counts since `from`, each text once per site (its latest verdict), overall and per site (most texts first). */
export function summarize(log: ActivityEvent[], from: number): { all: Tally; sites: [string, Tally][] } {
  const latest = new Map<string, ActivityEvent>();
  for (const e of log) if (e.t >= from) latest.set(`${e.site} ${e.h}`, e);
  const all = emptyTally();
  const sites = new Map<string, Tally>();
  for (const e of latest.values()) {
    for (const t of [all, sites.get(e.site) ?? sites.set(e.site, emptyTally()).get(e.site)!]) {
      t.texts++;
      t.words += e.words;
      t.by[e.v].texts++;
      t.by[e.v].words += e.words;
    }
  }
  return { all, sites: [...sites].sort((a, b) => b[1].texts - a[1].texts || a[0].localeCompare(b[0])) };
}
