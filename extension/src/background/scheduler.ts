// What to score next: a queue of wanted texts by priority (in view first, then near), batched, cached by
// text hash, and dropped when every tab that wanted a text has scrolled it far away. No I/O here, so it can be
// unit-tested; background/main.ts does the fetching and messaging.

import type { Priority, ScoreResult } from "../shared/types";

interface Entry {
  text: string;
  seq: number;
  clients: Map<string, Priority>; // client (port) -> its priority for this text
}

export interface SchedulerOptions {
  batchSize: number;
  maxChars: number; // per batch, so one long article doesn't sit behind a full batch
  cacheSize: number;
}

export class LRU<K, V> {
  private map = new Map<K, V>();
  constructor(private capacity: number) {}
  get(k: K): V | undefined {
    const v = this.map.get(k);
    if (v !== undefined) {
      this.map.delete(k);
      this.map.set(k, v);
    }
    return v;
  }
  set(k: K, v: V) {
    this.map.delete(k);
    this.map.set(k, v);
    while (this.map.size > this.capacity) this.map.delete(this.map.keys().next().value as K);
  }
  get size() {
    return this.map.size;
  }
}

export class Scheduler {
  readonly cache: LRU<string, ScoreResult>;
  private queue = new Map<string, Entry>();
  private inflight = new Map<string, Set<string>>(); // hash -> clients waiting on the request in flight
  private seq = 0;

  constructor(private opts: SchedulerOptions = { batchSize: 8, maxChars: 60_000, cacheSize: 2000 }) {
    this.cache = new LRU(opts.cacheSize);
  }

  /** A client wants `hash` scored. Returns the cached result when there is one (nothing is queued). */
  want(client: string, hash: string, text: string, priority: Priority): ScoreResult | undefined {
    const hit = this.cache.get(hash);
    if (hit) return hit;
    const flying = this.inflight.get(hash);
    if (flying) {
      flying.add(client);
      return undefined;
    }
    const e = this.queue.get(hash) ?? { text, seq: this.seq++, clients: new Map() };
    e.clients.set(client, priority);
    this.queue.set(hash, e);
    return undefined;
  }

  setPriority(client: string, hash: string, priority: Priority) {
    const e = this.queue.get(hash);
    if (e?.clients.has(client)) e.clients.set(client, priority);
  }

  /** The client no longer needs `hash` (scrolled far away): forget it unless another client still wants it. */
  drop(client: string, hash: string) {
    const e = this.queue.get(hash);
    if (!e) return;
    e.clients.delete(client);
    if (!e.clients.size) this.queue.delete(hash);
  }

  /** A tab closed or navigated: drop everything it asked for. */
  dropClient(client: string) {
    for (const hash of [...this.queue.keys()]) this.drop(client, hash);
    for (const waiting of this.inflight.values()) waiting.delete(client);
  }

  get pending(): number {
    return this.queue.size;
  }

  get busy(): number {
    return this.inflight.size;
  }

  private rank(e: Entry): number {
    return Math.min(...e.clients.values());
  }

  /** Take the next batch off the queue (in view before near, then first asked first) and mark it in flight. */
  nextBatch(): { hash: string; text: string }[] {
    const order = [...this.queue.entries()].sort(
      ([, a], [, b]) => this.rank(a) - this.rank(b) || a.seq - b.seq,
    );
    const batch: { hash: string; text: string }[] = [];
    let chars = 0;
    for (const [hash, e] of order) {
      if (batch.length >= this.opts.batchSize) break;
      if (batch.length && chars + e.text.length > this.opts.maxChars) break;
      batch.push({ hash, text: e.text });
      chars += e.text.length;
      this.queue.delete(hash);
      this.inflight.set(hash, new Set(e.clients.keys()));
    }
    return batch;
  }

  /** A result arrived: cache it and return the clients to send it to. */
  complete(hash: string, result: ScoreResult): string[] {
    this.cache.set(hash, result);
    const clients = [...(this.inflight.get(hash) ?? [])];
    this.inflight.delete(hash);
    return clients;
  }

  /** The request failed: nothing is cached; return the clients to tell. They ask again when the unit next
   * comes into view. */
  fail(hash: string): string[] {
    const clients = [...(this.inflight.get(hash) ?? [])];
    this.inflight.delete(hash);
    return clients;
  }
}
