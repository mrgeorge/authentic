// The Firefox and Edge builds' weights: downloaded on first use from Hugging Face, since Mozilla's add-on store
// takes packages of at most 200 MB, Edge Add-ons' upload page is reported to fail above about 35 MB, and the 4-bit
// weights are 1.1 GB. They come from one pinned commit of the repository in
// webgpu-weights.json, which also holds every file's SHA-256 and size. A file is kept in the browser's cache (the
// Cache API) only once it has its exact size and SHA-256, and each entry is marked with the SHA-256 it was checked
// against; an entry without the right mark is dropped and downloaded again. So a download that is cut off, or bytes
// that don't match, are never kept or used. Chrome's builds carry the weights inside the package and don't use this.

import pinned from "./webgpu-weights.json";
import { downloadFailed } from "../shared/wording";

export interface PinnedFile {
  sha256: string;
  size: number;
}

export interface Pinned {
  repo: string;
  commit: string;
  files: Record<string, PinnedFile>;
}

/** The weights folder at the pinned commit: https://huggingface.co/<repo>/resolve/<commit>/ */
export function hostedUrl(p: Pick<Pinned, "repo" | "commit">): string {
  if (!/^[A-Za-z0-9][\w.-]*\/[A-Za-z0-9][\w.-]*$/.test(p.repo) || !/^[0-9a-f]{40}$/.test(p.commit)) {
    throw new Error(`webgpu-weights.json: "${p.repo}" at "${p.commit}" is not a repository at a full commit`);
  }
  return `https://huggingface.co/${p.repo}/resolve/${p.commit}/`;
}

export const PINNED: Pinned = pinned;
export const HOSTED_WEIGHTS = /* @__PURE__ */ hostedUrl(PINNED);

/** The cache entry's header that holds the SHA-256 its bytes were checked against. */
export const VERIFIED_HEADER = "x-authentic-sha256";
const PARALLEL = 4; // downloads at a time, as tvmjs does
const CHUNK = 1 << 20; // the buffer a download reads a byte stream into

/** How downloads cope with a bad connection; tests shorten the waits. */
export interface DownloadPolicy {
  /** Tries in a row that get no new bytes before a file fails the load (a try that gets bytes resets the count). */
  tries: number;
  /** The wait before a retry: backoffMs, doubling with each try in a row that brought nothing. */
  backoffMs: number;
  /** A try with no bytes for this long is given up, as if the connection had dropped. */
  stallMs: number;
}
export const DOWNLOAD_POLICY: DownloadPolicy = { tries: 5, backoffMs: 1000, stallMs: 60_000 };

/** SHA-256 of some bytes, as lowercase hex. */
export async function sha256Hex(data: BufferSource): Promise<string> {
  const d = new Uint8Array(await crypto.subtle.digest("SHA-256", data));
  return Array.from(d, (b) => b.toString(16).padStart(2, "0")).join("");
}

const message = (e: unknown) => String((e as Error)?.message ?? e);
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/** A failure that trying again won't fix (a missing file, a wrong checksum, the load canceled). */
class Fatal extends Error {}

/**
 * A download worker's buffer, which it reuses for every file it handles: a file's bytes are gathered there to check
 * their SHA-256 before they go in the cache. With one buffer per worker, grown to the largest file the worker gets,
 * and the largest files first, the four buffers hold about 350 MB. Reusing one is safe once `cache.put` has resolved,
 * since `new Response(bytes)` takes a copy of the bytes. The network's pieces are read into a reused buffer too
 * (`fetchFrom`). This was measured in Safari 27.2, while we tried an experimental Safari build (since dropped), and
 * holds the peak down in every browser. With a new buffer for every file and every piece, Safari sometimes left up
 * to 1.3 GB of them uncollected after the first load: in five runs the page peaked at 1.6 to 4.4 GB and settled at
 * 1.5 to 2.9 GB. With the reused buffers it peaked at 1.55 to 1.60 GB and settled at 1.54 GB, as a load from the
 * cache does.
 */
export interface Scratch {
  bytes: Uint8Array<ArrayBuffer>;
}

/** One file's download so far: its bytes, how many have come, and whether they came in more than one try. */
interface InFlight {
  bytes: Uint8Array<ArrayBuffer>;
  have: number;
  resumed: boolean;
}

/**
 * The cache of the pinned weights: it downloads them, serves the shards to the loader (`response`, load.ts) and the
 * JSON files. It refuses any file webgpu-weights.json doesn't list.
 */
export class VerifiedCache {
  private open?: Promise<Cache>;
  private pending = new Map<string, Promise<void>>();
  private io: { fetch: typeof fetch; caches: CacheStorage; alloc: (size: number) => Uint8Array<ArrayBuffer> };
  private policy: DownloadPolicy;

  constructor(
    readonly base: string,
    readonly files: Record<string, PinnedFile>,
    private scope: string,
    io: Partial<{ fetch: typeof fetch; caches: CacheStorage; alloc: (size: number) => Uint8Array<ArrayBuffer> } & DownloadPolicy> = {},
  ) {
    this.io = { fetch: io.fetch ?? ((...a) => fetch(...a)), caches: io.caches ?? caches, alloc: io.alloc ?? ((n) => new Uint8Array(n)) };
    this.policy = { ...DOWNLOAD_POLICY, ...Object.fromEntries(Object.entries(io).filter(([k]) => k in DOWNLOAD_POLICY)) };
  }

  private cache(): Promise<Cache> {
    return (this.open ??= this.io.caches.open(this.scope));
  }

  /** A pinned file's name and checksum, from its URL. */
  private pinnedFile(url: string): { name: string; want: PinnedFile } {
    const name = url.startsWith(this.base) ? url.slice(this.base.length) : url;
    const want = Object.hasOwn(this.files, name) ? this.files[name] : undefined;
    if (!want) throw new Error(downloadFailed(`${name} is not one of the pinned files (webgpu-weights.json)`));
    return { name, want };
  }

  /** Whether the folder has this file (name relative to `base`). */
  has(name: string): boolean {
    return Object.hasOwn(this.files, name);
  }

  /** Whether the cache holds this file, checked; an entry that wasn't checked against this SHA-256 is dropped. */
  async isCached(url: string): Promise<boolean> {
    const { want } = this.pinnedFile(url);
    const cache = await this.cache();
    const r = await cache.match(url);
    if (!r) return false;
    // Only the header is read, so let the body go: a browser may never free the unread body of a cached response
    // (Safari 27.2 didn't, in testing), and every load checks all 30 files, which held 1.1 GB in the page for as long
    // as it lived.
    await r.body?.cancel().catch(() => {});
    if (r.headers.get(VERIFIED_HEADER) === want.sha256) return true;
    await cache.delete(url);
    return false;
  }

  /** Downloads one file and keeps it only if its size and SHA-256 match. Concurrent calls for a file share one
   * download. `onBytes` hears of bytes as they come, and of a negative count when a download starts over. `scratch`
   * is the buffer to gather the bytes in, grown if the file needs more; without it the download gets its own. */
  download(url: string, signal?: AbortSignal, onBytes: (n: number) => void = () => {}, scratch?: Scratch): Promise<void> {
    let p = this.pending.get(url);
    if (!p) {
      p = this.fetchChecked(url, signal, onBytes, scratch ?? { bytes: new Uint8Array(0) }).finally(() => this.pending.delete(url));
      this.pending.set(url, p);
    }
    return p;
  }

  /**
   * The file's bytes, through a bad connection: a try that fails (an error, a dropped connection, no bytes for
   * `stallMs`) is followed by another after a backoff, which asks only for the bytes still missing (an HTTP Range
   * request). It gives up after `tries` tries in a row that brought nothing new. A server that ignores the range
   * sends the whole file, which is taken from byte 0; a body that doesn't add up is dropped and the next try starts
   * from byte 0; a file pieced together from several tries whose SHA-256 doesn't match is downloaded once more in
   * one go before the load fails.
   */
  private async fetchChecked(url: string, signal: AbortSignal | undefined, onBytes: (n: number) => void, scratch: Scratch) {
    const { name, want } = this.pinnedFile(url);
    const cache = await this.cache();
    await cache.delete(url); // whatever was there is not trusted
    if (scratch.bytes.length < want.size) scratch.bytes = this.io.alloc(want.size);
    const part: InFlight = { bytes: scratch.bytes.subarray(0, want.size), have: 0, resumed: false };
    const restart = () => {
      onBytes(-part.have);
      Object.assign(part, { have: 0, resumed: false });
    };
    let restarted = false; // the one whole new download after pieces that didn't match
    let fruitless = 0;
    let got = "";
    for (;;) {
      const before = part.have;
      try {
        if (signal?.aborted) throw new Fatal(`${name}: the load was canceled`);
        await this.fetchFrom(url, name, part, signal, onBytes, restart);
        got = await sha256Hex(part.bytes);
        if (got === want.sha256) break;
        if (!part.resumed || restarted) {
          throw new Fatal(`${name} doesn't match its pinned SHA-256 (got ${got}, want ${want.sha256}), so it wasn't kept`);
        }
        // pieces from more than one try that don't match: once more, all of it in one go
        restarted = true;
        restart();
        continue;
      } catch (e) {
        const detail = e instanceof Fatal ? e.message : message(e);
        if (e instanceof Fatal) throw new Error(downloadFailed(detail));
        // a try that brought bytes doesn't count against the file, however it ended
        fruitless = part.have > before ? 0 : fruitless + 1;
        if (fruitless >= this.policy.tries) {
          throw new Error(downloadFailed(`${detail} (${this.policy.tries} tries without progress)`));
        }
        await sleep(this.policy.backoffMs * 2 ** Math.max(0, fruitless - 1));
      }
    }
    const headers = { "content-type": "application/octet-stream", "content-length": String(want.size), [VERIFIED_HEADER]: got };
    try {
      await cache.put(url, new Response(part.bytes, { headers }));
    } catch (e) {
      await cache.delete(url).catch(() => {});
      throw new Error(downloadFailed(`${name} could not be stored in the browser's cache: ${message(e)}`));
    }
  }

  /**
   * One try: asks for the bytes `part` doesn't have yet and adds them as they come. It returns once the file is
   * complete, and throws (keeping what came) when the connection fails or stalls. `startOver` drops what `part` has,
   * when the server's answer can't continue it.
   */
  private async fetchFrom(
    url: string,
    name: string,
    part: InFlight,
    signal: AbortSignal | undefined,
    onBytes: (n: number) => void,
    startOver: () => void,
  ): Promise<void> {
    const size = part.bytes.length;
    const abort = new AbortController();
    const cancel = () => abort.abort();
    signal?.addEventListener("abort", cancel);
    // the stall timer, restarted by every piece; when it fires, the try is given up even if the fetch ignores the abort
    let timer: ReturnType<typeof setTimeout> | undefined;
    let stalled!: (e: Error) => void;
    const stall = new Promise<never>((_, reject) => (stalled = reject));
    stall.catch(() => {});
    const watch = () => {
      clearTimeout(timer);
      timer = setTimeout(() => {
        stalled(new Error(`${name}: no data for ${Math.round(this.policy.stallMs / 1000)} s`));
        abort.abort();
      }, this.policy.stallMs);
    };
    let reader: ReadableStreamDefaultReader<Uint8Array> | ReadableStreamBYOBReader | undefined;
    try {
      watch();
      const from = part.have;
      // no cookies or referrer go to Hugging Face, and the HTTP cache doesn't keep a second copy
      const r = await Promise.race([
        this.io.fetch(url, {
          signal: abort.signal,
          credentials: "omit",
          referrerPolicy: "no-referrer",
          cache: "no-store",
          headers: from ? { range: `bytes=${from}-` } : {},
        }),
        stall,
      ]);
      if (!r.ok) {
        const msg = `${name}: HTTP ${r.status}`;
        // the server's error, or a file that isn't there: trying again won't help (busy and timed out may)
        if (r.status >= 400 && r.status < 500 && r.status !== 408 && r.status !== 429) throw new Fatal(msg);
        throw new Error(msg);
      }
      if (from) {
        const range = r.headers.get("content-range"); // readable only if the server exposes it
        const fits = r.status === 206 && (!range || range.startsWith(`bytes ${from}-${size - 1}/`));
        if (r.status === 206 && !fits) {
          r.body?.cancel().catch(() => {});
          startOver();
          throw new Error(`${name}: the server sent a different range (${range})`);
        }
        if (r.status !== 206) {
          startOver(); // the whole file again (200): take it from the start
        } else part.resumed = true;
      }
      const add = (piece: Uint8Array) => {
        if (part.have + piece.length > size) {
          startOver();
          throw new Error(`${name} is longer than its pinned ${size} bytes`);
        }
        part.bytes.set(piece, part.have);
        part.have += piece.length;
        onBytes(piece.length);
        watch();
      };
      if (!r.body) add(new Uint8Array(await Promise.race([r.arrayBuffer(), stall])));
      else {
        // A byte stream (as fetch's body is) is read into one 1 MB buffer that each read hands back, rather than the
        // stream making a new buffer for every piece: those add up to the whole download in garbage (see Scratch).
        let byob: ReadableStreamBYOBReader | undefined;
        try {
          byob = r.body.getReader({ mode: "byob" });
        } catch {
          // not a byte stream: a new buffer for each piece
        }
        reader = byob ?? r.body.getReader();
        let chunk = new ArrayBuffer(CHUNK);
        for (;;) {
          const read = byob ? byob.read(new Uint8Array(chunk)) : (reader as ReadableStreamDefaultReader<Uint8Array>).read();
          const { done, value } = await Promise.race([read, stall]);
          if (done) break;
          add(value);
          if (byob) chunk = value.buffer as ArrayBuffer;
        }
      }
      if (part.have !== size) throw new Error(`${name} stopped after ${part.have} of its ${size} bytes`);
    } finally {
      clearTimeout(timer);
      signal?.removeEventListener("abort", cancel);
      if (part.have !== size) reader?.cancel().catch(() => {});
    }
  }

  /**
   * Downloads every pinned file the cache doesn't hold yet, `PARALLEL` at a time, largest first, each worker in its
   * one reused buffer (`Scratch`). `onProgress` hears
   * the bytes so far and the bytes to download. Returns how many bytes it downloaded (0: all were cached). After a
   * failure it starts no more files, lets the ones under way finish, and throws the first error.
   */
  async ensureAll(onProgress: (done: number, total: number) => void = () => {}, signal?: AbortSignal): Promise<number> {
    const missing: string[] = [];
    for (const name of Object.keys(this.files)) if (!(await this.isCached(this.base + name))) missing.push(name);
    if (!missing.length) return 0;
    missing.sort((a, b) => this.files[b].size - this.files[a].size);
    const total = missing.reduce((s, n) => s + this.files[n].size, 0);
    let done = 0;
    let failed = false;
    onProgress(0, total);
    const worker = async () => {
      const scratch: Scratch = { bytes: new Uint8Array(0) };
      for (let name; !failed && (name = missing.shift()) !== undefined; ) {
        try {
          await this.download(this.base + name, signal, (n) => onProgress((done += n), total), scratch);
        } catch (e) {
          failed = true;
          throw e;
        }
      }
    };
    const results = await Promise.allSettled(Array.from({ length: Math.min(PARALLEL, missing.length) }, worker));
    const failure = results.find((r): r is PromiseRejectedResult => r.status === "rejected");
    if (failure) throw failure.reason;
    return total;
  }

  // ---- tvmjs's ArtifactCacheTemplate

  async addToCache(url: string, _storetype?: string, signal?: AbortSignal): Promise<void> {
    if (!(await this.isCached(url))) await this.download(url, signal);
  }

  /** The file as JSON or an ArrayBuffer (else a Response), downloading it first if needed. A cached entry of the
   * wrong size is damaged: it is dropped, and the load fails (the next one downloads it again). */
  async fetchWithCache(url: string, storetype?: string, signal?: AbortSignal): Promise<unknown> {
    const { name, want } = this.pinnedFile(url);
    await this.addToCache(url, storetype, signal);
    const cache = await this.cache();
    const r = await cache.match(url);
    const buf = r && (await r.arrayBuffer());
    if (!buf || buf.byteLength !== want.size) {
      await cache.delete(url);
      throw new Error(downloadFailed(`the cached ${name} was damaged, so it was removed`));
    }
    if (storetype === "json") return JSON.parse(new TextDecoder().decode(buf));
    if (storetype === "arraybuffer") return buf;
    return new Response(buf);
  }

  /** The file as a Response, for reading its body as a stream (load.ts), downloading it first if needed. Its bytes
   * were checked when they were stored; if the body turns out the wrong length, the caller drops it (`damaged`). */
  async response(url: string, signal?: AbortSignal): Promise<Response> {
    await this.addToCache(url, undefined, signal);
    const r = await (await this.cache()).match(url);
    if (!r?.body) throw await this.damaged(url);
    return r;
  }

  /** Drops a cached file found damaged, and returns the error the load fails with (the next one downloads it again). */
  async damaged(url: string): Promise<Error> {
    const { name } = this.pinnedFile(url);
    await (await this.cache()).delete(url).catch(() => {});
    return new Error(downloadFailed(`the cached ${name} was damaged, so it was removed`));
  }

  async hasAllKeys(urls: string[]): Promise<boolean> {
    for (const u of urls) if (!(await this.isCached(u))) return false;
    return true;
  }

  async deleteInCache(url: string): Promise<void> {
    await (await this.cache()).delete(url);
  }
}
