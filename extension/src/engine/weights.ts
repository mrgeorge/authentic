// The Firefox build's weights: downloaded on first use from Hugging Face, since Mozilla's add-on store takes packages
// of at most 200 MB and the 4-bit weights are 1.1 GB. They come from one pinned commit of the repository in
// webgpu-weights.json, which also holds every file's SHA-256 and size. A file is kept in the browser's cache (the
// Cache API) only once it has its exact size and SHA-256, and each entry is marked with the SHA-256 it was checked
// against; an entry without the right mark is dropped and downloaded again. So a download that is cut off, or bytes
// that don't match, are never kept or used. Chrome's builds carry the weights inside the package and don't use this.

import pinned from "./webgpu-weights.json";
import { downloadFailed, isDownloadFailure } from "../shared/wording";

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

/** SHA-256 of some bytes, as lowercase hex. */
export async function sha256Hex(data: BufferSource): Promise<string> {
  const d = new Uint8Array(await crypto.subtle.digest("SHA-256", data));
  return Array.from(d, (b) => b.toString(16).padStart(2, "0")).join("");
}

/** A response's body, which must be exactly `size` bytes; `onBytes` hears of each piece as it arrives. */
async function readExactly(r: Response, size: number, name: string, onBytes: (n: number) => void): Promise<Uint8Array<ArrayBuffer>> {
  const out = new Uint8Array(size);
  let n = 0;
  const add = (piece: Uint8Array) => {
    if (n + piece.length > size) throw new Error(downloadFailed(`${name} is longer than its pinned ${size} bytes`));
    out.set(piece, n);
    n += piece.length;
    onBytes(piece.length);
  };
  if (!r.body) {
    add(new Uint8Array(await r.arrayBuffer()));
  } else {
    const reader = r.body.getReader();
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        add(value);
      }
    } catch (e) {
      reader.cancel().catch(() => {});
      throw e;
    }
  }
  if (n !== size) throw new Error(downloadFailed(`${name} stopped after ${n} of its ${size} bytes`));
  return out;
}

const message = (e: unknown) => String((e as Error)?.message ?? e);

/**
 * tvmjs's artifact cache (fetchTensorCache's `artifactCache`) for the pinned weights, which also serves the engine's
 * JSON files. It refuses any file webgpu-weights.json doesn't list.
 */
export class VerifiedCache {
  private open?: Promise<Cache>;
  private pending = new Map<string, Promise<void>>();

  constructor(
    readonly base: string,
    readonly files: Record<string, PinnedFile>,
    private scope: string,
    private io: { fetch: typeof fetch; caches: CacheStorage } = { fetch: (...a) => fetch(...a), caches },
  ) {}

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
    if (r.headers.get(VERIFIED_HEADER) === want.sha256) return true;
    await cache.delete(url);
    return false;
  }

  /** Downloads one file and keeps it only if its size and SHA-256 match. Concurrent calls for a file share one
   * download. */
  download(url: string, signal?: AbortSignal, onBytes: (n: number) => void = () => {}): Promise<void> {
    let p = this.pending.get(url);
    if (!p) {
      p = this.fetchChecked(url, signal, onBytes).finally(() => this.pending.delete(url));
      this.pending.set(url, p);
    }
    return p;
  }

  private async fetchChecked(url: string, signal: AbortSignal | undefined, onBytes: (n: number) => void) {
    const { name, want } = this.pinnedFile(url);
    const cache = await this.cache();
    await cache.delete(url); // whatever was there is not trusted
    let bytes: Uint8Array<ArrayBuffer>;
    try {
      // no cookies or referrer go to Hugging Face, and the HTTP cache doesn't keep a second copy
      const r = await this.io.fetch(url, { signal, credentials: "omit", referrerPolicy: "no-referrer", cache: "no-store" });
      if (!r.ok) throw new Error(downloadFailed(`${name}: HTTP ${r.status}`));
      bytes = await readExactly(r, want.size, name, onBytes);
    } catch (e) {
      throw isDownloadFailure(message(e)) ? e : new Error(downloadFailed(`${name}: ${message(e)}`));
    }
    const got = await sha256Hex(bytes);
    if (got !== want.sha256) {
      throw new Error(downloadFailed(`${name} doesn't match its pinned SHA-256 (got ${got.slice(0, 12)}…, want ${want.sha256.slice(0, 12)}…), so it wasn't kept`));
    }
    const headers = { "content-type": "application/octet-stream", "content-length": String(want.size), [VERIFIED_HEADER]: got };
    try {
      await cache.put(url, new Response(bytes, { headers }));
    } catch (e) {
      await cache.delete(url).catch(() => {});
      throw new Error(downloadFailed(`${name} could not be stored in the browser's cache: ${message(e)}`));
    }
  }

  /**
   * Downloads every pinned file the cache doesn't hold yet, `PARALLEL` at a time, largest first. `onProgress` hears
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
      for (let name; !failed && (name = missing.shift()) !== undefined; ) {
        try {
          await this.download(this.base + name, signal, (n) => onProgress((done += n), total));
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

  async hasAllKeys(urls: string[]): Promise<boolean> {
    for (const u of urls) if (!(await this.isCached(u))) return false;
    return true;
  }

  async deleteInCache(url: string): Promise<void> {
    await (await this.cache()).delete(url);
  }
}
