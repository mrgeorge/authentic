// @vitest-environment node
// The Firefox build's downloaded weights (src/engine/weights.ts): the pinned URL, and the cache that keeps a file only
// once its size and SHA-256 match.
import { createHash } from "node:crypto";
import { describe, expect, it } from "vitest";
import { HOSTED_WEIGHTS, PINNED, VERIFIED_HEADER, VerifiedCache, hostedUrl, sha256Hex, type PinnedFile } from "../src/engine/weights";
import { DOWNLOAD_SIZE, downloadFailed, engineFailure, isDownloadFailure, loadingTitle } from "../src/shared/wording";

const BASE = "https://huggingface.co/someone/weights/resolve/0123456789abcdef0123456789abcdef01234567/";
const hex = (b: Uint8Array) => createHash("sha256").update(b).digest("hex");
const bytes = (n: number, seed: number) => Uint8Array.from({ length: n }, (_, i) => (i * 31 + seed) & 255);

/** The Cache API, in memory. */
class MemoryCache {
  entries = new Map<string, { body: Uint8Array; headers: Headers }>();
  async match(url: string) {
    const e = this.entries.get(url);
    return e ? new Response(e.body.slice(), { headers: e.headers }) : undefined;
  }
  async put(url: string, r: Response) {
    this.entries.set(url, { body: new Uint8Array(await r.arrayBuffer()), headers: r.headers });
  }
  async delete(url: string) {
    return this.entries.delete(url);
  }
}

/** A weights folder: its files, the pinned list for it, a fake fetch serving it (overridable per file) and a cache. */
function folder(contents: Record<string, Uint8Array>) {
  const files: Record<string, PinnedFile> = {};
  for (const [name, b] of Object.entries(contents)) files[name] = { sha256: hex(b), size: b.length };
  const memory = new MemoryCache();
  const calls: { url: string; init?: RequestInit }[] = [];
  const serve = new Map<string, () => Response>();
  const fakeFetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    calls.push({ url, init });
    const custom = serve.get(url.slice(BASE.length));
    if (custom) return custom();
    const b = contents[url.slice(BASE.length)];
    return b ? new Response(b.slice()) : new Response("not found", { status: 404 });
  }) as typeof fetch;
  const caches = { open: async () => memory } as unknown as CacheStorage;
  const cache = new VerifiedCache(BASE, files, "test-scope", { fetch: fakeFetch, caches });
  return { files, memory, calls, serve, cache };
}

/** A response whose body sends `first` bytes and then fails, as a dropped connection does. */
function cutOff(b: Uint8Array, first: number): Response {
  let sent = false;
  return new Response(
    new ReadableStream<Uint8Array>({
      pull(c) {
        if (!sent) {
          sent = true;
          c.enqueue(b.slice(0, first));
        } else c.error(new TypeError("NetworkError when attempting to fetch resource."));
      },
    }),
  );
}

const files = { "tensor-cache.json": new TextEncoder().encode('{"records":[]}'), "params_shard_0.bin": bytes(5000, 1), "params_shard_1.bin": bytes(300, 2) };

describe("the pinned weights", () => {
  it("come from the repository and commit in webgpu-weights.json", () => {
    expect(PINNED.repo).toBe("mattneligeorge/authentic-v1-webgpu");
    expect(PINNED.commit).toMatch(/^[0-9a-f]{40}$/);
    expect(HOSTED_WEIGHTS).toBe(`https://huggingface.co/mattneligeorge/authentic-v1-webgpu/resolve/${PINNED.commit}/`);
    expect(hostedUrl({ repo: "a/b", commit: "5bc4683c0b388f94605dedf866b66a3940ecb3ea" })).toBe(
      "https://huggingface.co/a/b/resolve/5bc4683c0b388f94605dedf866b66a3940ecb3ea/",
    );
  });

  it("are pinned to a full commit, never a branch", () => {
    expect(() => hostedUrl({ repo: "a/b", commit: "main" })).toThrow(/full commit/);
    expect(() => hostedUrl({ repo: "a/b", commit: "5bc4683" })).toThrow(/full commit/);
    expect(() => hostedUrl({ repo: "../b", commit: PINNED.commit })).toThrow(/full commit/);
  });

  it("list every file the engine reads, each with a SHA-256 and a size", () => {
    for (const f of ["tensor-cache.json", "tokenizer.json", "authentic-model.json", "params_shard_0.bin"]) expect(PINNED.files[f]).toBeDefined();
    for (const f of Object.values(PINNED.files)) {
      expect(f.sha256).toMatch(/^[0-9a-f]{64}$/);
      expect(f.size).toBeGreaterThan(0);
    }
  });

  it("are as big as the wording says", () => {
    const total = Object.values(PINNED.files).reduce((s, f) => s + f.size, 0);
    expect(DOWNLOAD_SIZE).toBe(`${(total / 1e9).toFixed(1)} GB`);
  });
});

describe("VerifiedCache", () => {
  it("hashes as SHA-256", async () => {
    expect(await sha256Hex(new TextEncoder().encode("abc"))).toBe("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  });

  it("downloads every file once, checked and marked, without cookies or the HTTP cache", async () => {
    const f = folder(files);
    const seen: [number, number][] = [];
    expect(await f.cache.ensureAll((done, total) => seen.push([done, total]))).toBe(5000 + 300 + 14);
    expect(seen[0]).toEqual([0, 5314]);
    expect(seen.at(-1)).toEqual([5314, 5314]);
    for (const [name, b] of Object.entries(files)) {
      const e = f.memory.entries.get(BASE + name)!;
      expect(e.body).toEqual(b);
      expect(e.headers.get(VERIFIED_HEADER)).toBe(hex(b));
    }
    for (const c of f.calls) expect(c.init).toMatchObject({ credentials: "omit", cache: "no-store", referrerPolicy: "no-referrer" });
    // the largest first
    expect(f.calls[0].url).toBe(BASE + "params_shard_0.bin");

    // the next load reads the cache and downloads nothing
    const n = f.calls.length;
    expect(await f.cache.ensureAll()).toBe(0);
    expect(await f.cache.hasAllKeys([BASE + "params_shard_0.bin", BASE + "params_shard_1.bin"])).toBe(true);
    expect(await f.cache.fetchWithCache(BASE + "tensor-cache.json", "json")).toEqual({ records: [] });
    expect(new Uint8Array((await f.cache.fetchWithCache(BASE + "params_shard_1.bin", "arraybuffer")) as ArrayBuffer)).toEqual(files["params_shard_1.bin"]);
    expect(f.calls.length).toBe(n);
  });

  it("keeps nothing that doesn't match its SHA-256, and downloads it again on the next try", async () => {
    const f = folder(files);
    const bad = files["params_shard_1.bin"].slice();
    bad[7] ^= 1;
    f.serve.set("params_shard_1.bin", () => new Response(bad));
    const err = await f.cache.ensureAll().catch((e: Error) => e);
    expect(err).toBeInstanceOf(Error);
    expect((err as Error).message).toMatch(/^the model's download from huggingface\.co failed: params_shard_1\.bin doesn't match its pinned SHA-256/);
    expect(isDownloadFailure((err as Error).message)).toBe(true);
    expect(f.memory.entries.has(BASE + "params_shard_1.bin")).toBe(false);
    // what did match is kept; the retry downloads only the rest
    expect(f.memory.entries.has(BASE + "params_shard_0.bin")).toBe(true);
    f.serve.clear();
    const before = f.calls.length;
    expect(await f.cache.ensureAll()).toBeGreaterThan(0);
    expect(f.calls.slice(before).map((c) => c.url)).toEqual([BASE + "params_shard_1.bin"]);
    expect(await f.cache.isCached(BASE + "params_shard_1.bin")).toBe(true);
  });

  it("keeps nothing of a download that is cut off", async () => {
    const f = folder(files);
    f.serve.set("params_shard_0.bin", () => cutOff(files["params_shard_0.bin"], 1000));
    await expect(f.cache.ensureAll()).rejects.toThrow(/failed: params_shard_0\.bin: NetworkError/);
    expect(f.memory.entries.has(BASE + "params_shard_0.bin")).toBe(false);
  });

  it("refuses a file shorter or longer than pinned, or an HTTP error", async () => {
    const f = folder(files);
    f.serve.set("params_shard_0.bin", () => new Response(files["params_shard_0.bin"].slice(0, 4999)));
    await expect(f.cache.addToCache(BASE + "params_shard_0.bin")).rejects.toThrow(/stopped after 4999 of its 5000 bytes/);
    f.serve.set("params_shard_0.bin", () => new Response(bytes(5001, 1)));
    await expect(f.cache.addToCache(BASE + "params_shard_0.bin")).rejects.toThrow(/longer than its pinned 5000 bytes/);
    f.serve.set("params_shard_0.bin", () => new Response("gone", { status: 404 }));
    await expect(f.cache.addToCache(BASE + "params_shard_0.bin")).rejects.toThrow(/params_shard_0\.bin: HTTP 404/);
    expect(f.memory.entries.size).toBe(0);
  });

  it("refuses files that aren't pinned", async () => {
    const f = folder(files);
    await expect(f.cache.fetchWithCache(BASE + "params_shard_9.bin", "arraybuffer")).rejects.toThrow(/not one of the pinned files/);
    await expect(f.cache.fetchWithCache("https://example.com/tensor-cache.json", "json")).rejects.toThrow(/not one of the pinned files/);
    expect(f.calls).toEqual([]);
  });

  it("doesn't trust a cached entry it didn't check, and drops a damaged one", async () => {
    const f = folder(files);
    // put there by something else (say tvmjs's own cache), with no mark: dropped and downloaded again
    f.memory.entries.set(BASE + "params_shard_1.bin", { body: files["params_shard_1.bin"], headers: new Headers() });
    expect(await f.cache.isCached(BASE + "params_shard_1.bin")).toBe(false);
    expect(f.memory.entries.has(BASE + "params_shard_1.bin")).toBe(false);
    await f.cache.ensureAll();
    // marked, but the wrong size on reading: dropped, and the load fails so the next one downloads it again
    const e = f.memory.entries.get(BASE + "params_shard_1.bin")!;
    e.body = e.body.slice(0, 100);
    await expect(f.cache.fetchWithCache(BASE + "params_shard_1.bin", "arraybuffer")).rejects.toThrow(/cached params_shard_1\.bin was damaged/);
    expect(f.memory.entries.has(BASE + "params_shard_1.bin")).toBe(false);
  });

  it("shares one download between concurrent requests for a file", async () => {
    const f = folder(files);
    await Promise.all([f.cache.addToCache(BASE + "params_shard_0.bin"), f.cache.download(BASE + "params_shard_0.bin")]);
    expect(f.calls.length).toBe(1);
  });
});

describe("download wording", () => {
  it("says the first load downloads about 1.1 GB once, then loads from the cache", () => {
    expect(loadingTitle(0.42, true)).toBe(
      "Downloading the model: 42%. Only the first load downloads it (about 1.1 GB); after that it loads from Chrome's cache.",
    );
    expect(loadingTitle(0.42)).toMatch(/^Loading the model onto your GPU: 42%/);
  });

  it("explains a failed download without blaming the GPU", () => {
    const line = engineFailure(downloadFailed("params_shard_3.bin: HTTP 503"), "Mozilla/5.0 (Macintosh)");
    expect(line).toBe("The model's download from huggingface.co failed: params_shard_3.bin: HTTP 503. It tries again with the next post to label.");
  });
});
