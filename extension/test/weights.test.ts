// @vitest-environment node
// The Firefox and Edge builds' downloaded weights (src/engine/weights.ts): the pinned URL, and the cache that keeps a file only
// once its size and SHA-256 match.
import { createHash } from "node:crypto";
import { describe, expect, it } from "vitest";
import { HOSTED_WEIGHTS, PINNED, VERIFIED_HEADER, VerifiedCache, hostedUrl, sha256Hex, type DownloadPolicy, type PinnedFile } from "../src/engine/weights";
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

type Serve = (init: RequestInit | undefined, n: number) => Response | Promise<Response>;

/** The range a request asks for ("bytes=1000-" gives 1000), or 0. */
const rangeFrom = (init?: RequestInit) => Number(/^bytes=(\d+)-$/.exec(new Headers(init?.headers).get("range") ?? "")?.[1] ?? 0);

/** A file served as Hugging Face does: the whole of it (200), or the rest from a Range request (206). */
function served(b: Uint8Array, init?: RequestInit): Response {
  const from = rangeFrom(init);
  if (!from) return new Response(b.slice());
  return new Response(b.slice(from), { status: 206, headers: { "content-range": `bytes ${from}-${b.length - 1}/${b.length}` } });
}

/** A weights folder: its files, the pinned list for it, a fake server for it (overridable per file: `serve` gets
 * the request and how many times that file was asked for before), and a cache. Downloads don't wait between tries,
 * and give up on a try after 50 ms without bytes. */
function folder(contents: Record<string, Uint8Array>, policy: Partial<DownloadPolicy> = { tries: 3, backoffMs: 0, stallMs: 50 }, alloc?: (n: number) => Uint8Array<ArrayBuffer>) {
  const files: Record<string, PinnedFile> = {};
  for (const [name, b] of Object.entries(contents)) files[name] = { sha256: hex(b), size: b.length };
  const memory = new MemoryCache();
  const calls: { url: string; init?: RequestInit }[] = [];
  const serve = new Map<string, Serve>();
  const fakeFetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const name = url.slice(BASE.length);
    const n = calls.filter((c) => c.url === url).length;
    calls.push({ url, init });
    const custom = serve.get(name);
    if (custom) return custom(init, n);
    const b = contents[name];
    return b ? served(b, init) : new Response("not found", { status: 404 });
  }) as typeof fetch;
  const caches = { open: async () => memory } as unknown as CacheStorage;
  const cache = new VerifiedCache(BASE, files, "test-scope", { fetch: fakeFetch, caches, alloc, ...policy });
  return { files, memory, calls, serve, cache };
}

/** A body that sends `first` bytes and then fails, as a dropped connection does (or, with `hang`, never sends more
 * and never ends, as a stalled one does). */
function cutOff(b: Uint8Array, first: number, opts: { hang?: boolean; status?: number; headers?: HeadersInit } = {}): Response {
  let sent = false;
  return new Response(
    new ReadableStream<Uint8Array>({
      pull(c) {
        if (!sent) {
          sent = true;
          c.enqueue(b.slice(0, first));
        } else if (opts.hang) return new Promise(() => {});
        else c.error(new TypeError("Error in input stream"));
      },
    }),
    { status: opts.status ?? 200, headers: opts.headers },
  );
}

/** The bytes `onBytes`-style progress adds up to for one file's download. */
async function downloadCounting(cache: VerifiedCache, url: string): Promise<number> {
  let total = 0;
  await cache.download(url, undefined, (n) => (total += n));
  return total;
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

  it("resumes a download that is cut off from where it stopped, with a Range request", async () => {
    const f = folder(files);
    const b = files["params_shard_0.bin"];
    f.serve.set("params_shard_0.bin", (init, n) => (n === 0 ? cutOff(b, 1000) : served(b, init)));
    expect(await downloadCounting(f.cache, BASE + "params_shard_0.bin")).toBe(5000);
    expect(f.calls.map((c) => new Headers(c.init?.headers).get("range"))).toEqual([null, "bytes=1000-"]);
    expect(f.memory.entries.get(BASE + "params_shard_0.bin")!.body).toEqual(b);
  });

  it("keeps resuming while each try brings more, however many tries that takes", async () => {
    const f = folder(files, { tries: 2, backoffMs: 0, stallMs: 50 });
    const b = files["params_shard_0.bin"];
    // the connection drops after every 700 bytes
    f.serve.set("params_shard_0.bin", (init) => {
      const from = rangeFrom(init);
      const rest = b.slice(from);
      const headers = from ? { "content-range": `bytes ${from}-${b.length - 1}/${b.length}` } : undefined;
      return rest.length > 700 ? cutOff(rest, 700, { status: from ? 206 : 200, headers }) : served(b, init);
    });
    await f.cache.download(BASE + "params_shard_0.bin");
    expect(f.calls.length).toBe(8);
    expect(await f.cache.isCached(BASE + "params_shard_0.bin")).toBe(true);
  });

  it("gives up on a try that stalls, and resumes", async () => {
    const f = folder(files);
    const b = files["params_shard_0.bin"];
    f.serve.set("params_shard_0.bin", (init, n) => (n === 0 ? cutOff(b, 1000, { hang: true }) : served(b, init)));
    expect(await downloadCounting(f.cache, BASE + "params_shard_0.bin")).toBe(5000);
    expect(f.calls.length).toBe(2);
    // the stalled try's fetch was aborted
    expect(f.calls[0].init?.signal?.aborted).toBe(true);
  });

  it("gives up on a request that never answers, even if it ignores the abort", async () => {
    const f = folder(files);
    f.serve.set("params_shard_1.bin", (init, n) => (n === 0 ? new Promise<Response>(() => {}) : served(files["params_shard_1.bin"], init)));
    await f.cache.download(BASE + "params_shard_1.bin");
    expect(f.calls.length).toBe(2);
  });

  it("fails the load after the tries in a row that bring nothing, keeping nothing", async () => {
    const f = folder(files);
    f.serve.set("params_shard_0.bin", (_, n) => (n === 0 ? cutOff(files["params_shard_0.bin"], 1000) : new Promise<Response>(() => {})));
    await expect(f.cache.download(BASE + "params_shard_0.bin")).rejects.toThrow(
      /^the model's download from huggingface\.co failed: params_shard_0\.bin: no data for 0 s \(3 tries without progress\)$/,
    );
    expect(f.calls.length).toBe(4); // the try that brought 1000 bytes, then 3 that brought none
    expect(f.memory.entries.has(BASE + "params_shard_0.bin")).toBe(false);
  });

  it("starts over from byte 0 when the server ignores the range, counting the progress back", async () => {
    const f = folder(files);
    const b = files["params_shard_0.bin"];
    f.serve.set("params_shard_0.bin", (_, n) => (n === 0 ? cutOff(b, 1000) : new Response(b.slice())));
    const steps: number[] = [];
    await f.cache.download(BASE + "params_shard_0.bin", undefined, (n) => steps.push(n));
    expect(steps).toContain(-1000);
    expect(steps.reduce((a, n) => a + n, 0)).toBe(5000);
    expect(f.memory.entries.get(BASE + "params_shard_0.bin")!.body).toEqual(b);
  });

  it("starts over when the server sends a different range", async () => {
    const f = folder(files);
    const b = files["params_shard_0.bin"];
    f.serve.set("params_shard_0.bin", (init, n) =>
      n === 0 ? cutOff(b, 1000) : n === 1 ? new Response(b.slice(500), { status: 206, headers: { "content-range": "bytes 500-4999/5000" } }) : served(b, init),
    );
    await f.cache.download(BASE + "params_shard_0.bin");
    expect(new Headers(f.calls[2].init?.headers).get("range")).toBeNull();
    expect(await f.cache.isCached(BASE + "params_shard_0.bin")).toBe(true);
  });

  it("downloads a resumed file once more in one go when its pieces don't match, then gives up", async () => {
    const f = folder(files);
    const b = files["params_shard_0.bin"];
    const bad = b.slice();
    bad[3000] ^= 1;
    // a cut, then a resumed tail that is wrong; then the whole file, right
    f.serve.set("params_shard_0.bin", (init, n) => (n === 0 ? cutOff(b, 1000) : n === 1 ? served(bad, init) : served(b, init)));
    await f.cache.download(BASE + "params_shard_0.bin");
    expect(f.calls.length).toBe(3);
    expect(await f.cache.isCached(BASE + "params_shard_0.bin")).toBe(true);

    // and when the whole file is wrong too, the load fails
    const g = folder(files);
    g.serve.set("params_shard_0.bin", (init, n) => (n === 0 ? cutOff(b, 1000) : served(bad, init)));
    await expect(g.cache.download(BASE + "params_shard_0.bin")).rejects.toThrow(/doesn't match its pinned SHA-256/);
    expect(g.calls.length).toBe(3);
    expect(g.memory.entries.size).toBe(0);
  });

  it("shows both hashes in full when a file doesn't match", async () => {
    const f = folder(files);
    const bad = files["params_shard_1.bin"].slice();
    bad[7] ^= 1;
    f.serve.set("params_shard_1.bin", () => new Response(bad));
    const err = (await f.cache.download(BASE + "params_shard_1.bin").catch((e: Error) => e)) as Error;
    expect(err.message).toContain(`(got ${hex(bad)}, want ${hex(files["params_shard_1.bin"])})`);
    expect(f.calls.length).toBe(1); // a whole file that doesn't match isn't tried again in this load
  });

  it("retries a busy server, but not a missing file", async () => {
    const f = folder(files);
    f.serve.set("params_shard_1.bin", (init, n) => (n === 0 ? new Response("busy", { status: 503 }) : served(files["params_shard_1.bin"], init)));
    await f.cache.download(BASE + "params_shard_1.bin");
    expect(f.calls.length).toBe(2);
    f.serve.set("params_shard_0.bin", () => new Response("gone", { status: 404 }));
    await expect(f.cache.download(BASE + "params_shard_0.bin")).rejects.toThrow(/params_shard_0\.bin: HTTP 404$/);
    expect(f.calls.filter((c) => c.url.endsWith("params_shard_0.bin")).length).toBe(1);
  });

  it("refuses a file that is always shorter or longer than pinned", async () => {
    const f = folder(files);
    f.serve.set("params_shard_0.bin", () => new Response(files["params_shard_0.bin"].slice(0, 4999)));
    await expect(f.cache.download(BASE + "params_shard_0.bin")).rejects.toThrow(/without progress/);
    f.serve.set("params_shard_0.bin", () => new Response(bytes(5001, 1)));
    await expect(f.cache.download(BASE + "params_shard_0.bin")).rejects.toThrow(/longer than its pinned 5000 bytes \(3 tries without progress\)/);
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

  it("serves a checked file as a stream, and drops one the loader finds damaged", async () => {
    const f = folder(files);
    await f.cache.ensureAll();
    const r = await f.cache.response(BASE + "params_shard_1.bin");
    expect(new Uint8Array(await r.arrayBuffer())).toEqual(files["params_shard_1.bin"]);
    const e = await f.cache.damaged(BASE + "params_shard_1.bin");
    expect(e.message).toMatch(/cached params_shard_1\.bin was damaged, so it was removed/);
    expect(f.memory.entries.has(BASE + "params_shard_1.bin")).toBe(false);
    await expect(f.cache.response(BASE + "params_shard_9.bin")).rejects.toThrow(/not one of the pinned files/);
  });

  it("gathers each worker's files in one buffer it reuses, grown to the largest file it gets", async () => {
    // seven files and four workers: the four largest take the four buffers, and the three smaller ones reuse them
    const sizes = [900, 700, 650, 600, 500, 120, 30];
    const contents = Object.fromEntries(sizes.map((n, i) => [`params_shard_${i}.bin`, bytes(n, i + 7)]));
    const allocated: number[] = [];
    const f = folder(contents, undefined, (n) => (allocated.push(n), new Uint8Array(n)));
    await f.cache.ensureAll();
    expect(allocated.sort((a, b) => b - a)).toEqual([900, 700, 650, 600]);
    // every file kept with its own bytes, though later files were gathered over earlier ones
    for (const [name, b] of Object.entries(contents)) {
      const e = f.memory.entries.get(BASE + name)!;
      expect(e.body).toEqual(b);
      expect(e.headers.get(VERIFIED_HEADER)).toBe(hex(b));
    }
    // a file on its own, outside ensureAll, gets a buffer of its exact size
    f.memory.entries.clear();
    allocated.length = 0;
    await f.cache.download(BASE + "params_shard_5.bin");
    expect(allocated).toEqual([120]);
    expect(f.memory.entries.get(BASE + "params_shard_5.bin")!.body).toEqual(contents["params_shard_5.bin"]);
  });

  it("reads a byte stream into one buffer it hands back, not a new one per piece", async () => {
    // a body that, like Safari's and Chrome's fetch, is a byte stream: it fills the reader's buffer in pieces
    const b = bytes(3_000_000, 5);
    const given: number[] = [];
    let at = 0;
    const body = new ReadableStream({
      type: "bytes",
      pull(c) {
        const view = c.byobRequest?.view;
        if (!view) throw new Error("expected a BYOB read");
        given.push(view.byteLength);
        const n = Math.min(400_000, view.byteLength, b.length - at);
        new Uint8Array(view.buffer, view.byteOffset, n).set(b.subarray(at, at + n));
        at += n;
        c.byobRequest!.respond(n);
        if (at === b.length) c.close();
      },
    });
    const f = folder({ "params_shard_0.bin": b });
    f.serve.set("params_shard_0.bin", () => new Response(body));
    await f.cache.ensureAll();
    expect(f.memory.entries.get(BASE + "params_shard_0.bin")!.body).toEqual(b);
    // every read offered the whole 1 MB buffer back
    expect(given.length).toBe(Math.ceil(b.length / 400_000));
    expect(new Set(given)).toEqual(new Set([1 << 20]));
  });

  it("resumes a cut-off file in a reused buffer without the bytes of the file before it", async () => {
    // four larger files fill the four buffers; the fifth reuses one of them, and its first try is cut off and resumed
    const contents = Object.fromEntries([800, 700, 650, 600].map((n, i) => [`params_shard_${i}.bin`, bytes(n, i + 3)]));
    const small = bytes(500, 9);
    const f = folder({ ...contents, "params_shard_4.bin": small }, undefined, (n) => new Uint8Array(n).fill(0xee));
    f.serve.set("params_shard_4.bin", (init, n) => (n === 0 ? cutOff(small, 200) : served(small, init)));
    await f.cache.ensureAll();
    expect(f.memory.entries.get(BASE + "params_shard_4.bin")!.body).toEqual(small);
    expect(rangeFrom(f.calls.filter((c) => c.url.endsWith("params_shard_4.bin"))[1].init)).toBe(200);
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
      "Downloading the model: 42%. Only the first load downloads it (about 1.1 GB); after that it loads from the browser's cache.",
    );
    expect(loadingTitle(0.42)).toMatch(/^Loading the model onto your GPU: 42%/);
  });

  it("explains a failed download without blaming the GPU", () => {
    const line = engineFailure(downloadFailed("params_shard_3.bin: HTTP 503"), "Mozilla/5.0 (Macintosh)");
    expect(line).toBe("The model's download from huggingface.co failed: params_shard_3.bin: HTTP 503. It tries again with the next post to label.");
  });
});
