import { describe, expect, it } from "vitest";
import { ShardWriter, WrongLength, bf16ToF32, pieces, tensorBytes, type Shard, type TensorRecord, type TensorSink } from "../src/engine/load";

/** A seeded random number generator (mulberry32), so a failure can be run again. */
function rng(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A shard laid out as tensor-cache.json would list it: records back to back, each `format` f32-to-bf16. */
function shardOf(specs: { name: string; shape: number[]; dtype: string }[], dataPath = "params_shard_0.bin"): Shard {
  let at = 0;
  const records: TensorRecord[] = specs.map((s) => {
    const full = tensorBytes(s);
    const nbytes = s.dtype === "float32" ? full / 2 : full;
    const r = { ...s, format: "f32-to-bf16", nbytes, byteOffset: at };
    at += nbytes;
    return r;
  });
  return { dataPath, nbytes: at, records };
}

const bytesOf = (n: number, next: () => number) => Uint8Array.from({ length: n }, () => Math.floor(next() * 256));

/** What tvmjs's decode puts on the GPU for a record (ArrayDecodeStorage): float32 widened from bfloat16 (u16 << 16),
 * anything else as it is. Written independently of bf16ToF32, with typed arrays. */
function decoded(r: TensorRecord, data: Uint8Array): Uint8Array {
  const stored = data.slice(r.byteOffset, r.byteOffset + r.nbytes);
  if (r.dtype !== "float32") return stored;
  const u16 = new Uint16Array(stored.buffer);
  return new Uint8Array(Uint32Array.from(u16, (v) => v << 16).buffer);
}

/** A sink that keeps what it is given, and checks the rules writes must follow. */
function memorySink() {
  const tensors = new Map<string, Uint8Array>();
  const log: string[] = [];
  const sink: TensorSink<{ rec: TensorRecord; bytes: Uint8Array; closed: boolean }> = {
    open(rec) {
      log.push(`open ${rec.name}`);
      return { rec, bytes: new Uint8Array(tensorBytes(rec)).fill(0xee), closed: false };
    },
    write(t, offset, bytes) {
      expect(t.closed).toBe(false);
      expect(offset % 4).toBe(0);
      expect(bytes.length % 4).toBe(0);
      expect(offset + bytes.length).toBeLessThanOrEqual(t.bytes.length);
      t.bytes.set(bytes, offset);
    },
    close(rec, t) {
      log.push(`close ${rec.name}`);
      t.closed = true;
      tensors.set(rec.name, t.bytes);
    },
  };
  return { sink, tensors, log };
}

/** A shard like v1's: uint32 quantized weights, float16 scales, and float32 tensors stored as bfloat16, of sizes
 * that aren't multiples of 4 stored. */
const SPECS = [
  { name: "q_weight", shape: [37, 12], dtype: "uint32" },
  { name: "norm", shape: [33], dtype: "float32" }, // 66 bytes stored
  { name: "q_scale", shape: [37, 6], dtype: "float16" },
  { name: "a_log", shape: [5], dtype: "float32" }, // 10 bytes stored
  { name: "bias", shape: [1000], dtype: "float32" },
  { name: "q_weight2", shape: [300, 4], dtype: "uint32" },
];

describe("bf16ToF32", () => {
  it("makes each bfloat16 the top half of a float32", () => {
    const bf = new Uint16Array([0x3f80, 0xc000, 0x0000, 0x7f80, 0x0001]); // 1, -2, 0, inf, a subnormal
    const f = new Float32Array(bf16ToF32(new Uint8Array(bf.buffer)).buffer);
    expect(Array.from(f.slice(0, 4))).toEqual([1, -2, 0, Infinity]);
    expect(new Uint32Array(f.buffer)[4]).toBe(0x00010000);
  });

  it("refuses an odd number of bytes", () => {
    expect(() => bf16ToF32(new Uint8Array(3))).toThrow(/whole number/);
  });
});

describe("ShardWriter", () => {
  it("writes every tensor as tvmjs's decode would, whatever size the pieces come in", () => {
    const next = rng(7);
    const shard = shardOf(SPECS);
    const data = bytesOf(shard.nbytes, next);
    for (const stagingBytes of [4, 8, 64, 1024, 1 << 16]) {
      for (let trial = 0; trial < 20; trial++) {
        const { sink, tensors, log } = memorySink();
        const w = new ShardWriter(shard, new Uint8Array(stagingBytes), sink);
        const most = 1 + Math.floor(next() * 3000);
        for (let at = 0; at < data.length; ) {
          const n = Math.min(data.length - at, Math.floor(next() * most)); // pieces of 0 bytes too
          w.push(data.slice(at, at + n));
          at += n;
        }
        w.finish();
        expect(log).toEqual(SPECS.flatMap((s) => [`open ${s.name}`, `close ${s.name}`]));
        for (const r of shard.records) expect(tensors.get(r.name), r.name).toEqual(decoded(r, data));
        expect(w.bytesWritten).toBe(SPECS.reduce((n, s) => n + tensorBytes(s), 0));
      }
    }
  });

  it("splits a tensor larger than the staging buffer into writes of at most its size", () => {
    const shard = shardOf([{ name: "w", shape: [1000], dtype: "uint32" }, { name: "f", shape: [300], dtype: "float32" }]);
    const data = bytesOf(shard.nbytes, rng(3));
    const writes: [string, number, number][] = [];
    const { sink } = memorySink();
    const w = new ShardWriter(shard, new Uint8Array(256), {
      ...sink,
      write(t, offset, bytes) {
        writes.push([t.rec.name, offset, bytes.length]);
        sink.write(t, offset, bytes);
      },
    });
    w.push(data);
    w.finish();
    expect(writes.filter(([n]) => n === "w")).toEqual(Array.from({ length: 16 }, (_, i) => ["w", i * 256, i < 15 ? 256 : 4000 - 15 * 256]));
    expect(writes.filter(([n]) => n === "f").map(([, , n]) => n)).toEqual([256, 256, 256, 256, 176]);
  });

  it("reuses the staging buffer for every write", () => {
    const shard = shardOf(SPECS);
    const staging = new Uint8Array(64);
    const { sink } = memorySink();
    const seen = new Set<ArrayBufferLike>();
    const w = new ShardWriter(shard, staging, {
      ...sink,
      write(t, offset, bytes) {
        if (t.rec.dtype !== "float32") seen.add(bytes.buffer);
        sink.write(t, offset, bytes);
      },
    });
    w.push(bytesOf(shard.nbytes, rng(1)));
    w.finish();
    expect([...seen]).toEqual([staging.buffer]);
  });

  it("fails a shard that stops short or runs long, as a WrongLength", () => {
    const shard = shardOf(SPECS);
    const data = bytesOf(shard.nbytes, rng(5));
    const short = new ShardWriter(shard, new Uint8Array(64), memorySink().sink);
    short.push(data.subarray(0, data.length - 2));
    expect(() => short.finish()).toThrow(WrongLength);
    expect(() => short.finish()).toThrow(/stopped after \d+ of its \d+ bytes/);
    const long = new ShardWriter(shard, new Uint8Array(64), memorySink().sink);
    long.push(data);
    expect(() => long.push(new Uint8Array(1))).toThrow(WrongLength);
  });

  it("refuses a layout that doesn't fit before writing anything", () => {
    const { sink, log } = memorySink();
    const bad = (change: (s: Shard) => void) => {
      const s = shardOf(SPECS);
      change(s);
      return () => new ShardWriter(s, new Uint8Array(64), sink);
    };
    expect(bad((s) => (s.records[2].byteOffset += 4))).toThrow(/starts at/);
    expect(bad((s) => (s.nbytes += 4))).toThrow(/add up to/);
    expect(bad((s) => (s.records[0].shape = [37, 13]))).toThrow(/not the 1924 its shape and dtype take/);
    expect(bad((s) => (s.records[1].format = "raw"))).toThrow(/not the 132/); // a float32 stored whole would be 132 bytes
    expect(bad((s) => (s.records[0].format = "f32-to-e4m3"))).toThrow(/can't read/);
    expect(bad((s) => (s.records[0].dtype = "float8"))).toThrow(/dtype float8/);
    const odd = shardOf([{ name: "b", shape: [3], dtype: "uint8" }]);
    expect(() => new ShardWriter(odd, new Uint8Array(64), sink)).toThrow(/multiple of 4/);
    expect(() => new ShardWriter(shardOf(SPECS), new Uint8Array(6), sink)).toThrow(/staging/);
    expect(log).toEqual([]);
  });

  it("finishes empty tensors, including one at the end of the shard", () => {
    const shard = shardOf([
      { name: "a", shape: [0], dtype: "uint32" },
      { name: "b", shape: [2], dtype: "uint32" },
      { name: "c", shape: [0, 4], dtype: "float32" },
    ]);
    const { sink, tensors, log } = memorySink();
    const w = new ShardWriter(shard, new Uint8Array(64), sink);
    w.push(Uint8Array.of(1, 2, 3, 4, 5, 6, 7, 8));
    w.finish();
    expect(log).toEqual(["open a", "close a", "open b", "close b", "open c", "close c"]);
    expect(tensors.get("b")).toEqual(Uint8Array.of(1, 2, 3, 4, 5, 6, 7, 8));
  });
});

describe("pieces", () => {
  const data = bytesOf(10_000, rng(9));
  const chunked = (type?: "bytes") =>
    new ReadableStream<Uint8Array>({
      type,
      start(c) {
        for (let a = 0; a < data.length; a += 777) c.enqueue(data.slice(a, a + 777));
        c.close();
      },
    } as UnderlyingDefaultSource<Uint8Array>);
  const collect = async (body: ReadableStream<Uint8Array>, size?: number) => {
    const out: number[] = [];
    const buffers = new Set<ArrayBufferLike>();
    for await (const p of pieces(body, size)) {
      out.push(...p);
      buffers.add(p.buffer);
    }
    return { bytes: Uint8Array.from(out), buffers: buffers.size };
  };

  it("reads a byte stream into one reused buffer", async () => {
    const r = await collect(chunked("bytes"), 1000);
    expect(r.bytes).toEqual(data);
    // the buffer is transferred on each read, so it is a new ArrayBuffer object each time; its size never grows
    for await (const p of pieces(chunked("bytes"), 1000)) expect(p.buffer.byteLength).toBe(1000);
  });

  it("reads any other stream as it comes", async () => {
    expect((await collect(chunked())).bytes).toEqual(data);
  });

  it("reads a Response's body", async () => {
    expect((await collect(new Response(data).body!)).bytes).toEqual(data);
  });

  it("cancels the rest of the body when the reader stops early", async () => {
    for (const type of ["bytes", undefined] as const) {
      let canceled = false;
      const body = new ReadableStream<Uint8Array>({
        type,
        pull(c) {
          c.enqueue(new Uint8Array(100));
        },
        cancel() {
          canceled = true;
        },
      } as UnderlyingDefaultSource<Uint8Array>);
      for await (const _ of pieces(body)) break;
      expect(canceled, String(type)).toBe(true);
    }
  });
});
