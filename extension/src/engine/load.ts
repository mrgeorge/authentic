// Loading the weights onto the GPU, a shard at a time, as a stream. tvmjs's own loader (fetchTensorCache) reads each
// shard into an ArrayBuffer, slices out a copy of every tensor, and copies that again into the WebAssembly heap before
// it goes to the GPU. Those copies are garbage the moment a tensor is on the GPU, but a browser need not collect them
// quickly. Safari didn't, when we tried an experimental Safari build (since dropped): loading the 1 GB of weights took
// its extension page past 4 GB (2.7 GB of it ArrayBuffers), where WebKit kills a page. Every browser loads this way,
// for a lower peak. Here a shard's bytes go from the response's stream into one reused staging buffer, and from there
// to the GPU (writeBuffer copies them when it is called), so the page holds little more than the staging buffer and the
// stream's pieces in flight. The tensors and their names end up in tvmjs's tensor cache, as fetchTensorCache leaves
// them, and their bytes are the same: tvmjs's decode (ArrayDecodeStorage in TVM's web/emcc/wasm_runtime.cc) widens a
// float32 tensor stored as bfloat16 and copies every other tensor as it is.

/** A tensor of a shard, as tensor-cache.json lists it. */
export interface TensorRecord {
  name: string;
  shape: number[];
  dtype: string;
  /** "raw", or "f32-to-bf16": a float32 tensor stored as bfloat16 (a dtype other than float32 is stored as is). */
  format: string;
  /** Its size in the shard. */
  nbytes: number;
  byteOffset: number;
}

/** A params_shard_*.bin file, as tensor-cache.json lists it. */
export interface Shard {
  dataPath: string;
  nbytes: number;
  records: TensorRecord[];
}

/** tensor-cache.json. */
export interface TensorCacheList {
  metadata?: Record<string, unknown>;
  records: Shard[];
}

/** Where the tensors go: `open` makes a record's tensor, `write` puts bytes in it at an offset (a multiple of 4,
 * and so is their length, as WebGPU's writeBuffer requires), and `close` finishes it once all its bytes are
 * written. The bytes passed to `write` are only good during the call. */
export interface TensorSink<T> {
  open(rec: TensorRecord): T;
  write(tensor: T, offset: number, bytes: Uint8Array): void;
  close(rec: TensorRecord, tensor: T): void;
}

/** Bytes per element of the dtypes a tensor cache can hold. */
const DTYPE_BYTES: Record<string, number> = {
  float16: 2,
  bfloat16: 2,
  float32: 4,
  float64: 8,
  int8: 1,
  uint8: 1,
  int16: 2,
  uint16: 2,
  int32: 4,
  uint32: 4,
  int64: 8,
  uint64: 8,
};

/** Whether a record is stored as bfloat16 but is float32 on the GPU (tvmjs's decode_storage). */
const widened = (r: TensorRecord) => r.format === "f32-to-bf16" && r.dtype === "float32";

/** A tensor's size on the GPU. */
export function tensorBytes(r: Pick<TensorRecord, "name" | "shape" | "dtype">): number {
  const size = DTYPE_BYTES[r.dtype];
  if (!size) throw new Error(`${r.name}: dtype ${r.dtype} is not one this loader knows`);
  return r.shape.reduce((a, b) => a * b, 1) * size;
}

/** bfloat16 values, little-endian, as float32 bytes: each value is the top half of its float32. */
export function bf16ToF32(bytes: Uint8Array): Uint8Array {
  if (bytes.length % 2) throw new Error(`${bytes.length} bytes of bfloat16 is not a whole number of values`);
  const out = new Uint8Array(bytes.length * 2);
  for (let i = 0, o = 0; i < bytes.length; i += 2, o += 4) {
    out[o + 2] = bytes[i];
    out[o + 3] = bytes[i + 1];
  }
  return out;
}

/** A shard whose bytes are fewer or more than tensor-cache.json says: a damaged copy. */
export class WrongLength extends Error {}

/**
 * Takes a shard's bytes in pieces of any size (`push`) and writes its tensors to `sink`: through `staging`, a
 * buffer reused for every write, so each write is at most its length. The few float32 tensors stored as bfloat16
 * are small (at most 1 MB in v1's weights), and are gathered whole and widened before they are written. The
 * constructor checks the shard's layout first, so a tensor-cache.json that doesn't fit the model fails before any
 * byte is written.
 */
export class ShardWriter<T> {
  private at = 0; // bytes of the shard taken so far
  private rec = 0; // the record being filled
  private tensor: T | null = null;
  private written = 0; // bytes of the current tensor written to it
  private fill = 0; // bytes waiting in `staging`
  private whole: Uint8Array | null = null; // a widened record's stored bytes, gathered whole
  /** Bytes written to the sink so far. */
  bytesWritten = 0;

  constructor(
    private shard: Shard,
    private staging: Uint8Array,
    private sink: TensorSink<T>,
  ) {
    if (staging.length % 4 || !staging.length) throw new Error("the staging buffer's length must be a positive multiple of 4");
    const where = shard.dataPath;
    let at = 0;
    for (const r of shard.records) {
      if (r.format !== "raw" && r.format !== "f32-to-bf16") throw new Error(`${where}: ${r.name} has format ${r.format}, which this loader can't read`);
      if (r.byteOffset !== at) throw new Error(`${where}: ${r.name} starts at ${r.byteOffset}, not right after the tensor before it (${at})`);
      const want = tensorBytes(r);
      const stored = widened(r) ? r.nbytes * 2 : r.nbytes;
      if (stored !== want) throw new Error(`${where}: ${r.name} has ${r.nbytes} bytes, not the ${widened(r) ? want / 2 : want} its shape and dtype take`);
      if (want % 4) throw new Error(`${where}: ${r.name} has ${want} bytes, which the GPU can't be given (not a multiple of 4)`);
      at += r.nbytes;
    }
    if (at !== shard.nbytes) throw new Error(`${where}: its tensors add up to ${at} bytes, not its ${shard.nbytes}`);
  }

  /** The next bytes of the shard. */
  push(bytes: Uint8Array): void {
    let i = 0;
    while (i < bytes.length) {
      const r = this.shard.records[this.rec];
      if (!r) throw new WrongLength(`${this.shard.dataPath} is longer than its ${this.shard.nbytes} bytes`);
      this.begin(r);
      const left = r.byteOffset + r.nbytes - this.at; // bytes of this record still to come
      if (this.whole) {
        const n = Math.min(left, bytes.length - i);
        this.whole.set(bytes.subarray(i, i + n), r.nbytes - left);
        i += n;
        this.at += n;
      } else {
        const n = Math.min(left, bytes.length - i, this.staging.length - this.fill);
        this.staging.set(bytes.subarray(i, i + n), this.fill);
        this.fill += n;
        i += n;
        this.at += n;
        if (this.fill === this.staging.length) this.flush();
      }
      if (this.at === r.byteOffset + r.nbytes) this.end(r);
    }
  }

  /** Checks that the whole shard came, and finishes any empty tensors at its end. */
  finish(): void {
    if (this.at !== this.shard.nbytes) throw new WrongLength(`${this.shard.dataPath} stopped after ${this.at} of its ${this.shard.nbytes} bytes`);
    for (let r; (r = this.shard.records[this.rec]); ) {
      this.begin(r);
      this.end(r);
    }
  }

  private begin(r: TensorRecord) {
    if (this.tensor !== null) return;
    this.tensor = this.sink.open(r);
    this.written = 0;
    if (widened(r)) this.whole = new Uint8Array(r.nbytes);
  }

  private flush() {
    if (!this.fill) return;
    this.sink.write(this.tensor as T, this.written, this.staging.subarray(0, this.fill));
    this.written += this.fill;
    this.bytesWritten += this.fill;
    this.fill = 0;
  }

  private end(r: TensorRecord) {
    if (this.whole) {
      const wide = bf16ToF32(this.whole);
      for (let a = 0; a < wide.length; a += this.staging.length) {
        const piece = wide.subarray(a, a + this.staging.length);
        this.sink.write(this.tensor as T, a, piece);
        this.bytesWritten += piece.length;
      }
      this.whole = null;
    } else this.flush();
    this.sink.close(r, this.tensor as T);
    this.tensor = null;
    this.rec++;
  }
}

/** The pieces of a response's body. Where the browser can (a byte stream), they are read into one reused buffer
 * rather than each piece being a new one; each piece is only good until the next is asked for. A caller that stops
 * early (an error, or `break`) cancels the rest of the body, since a browser may keep an unread body in memory
 * (Safari 27.2 did, in testing). */
export async function* pieces(body: ReadableStream<Uint8Array>, size = 1 << 20): AsyncGenerator<Uint8Array> {
  let byob: ReadableStreamBYOBReader | null = null;
  try {
    byob = body.getReader({ mode: "byob" });
  } catch {
    // not a byte stream: the stream hands out a new buffer for each piece
  }
  const reader = byob ?? body.getReader();
  let done = false;
  try {
    if (byob) {
      let buf = new ArrayBuffer(size);
      for (;;) {
        const r = await byob.read(new Uint8Array(buf));
        if (r.done) break;
        yield r.value;
        buf = r.value.buffer as ArrayBuffer;
      }
    } else {
      const plain = reader as ReadableStreamDefaultReader<Uint8Array>;
      for (;;) {
        const r = await plain.read();
        if (r.done) break;
        yield r.value;
      }
    }
    done = true;
  } finally {
    if (!done) await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

/** What loadWeights needs from the page: the shards, and how to report and handle a damaged one. */
export interface WeightsSource {
  /** A shard of the weights folder, by its dataPath. */
  file(dataPath: string): Promise<Response | null>;
  /** Hears the bytes of the shards read so far, and their total. */
  onProgress?(read: number, total: number): void;
  /** A shard that came the wrong length: the error to fail with (the downloaded weights drop their copy). */
  damaged?(dataPath: string): Promise<Error>;
}

/** Bytes per write to the GPU while loading the weights. */
export const STAGING_BYTES = 4 << 20;
// Bytes written to the GPU between waits for it. writeBuffer copies its data when it is called, so the waits aren't
// needed for correctness; they keep the uploads the browser has queued (and its copies of them) to about this much.
// They are few because each one takes 100 ms in Firefox (README, "Firefox").
export const SYNC_BYTES = 64 << 20;

/**
 * Puts the weights `list` names onto tvmjs's WebGPU device `dev`, into tvmjs's tensor cache (where
 * getParamsFromCacheByName finds them), as fetchTensorCache would, and sets tvmjs's cacheMetadata from the list.
 * Returns the bytes written to the GPU.
 */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export async function loadWeights(tvm: any, dev: any, list: TensorCacheList, src: WeightsSource): Promise<number> {
  const total = list.records.reduce((n, shard) => n + shard.nbytes, 0);
  const staging = new Uint8Array(STAGING_BYTES);
  const gpu = tvm.lib.webGPUContext;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const sink: TensorSink<any> = {
    open: (r) => tvm.withNewScope(() => tvm.detachFromCurrentScope(tvm.empty(r.shape, r.dtype, dev))),
    write: (t, offset, bytes) => gpu.copyRawBytesToBuffer(bytes, t.getDataPtr(), offset, bytes.length),
    close: (r, t) => {
      tvm.tensorCacheUpdate(r.name, t, false);
      t.dispose();
    },
  };
  let read = 0; // bytes of the shards read
  let written = 0; // bytes written to the GPU by the shards before this one
  let synced = 0;
  src.onProgress?.(0, total);
  for (const shard of list.records) {
    const writer = new ShardWriter(shard, staging, sink);
    const r = await src.file(shard.dataPath);
    if (!r?.body) throw new Error(`${shard.dataPath}: no body`);
    try {
      for await (const piece of pieces(r.body)) {
        writer.push(piece);
        read += piece.length;
        if (written + writer.bytesWritten - synced >= SYNC_BYTES) {
          synced = written + writer.bytesWritten;
          await dev.sync();
        }
        src.onProgress?.(read, total);
      }
      writer.finish();
    } catch (e) {
      if (src.damaged && e instanceof WrongLength) throw await src.damaged(shard.dataPath);
      throw e;
    }
    written += writer.bytesWritten;
  }
  await dev.sync();
  tvm.cacheMetadata = { ...tvm.cacheMetadata, ...list.metadata };
  return written;
}
