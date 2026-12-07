// The Qwen3.5 tokenizer (byte-level BPE) with character offsets, built from the model's tokenizer.json.
// It implements exactly what that file configures: added tokens matched on the raw text first, an NFC normalizer,
// one Split pre-tokenizer (behaviour Isolated), ByteLevel without its own regex, and BPE over string merges. test/engine.test.ts checks ids and
// offsets against the Python `tokenizers` library on synthetic fixtures.
//
// Offsets are UTF-16 [start, end) into the text (JS string indices). A token that covers only some bytes of a
// character gets that whole character, as in `tokenizers`.

export interface TokenizerJson {
  added_tokens?: { id: number; content: string; normalized?: boolean; lstrip?: boolean; rstrip?: boolean; single_word?: boolean }[];
  normalizer?: { type: string } | null;
  pre_tokenizer: { type: string; pretokenizers?: { type: string; pattern?: { Regex?: string } }[] };
  model: { type: string; vocab: Record<string, number>; merges: (string | [string, string])[] };
}

// The Split pattern in Qwen3.5's tokenizer.json, with its (?i:...) group spelled out (JS regexes before
// Chrome 125 have no inline flags). The constructor checks that the file still carries this pattern.
const QWEN_SPLIT_SOURCE =
  "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
const QWEN_SPLIT =
  "'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD]|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

/** GPT-2's byte -> printable character table, used by ByteLevel. */
function bytesToUnicode(): string[] {
  const bs: number[] = [];
  for (let b = 0x21; b <= 0x7e; b++) bs.push(b);
  for (let b = 0xa1; b <= 0xac; b++) bs.push(b);
  for (let b = 0xae; b <= 0xff; b++) bs.push(b);
  const cs = [...bs];
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n++);
    }
  }
  const out = new Array<string>(256);
  bs.forEach((b, i) => (out[b] = String.fromCodePoint(cs[i])));
  return out;
}

// A character and what NFC may compose onto it: combining marks, and Hangul vowel and final jamo.
const CLUSTER = /[^\p{M}\u1160-\u11ff][\p{M}\u1160-\u11ff]*|[\p{M}\u1160-\u11ff]+/gsu;

/** NFC of text[from, to), and for each UTF-16 unit of the result the source [start, end) it came from. Text is
 * normalized one cluster (CLUSTER) at a time; a cluster NFC leaves alone maps unit to
 * unit, one it changes maps to the whole cluster. */
export function nfc(text: string, from: number, to: number): { norm: string; src: [number, number][] } {
  let norm = "";
  const src: [number, number][] = [];
  const seg = text.slice(from, to);
  if (seg === seg.normalize("NFC")) {
    for (let i = from; i < to; i++) {
      const c = text.charCodeAt(i);
      const pair = c >= 0xd800 && c < 0xdc00 && i + 1 < to;
      src.push(pair ? [i, i + 2] : [i, i + 1]);
      if (pair) src.push([i, i + 2]), i++;
    }
    return { norm: seg, src };
  }
  for (const m of seg.matchAll(CLUSTER)) {
    const a = from + m.index;
    const b = a + m[0].length;
    const n = m[0].normalize("NFC");
    if (n === m[0]) {
      for (let i = a; i < b; i++) {
        const c = text.charCodeAt(i);
        if (c >= 0xd800 && c < 0xdc00 && i + 1 < b) src.push([i, i + 2], [i, i + 2]), i++;
        else src.push([i, i + 1]);
      }
    } else for (let k = 0; k < n.length; k++) src.push([a, b]);
    norm += n;
  }
  return { norm, src };
}

export interface Encoding {
  ids: number[];
  offsets: [number, number][];
}

export class QwenTokenizer {
  private vocab: Map<string, number>;
  private ranks: Map<string, number>;
  private byteChar = bytesToUnicode();
  private split: RegExp;
  private added: RegExp | null;
  private addedIds = new Map<string, number>();
  private cache = new Map<string, number[][]>(); // piece -> [id, byteStart, byteEnd] per token
  private encoder = new TextEncoder();

  constructor(json: TokenizerJson) {
    const pats = json.pre_tokenizer.pretokenizers ?? [];
    const pattern = pats.find((p) => p.type === "Split")?.pattern?.Regex;
    const added = json.added_tokens ?? [];
    if (
      json.model.type !== "BPE" ||
      json.normalizer?.type !== "NFC" ||
      pattern !== QWEN_SPLIT_SOURCE ||
      !pats.some((p) => p.type === "ByteLevel") ||
      added.some((t) => t.normalized || t.lstrip || t.rstrip || t.single_word)
    ) {
      throw new Error("tokenizer.json is not the Qwen3.5 byte-level BPE this tokenizer implements");
    }
    this.split = new RegExp(QWEN_SPLIT, "gu");
    this.vocab = new Map(Object.entries(json.model.vocab));
    this.ranks = new Map();
    json.model.merges.forEach((m, i) => this.ranks.set(typeof m === "string" ? m : `${m[0]} ${m[1]}`, i));
    for (const t of added) this.addedIds.set(t.content, t.id);
    // Added tokens match first, on the raw text, longest first (`tokenizers` does leftmost-longest).
    const alts = [...this.addedIds.keys()].sort((a, b) => b.length - a.length).map((c) => c.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
    this.added = alts.length ? new RegExp(alts.join("|"), "gu") : null;
  }

  encode(text: string): Encoding {
    const ids: number[] = [];
    const offsets: [number, number][] = [];
    let last = 0;
    for (const m of this.added ? text.matchAll(this.added) : []) {
      this.encodeSegment(text, last, m.index, ids, offsets);
      ids.push(this.addedIds.get(m[0])!);
      offsets.push([m.index, m.index + m[0].length]);
      last = m.index + m[0].length;
    }
    this.encodeSegment(text, last, text.length, ids, offsets);
    return { ids, offsets };
  }

  /** text[from, to): NFC, split, BPE; offsets back in `text`. */
  private encodeSegment(text: string, from: number, to: number, ids: number[], offsets: [number, number][]) {
    if (from >= to) return;
    const { norm, src } = nfc(text, from, to);
    let last = 0;
    const pieces: [number, string][] = [];
    for (const m of norm.matchAll(this.split)) {
      if (m.index > last) pieces.push([last, norm.slice(last, m.index)]); // Isolated keeps the gaps too
      pieces.push([m.index, m[0]]);
      last = m.index + m[0].length;
    }
    if (last < norm.length) pieces.push([last, norm.slice(last)]);
    for (const [start, piece] of pieces) {
      // UTF-8 byte -> source [start, end) of the character holding it
      const byteStart: number[] = [];
      const byteEnd: number[] = [];
      let u = start;
      for (const ch of piece) {
        const nb = this.encoder.encode(ch).length;
        for (let k = 0; k < nb; k++) {
          byteStart.push(src[u][0]);
          byteEnd.push(src[u][1]);
        }
        u += ch.length;
      }
      for (const [id, b0, b1] of this.bpe(piece)) {
        ids.push(id);
        let s = Infinity;
        let e = -Infinity;
        for (let b = b0; b < b1; b++) {
          s = Math.min(s, byteStart[b]);
          e = Math.max(e, byteEnd[b]);
        }
        offsets.push([s, e]);
      }
    }
  }

  /** BPE on one pre-token: lowest-rank pair first, every occurrence, until no pair has a rank. */
  private bpe(piece: string): number[][] {
    const hit = this.cache.get(piece);
    if (hit) return hit;
    const bytes = this.encoder.encode(piece);
    let syms = Array.from(bytes, (b) => this.byteChar[b]);
    let bounds = Array.from(bytes, (_, i) => i); // byte start of each symbol
    for (;;) {
      let best = -1;
      let bestRank = Infinity;
      for (let i = 0; i + 1 < syms.length; i++) {
        const r = this.ranks.get(`${syms[i]} ${syms[i + 1]}`);
        if (r !== undefined && r < bestRank) {
          bestRank = r;
          best = i;
        }
      }
      if (best < 0) break;
      const a = syms[best];
      const b = syms[best + 1];
      const ns: string[] = [];
      const nb: number[] = [];
      for (let i = 0; i < syms.length; ) {
        if (i + 1 < syms.length && syms[i] === a && syms[i + 1] === b) {
          ns.push(a + b);
          nb.push(bounds[i]);
          i += 2;
        } else {
          ns.push(syms[i]);
          nb.push(bounds[i]);
          i += 1;
        }
      }
      syms = ns;
      bounds = nb;
    }
    const out = syms.map((s, i) => {
      const id = this.vocab.get(s);
      if (id === undefined) throw new Error(`no vocab entry for ${JSON.stringify(s)}`);
      return [id, bounds[i], i + 1 < bounds.length ? bounds[i + 1] : bytes.length];
    });
    if (this.cache.size > 50_000) this.cache.clear();
    this.cache.set(piece, out);
    return out;
  }
}
