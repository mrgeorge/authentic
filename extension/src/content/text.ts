// Read a unit's text from the page's own text nodes, and map character offsets in that text back to DOM Ranges.
//
// The text sent to /score is built here: text nodes in document order, whitespace collapsed the way the page
// renders it, and a "\n" between block elements and at <br>. Every character that comes from a text node
// remembers (node, offset in node), so a span [start, end) from the server becomes a Range over the page's
// own nodes. Nothing in the page is changed.

export interface Segment {
  node: Text;
  data: string; // the node's text when read, to tell later whether the page has changed under us
  start: number; // [start, end) in the extracted text
  end: number;
  map: number[]; // map[i] = offset in node.data of extracted character start + i
}

export interface Extracted {
  text: string;
  segments: Segment[];
}

export type SkipFn = (el: Element) => boolean;

const SKIP_TAGS = new Set([
  "SCRIPT", "STYLE", "NOSCRIPT", "TEMPLATE", "SVG", "BUTTON", "TEXTAREA", "INPUT", "SELECT", "OPTION",
  "IFRAME", "CANVAS", "VIDEO", "AUDIO", "IMG", "MATH",
]);

const BLOCK_TAGS = new Set([
  "ADDRESS", "ARTICLE", "ASIDE", "BLOCKQUOTE", "DD", "DETAILS", "DIV", "DL", "DT", "FIELDSET", "FIGCAPTION",
  "FIGURE", "FOOTER", "FORM", "H1", "H2", "H3", "H4", "H5", "H6", "HEADER", "HR", "LI", "MAIN", "NAV", "OL",
  "P", "PRE", "SECTION", "SUMMARY", "TABLE", "TBODY", "TD", "TH", "THEAD", "TR", "UL",
]);

export const IGNORE_ATTR = "data-authentic-ignore";

function hidden(el: Element): boolean {
  if (SKIP_TAGS.has(el.tagName.toUpperCase())) return true;
  if (el.hasAttribute("hidden") || el.getAttribute("aria-hidden") === "true" || el.hasAttribute(IGNORE_ATTR)) {
    return true;
  }
  const style = (el as HTMLElement).style;
  return !!style && (style.display === "none" || style.visibility === "hidden");
}

const SPACE = /[ \t\n\r\f]/;

/** Extract the text of `roots` (in order, e.g. the blocks of one Notion section) as one string. */
export function extract(roots: Element[], skip?: SkipFn): Extracted {
  let text = "";
  const segments: Segment[] = [];
  let pendingBreak = false; // a block boundary seen since the last character
  let pendingSpace = false; // collapsed whitespace seen since the last character

  const emitBreak = () => {
    if (text.length) pendingBreak = true;
  };

  const visitText = (node: Text, pre: boolean) => {
    const data = node.data;
    let seg: Segment | null = null;
    for (let i = 0; i < data.length; i++) {
      const c = data[i];
      if (!pre && SPACE.test(c)) {
        pendingSpace = true;
        continue;
      }
      if (pre && c === "\n") {
        text += "\n";
        pendingBreak = pendingSpace = false;
        seg = null;
        continue;
      }
      if (pendingBreak) text += "\n";
      else if (pendingSpace && text.length && !text.endsWith("\n")) text += " ";
      pendingBreak = pendingSpace = false;
      if (!seg || seg.end !== text.length) {
        seg = { node, data, start: text.length, end: text.length, map: [] };
        segments.push(seg);
      }
      text += c;
      seg.map.push(i);
      seg.end = text.length;
    }
  };

  const visit = (node: Node, pre: boolean) => {
    if (node.nodeType === 3) {
      visitText(node as Text, pre);
      return;
    }
    if (node.nodeType !== 1) return;
    const el = node as Element;
    if (hidden(el) || skip?.(el)) return;
    const tag = el.tagName.toUpperCase();
    if (tag === "BR") {
      emitBreak();
      return;
    }
    const block = BLOCK_TAGS.has(tag);
    if (block) emitBreak();
    const isPre = pre || tag === "PRE";
    for (let c = el.firstChild; c; c = c.nextSibling) visit(c, isPre);
    if (block) emitBreak();
  };

  for (const r of roots) {
    emitBreak();
    visit(r, false);
  }
  return { text, segments };
}

/** Whether every node read is still in the page with the same text (so stored offsets still apply). */
export function stillValid(ex: Extracted): boolean {
  return ex.segments.every((s) => s.node.isConnected && s.node.data === s.data);
}

function segmentAtOrAfter(ex: Extracted, offset: number): Segment | null {
  // first segment whose end > offset (segments are sorted and disjoint)
  let lo = 0, hi = ex.segments.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (ex.segments[mid].end > offset) hi = mid;
    else lo = mid + 1;
  }
  return ex.segments[lo] ?? null;
}

function segmentAtOrBefore(ex: Extracted, offset: number): Segment | null {
  // last segment whose start < offset
  let lo = 0, hi = ex.segments.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (ex.segments[mid].start < offset) lo = mid + 1;
    else hi = mid;
  }
  return ex.segments[lo - 1] ?? null;
}

/** DOM position of extracted offset `start` (snapped forward past separators) and of exclusive `end`
 * (snapped back), or null when the span covers no page text. */
export function toDomPositions(
  ex: Extracted,
  start: number,
  end: number,
): { startNode: Text; startOffset: number; endNode: Text; endOffset: number } | null {
  if (!(end > start)) return null;
  const a = segmentAtOrAfter(ex, start);
  const b = segmentAtOrBefore(ex, end);
  if (!a || !b) return null;
  const s = Math.max(start, a.start);
  const e = Math.min(end, b.end);
  if (a.start >= end || b.end <= start) return null; // nothing but separators between start and end
  return {
    startNode: a.node,
    startOffset: a.map[s - a.start],
    endNode: b.node,
    endOffset: b.map[e - 1 - b.start] + 1,
  };
}

/** The nearest block-level ancestor of a text node (its paragraph, heading, list item...). */
function blockOf(node: Node): Element | null {
  for (let e = node.parentElement; e; e = e.parentElement) if (BLOCK_TAGS.has(e.tagName.toUpperCase())) return e;
  return null;
}

/** Ranges for extracted [start, end): one per block the span runs through, each over that block's own text.
 * One range from start to end would also paint whatever lies between in the page and was never read (a photo,
 * its caption, a byline). Within a block, text runs join into one range, across links and emphasis. */
export function toRanges(ex: Extracted, start: number, end: number, doc: Document = document): Range[] {
  const out: Range[] = [];
  if (!(end > start)) return out;
  let lo = 0, hi = ex.segments.length; // first segment ending after start
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (ex.segments[mid].end > start) hi = mid;
    else lo = mid + 1;
  }
  let cur: { range: Range; block: Element | null } | null = null;
  for (let i = lo; i < ex.segments.length && ex.segments[i].start < end; i++) {
    const seg = ex.segments[i];
    const s = Math.max(start, seg.start), e = Math.min(end, seg.end);
    if (e <= s) continue;
    const block = blockOf(seg.node);
    if (cur && cur.block === block) {
      cur.range.setEnd(seg.node, seg.map[e - 1 - seg.start] + 1);
      continue;
    }
    const range = doc.createRange();
    range.setStart(seg.node, seg.map[s - seg.start]);
    range.setEnd(seg.node, seg.map[e - 1 - seg.start] + 1);
    out.push(range);
    cur = { range, block };
  }
  return out;
}

export function toRange(ex: Extracted, start: number, end: number, doc: Document = document): Range | null {
  const p = toDomPositions(ex, start, end);
  if (!p) return null;
  const r = doc.createRange();
  r.setStart(p.startNode, p.startOffset);
  r.setEnd(p.endNode, p.endOffset);
  return r;
}
