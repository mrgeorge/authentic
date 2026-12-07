// Span highlights with the CSS Custom Highlight API: Ranges over the page's own text nodes, styled with
// ::highlight(). The page's DOM is never rewritten, so React-driven pages keep rendering normally.

import type { Span, SpanClass } from "../shared/types";
import { type Extracted, toRanges } from "./text";

export const HIGHLIGHT_NAME: Record<SpanClass, string> = {
  ai_generated: "authentic-ai-generated",
  ai_assisted: "authentic-ai-assisted",
  human: "authentic-human",
};

/** Swatch colours, shared with the colour key in the card. */
export const HIGHLIGHT_STYLE: Record<SpanClass, string> = {
  ai_generated: "background-color: rgba(192, 38, 211, 0.24);",
  ai_assisted: "background-color: rgba(234, 160, 8, 0.30);",
  human: "", // unmarked: on a dense feed, underlining every human sentence is noise
};

const PAGE_CSS = (Object.keys(HIGHLIGHT_NAME) as SpanClass[])
  .filter((c) => HIGHLIGHT_STYLE[c])
  .map((c) => `::highlight(${HIGHLIGHT_NAME[c]}) { ${HIGHLIGHT_STYLE[c]} }`)
  .join("\n");

export function highlightsSupported(): boolean {
  return typeof CSS !== "undefined" && "highlights" in CSS && typeof Highlight !== "undefined";
}

/** Ranges for each span (one per block it runs through), skipping spans that no longer map onto page text. */
export function spanRanges(ex: Extracted, spans: Span[], doc: Document = document) {
  const out: { cls: SpanClass; range: Range }[] = [];
  for (const s of spans) {
    if (!HIGHLIGHT_STYLE[s.cls]) continue;
    for (const range of toRanges(ex, s.start, s.end, doc)) out.push({ cls: s.cls, range });
  }
  return out;
}

export class Highlights {
  private byUnit = new Map<number, { cls: SpanClass; range: Range }[]>();
  private style: HTMLStyleElement | null = null;
  readonly supported = highlightsSupported();

  set(unit: number, items: { cls: SpanClass; range: Range }[]) {
    this.byUnit.set(unit, items);
    this.render();
  }

  clear(unit: number) {
    if (this.byUnit.delete(unit)) this.render();
  }

  clearAll() {
    this.byUnit.clear();
    this.render();
    this.style?.remove();
    this.style = null;
  }

  private render() {
    if (!this.supported) return;
    if (!this.style) {
      this.style = document.createElement("style");
      this.style.setAttribute("data-authentic-ignore", "");
      this.style.textContent = PAGE_CSS;
      (document.head ?? document.documentElement).appendChild(this.style);
    }
    for (const cls of Object.keys(HIGHLIGHT_NAME) as SpanClass[]) {
      const ranges = [...this.byUnit.values()].flat().filter((x) => x.cls === cls).map((x) => x.range);
      if (ranges.length) CSS.highlights.set(HIGHLIGHT_NAME[cls], new Highlight(...ranges));
      else CSS.highlights.delete(HIGHLIGHT_NAME[cls]);
    }
  }
}
