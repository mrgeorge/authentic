// Badges and their expanded cards.
//
// Where an adapter knows a spot in the page's own header row (a feed post's author line), the badge is a chip
// placed there: a small custom element with its own shadow root, appended after the page's own children so it
// sits in the flow like part of the page and React's own inserts land before it. It stays put until the page
// re-renders it away; then it is put back on the next tick. Elsewhere (Notion, articles) the badge floats in one fixed layer over
// the unit. Cards always float in that layer. Nothing in the page's text is touched.

import type { ScoreResult, SpanClass } from "../shared/types";
import { unsupported,
  CLASS_LABEL,
  LEGEND_LABEL,
  NOT_PROOF,
  SHORT_TITLE,
  SPANS_TIP,
  STRENGTH_BARS,
  STRENGTH_LABEL,
  VERDICT_LABEL,
  badgeLabel,
  badgeTitle,
  calibrationLines,
  caveatLine,
  involvementLine,
  NO_AI_PASSAGES,
  noAiPassages,
  DOWNLOADING_LABEL,
  LOADING_LABEL,
  loadingTitle,
  percentages,
  scoreScale,
  spanMix,
  tone,
} from "../shared/wording";
import type { Inline, Placement } from "./adapters";
import { HIGHLIGHT_STYLE } from "./highlights";

export interface BadgeModel {
  id: number;
  els: Element[];
  text: string; // the unit's text as sent, for the mix in the card
  texts?: Text[]; // the unit's text nodes in order: floating badges line up with its first line
  placement: Placement;
  inline?: () => Inline | null;
  state: "pending" | "done" | "error" | "short";
  error?: string;
  result?: ScoreResult;
  expanded: boolean;
  highlightsSupported: boolean;
}

export interface OverlayHandlers {
  toggle(id: number): void;
}

export const CHIP_TAG = "authentic-chip";

// Light and dark follow the page's own background, not the OS setting: a light feed in OS dark mode keeps
// light chips.
const TOKENS = `
  --bg: #fff; --fg: #1f2328; --muted: #59636e; --border: rgba(31,35,40,.18); --shadow: 0 1px 3px rgba(0,0,0,.14);
  --ai: #c026d3; --ai-fg: #86198f; --human: #0d9488; --human-fg: #115e59; --idle: #7d8590;
  --unsure: #2563eb; --unsure-fg: #1e40af;
  --ai-gen: rgba(192, 38, 211, 0.55); --ai-asst: rgba(234, 160, 8, 0.65); --hum: rgba(125, 133, 144, 0.30);`;
const DARK = `--bg: #22272e; --fg: #e6edf3; --muted: #9da7b3; --border: rgba(230,237,243,.2);
  --shadow: 0 1px 3px rgba(0,0,0,.5); --ai: #e879f9; --ai-fg: #f5d0fe; --human: #2dd4bf; --human-fg: #ccfbf1;
  --idle: #9da7b3; --unsure: #60a5fa; --unsure-fg: #dbeafe;`;

/** The badge itself, shared by inline chips and floating badges. */
const BADGE_CSS = `
.badge { display: inline-flex; align-items: center; gap: 5px; height: 20px; box-sizing: border-box; padding: 0 9px 0 8px;
  border-radius: 999px; border: 1px solid transparent; color: var(--tone-fg);
  background: color-mix(in srgb, var(--tone) 13%, var(--bg)); font-size: 12px; font-weight: 600; line-height: 1;
  letter-spacing: .01em; white-space: nowrap; cursor: pointer; user-select: none; transition: background .12s; }
.badge:hover { background: color-mix(in srgb, var(--tone) 21%, var(--bg)); }
.badge:focus-visible { outline: 2px solid var(--tone); outline-offset: 1px; }
.badge.tone-ai { --tone: var(--ai); --tone-fg: var(--ai-fg); } .badge.tone-human { --tone: var(--human); --tone-fg: var(--human-fg); }
.badge.tone-unsure { --tone: var(--unsure); --tone-fg: var(--unsure-fg); }
.badge.tone-idle { --tone: var(--idle); --tone-fg: var(--muted); }
.badge.short { cursor: default; font-weight: 500; }
.badge.weak { border: 1px dashed color-mix(in srgb, var(--tone) 60%, transparent); }
.dot { width: 6px; height: 6px; border-radius: 50%; background: var(--tone); flex: none; box-sizing: border-box; }
.weak .dot, .error .dot { background: transparent; border: 1.5px solid var(--tone); }
.pending .dot { animation: pulse 1.2s ease-in-out infinite; }
@keyframes pulse { 50% { opacity: .3; } }
.load { display: block; width: 44px; height: 4px; border-radius: 2px; overflow: hidden; flex: none;
  background: color-mix(in srgb, var(--tone) 28%, var(--bg)); }
.load i { display: block; height: 100%; background: var(--tone); transition: width .35s ease-out; }
.loading { cursor: default; }
`;

const CHIP_CSS = `
:host { display: inline-flex; align-self: center; vertical-align: middle; margin-left: 6px; line-height: normal;
  text-decoration: none; position: relative; top: -1px; ${TOKENS} }
:host([data-dark]) { ${DARK} }
${BADGE_CSS}`;

const LAYER_CSS = `
:host { all: initial; }
.layer { position: fixed; inset: 0; pointer-events: none; z-index: 2147483646;
  font: 500 12px/1.3 system-ui, -apple-system, "Segoe UI", sans-serif; ${TOKENS} }
.layer.dark { ${DARK} }
${BADGE_CSS}
.layer > .badge { position: fixed; top: 0; left: 0; display: none; pointer-events: auto; box-shadow: var(--shadow); }
.card { position: fixed; top: 0; left: 0; width: 300px; display: none; pointer-events: auto; padding: 12px 14px;
  border-radius: 8px; background: var(--bg); color: var(--fg); border: 1px solid var(--border); box-shadow: 0 8px 28px rgba(0,0,0,.18);
  font-weight: 400; font-size: 12.5px; line-height: 1.45; }
.card h2 { all: unset; display: flex; gap: 7px; align-items: center; font-weight: 600; font-size: 14px; }
.card h2 .dot { width: 8px; height: 8px; }
.card p { margin: 6px 0 0; color: var(--muted); }
.card .signal { color: var(--fg); font-weight: 600; }
.card .proof { color: var(--fg); font-style: italic; }
.mix { margin: 12px 0 0; padding: 10px 0 0; border-top: 1px solid var(--border); }
.mix .label { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }
.bar { display: flex; height: 8px; border-radius: 4px; overflow: hidden; margin: 6px 0 8px; background: var(--hum); }
.bar i { display: block; height: 100%; }
.legend { display: grid; gap: 3px; }
.legend div { display: flex; gap: 8px; align-items: center; }
.legend .pct { margin-left: auto; font-variant-numeric: tabular-nums; color: var(--muted); }
.sw { display: inline-block; width: 22px; height: 13px; line-height: 13px; font-size: 9.5px; text-align: center; border-radius: 2px; color: var(--fg); }
button { all: unset; cursor: pointer; padding: 4px 9px; border-radius: 6px; border: 1px solid var(--border); font-size: 12px; }
button:hover { background: rgba(127,127,127,.12); }
button:focus-visible { outline: 2px solid var(--ai); }
.close { margin-left: auto; border: none; padding: 0 4px; font-size: 16px; line-height: 1; color: var(--muted); }
.row { display: flex; align-items: center; gap: 6px; margin-top: 8px; }
.row .label { margin-right: auto; }
.meter { display: inline-flex; gap: 2px; align-items: flex-end; }
.meter i { display: block; width: 3px; border-radius: 1px; background: var(--border); }
.meter i:nth-child(1) { height: 5px; } .meter i:nth-child(2) { height: 8px; } .meter i:nth-child(3) { height: 11px; }
.meter i.on { background: var(--tone); }
.info { position: relative; display: inline-flex; flex: none; width: 15px; height: 15px; border-radius: 50%;
  border: 1.2px solid var(--muted); color: var(--muted); box-sizing: border-box; align-items: center; justify-content: center;
  font: italic 600 10px/1 Georgia, "Times New Roman", serif; cursor: help; outline: none; }
.info:hover, .info:focus-visible { color: var(--fg); border-color: var(--fg); }
.tip { position: absolute; top: calc(100% + 6px); right: -6px; width: 248px; display: none; z-index: 1; padding: 9px 11px;
  border-radius: 7px; background: var(--fg); color: var(--bg); box-shadow: 0 6px 20px rgba(0,0,0,.22);
  font: 400 11.5px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; text-transform: none; letter-spacing: 0; cursor: default; }
.tip p { margin: 0; color: inherit; } .tip p + p { margin-top: 5px; }
.info:hover .tip, .info:focus-visible .tip { display: block; }
.scale { position: relative; margin: 30px 0 0; }
.scale .track { display: flex; gap: 2px; height: 8px; }
.scale .seg { height: 100%; background: color-mix(in srgb, var(--c) 32%, var(--bg)); }
.scale .seg:first-child { border-radius: 4px 0 0 4px; } .scale .seg:last-child { border-radius: 0 4px 4px 0; }
.scale .seg.here { background: var(--c); }
.scale .pin { position: absolute; top: -3px; width: 3px; height: 14px; margin-left: -1.5px; border-radius: 2px;
  background: var(--fg); box-shadow: 0 0 0 1.5px var(--bg); }
.scale .val { position: absolute; bottom: calc(100% + 6px); transform: translateX(-50%); padding: 2px 7px; border-radius: 5px;
  background: var(--c); color: var(--bg); font-size: 11.5px; font-weight: 650; font-variant-numeric: tabular-nums; white-space: nowrap; }
.scale .ticks { position: relative; height: 15px; margin-top: 4px; font-size: 10.5px; color: var(--muted); }
.scale .ticks span { position: absolute; top: 0; white-space: nowrap; transform: translateX(-50%); }
.scale .ticks span:first-child { transform: none; } .scale .ticks span:last-child { transform: translateX(-100%); }
.scale .ticks span.here { color: var(--c-fg); font-weight: 600; }
`;

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text) e.textContent = text;
  return e;
}

/** A circled "i" that shows `lines` on hover or keyboard focus. */
function info(lines: string[], label: string): HTMLElement {
  const i = el("span", "info", "i");
  i.tabIndex = 0;
  i.setAttribute("role", "button");
  i.setAttribute("aria-label", `${label}: ${lines.join(" ")}`);
  const tip = el("span", "tip");
  tip.setAttribute("aria-hidden", "true");
  for (const l of lines) tip.append(el("p", "", l));
  i.append(tip);
  return i;
}

interface View {
  model: BadgeModel;
  badge: HTMLElement;
  card: HTMLElement;
  chip: HTMLElement | null; // the inline host, when the badge sits in the page
  visible: boolean;
  spot?: { key: string; dy: number | null }; // a right-gutter badge's place in the text, when the margin has no room
}

/** A line of text, or part of one, in viewport coordinates. */
interface Box {
  left: number;
  right: number;
  top: number;
  bottom: number;
}

export class Overlay {
  readonly host: HTMLElement;
  private layer: HTMLElement;
  private views = new Map<number, View>();
  private loading: number | null = null; // the in-browser model's load progress, while it loads
  private downloading = false; // Firefox's and Edge's first load: the model is downloading (src/engine/weights.ts)
  private frame = 0;
  private interval: ReturnType<typeof setInterval>;
  private onScroll = () => this.schedule();

  constructor(private handlers: OverlayHandlers) {
    this.host = document.createElement("authentic-overlay");
    this.host.setAttribute("data-authentic-ignore", "");
    const root = this.host.attachShadow({ mode: "open" });
    const style = el("style");
    style.textContent = LAYER_CSS;
    this.layer = el("div", "layer");
    root.append(style, this.layer);
    document.documentElement.appendChild(this.host);
    addEventListener("scroll", this.onScroll, { capture: true, passive: true });
    addEventListener("resize", this.onScroll, { passive: true });
    // catch layout shifts nothing tells us about, and chips a re-render removed
    this.interval = setInterval(() => this.schedule(), 400);
  }

  destroy() {
    removeEventListener("scroll", this.onScroll, { capture: true });
    removeEventListener("resize", this.onScroll);
    clearInterval(this.interval);
    cancelAnimationFrame(this.frame);
    for (const v of this.views.values()) v.chip?.remove();
    this.host.remove();
    this.views.clear();
  }

  /** Whether a mutation record is only our own chips coming or going. */
  ownMutation(r: MutationRecord): boolean {
    if (this.host.contains(r.target)) return true;
    const ours = (n: Node) => n === this.host || n.nodeName.toLowerCase() === CHIP_TAG;
    const nodes = [...r.addedNodes, ...r.removedNodes];
    return r.type === "childList" && nodes.length > 0 && nodes.every(ours);
  }

  upsert(model: BadgeModel) {
    let v = this.views.get(model.id);
    if (!v) {
      const badge = el("span", "badge");
      badge.tabIndex = 0;
      badge.setAttribute("role", "button");
      badge.addEventListener("click", (e) => {
        // inside the author link: don't follow it
        e.preventDefault();
        e.stopPropagation();
        this.handlers.toggle(model.id);
      });
      badge.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          e.stopPropagation();
          this.handlers.toggle(model.id);
        }
      });
      const card = el("div", "card");
      card.setAttribute("role", "dialog");
      this.layer.append(card);
      v = { model, badge, card, chip: null, visible: false };
      this.views.set(model.id, v);
      this.place(v);
    }
    v.model = model;
    v.spot = undefined; // its text may have changed
    this.layer.classList.toggle("dark", pageIsDark(model.els[0]));
    this.renderBadge(v);
    this.renderCard(v);
    this.schedule();
  }

  /** The model's load progress (0-1), or null once it has loaded: waiting badges show it as a bar. `download`: the
   * first load is downloading the model (Firefox and Edge), which the chip says instead of "Loading model". */
  setLoading(progress: number | null, download = false) {
    const relabel = __DOWNLOAD__ && download !== this.downloading;
    this.loading = progress;
    if (__DOWNLOAD__) this.downloading = download;
    for (const v of this.views.values()) {
      if (v.model.state !== "pending") continue;
      const fill = v.badge.querySelector<HTMLElement>(".load i");
      if (progress !== null && fill && !relabel) {
        // the same bar, moved along, so it slides rather than redraws
        fill.style.width = `${Math.round(progress * 100)}%`;
        v.badge.title = loadingTitle(progress, this.downloading);
        v.badge.setAttribute("aria-label", v.badge.title);
      } else {
        this.renderBadge(v);
      }
    }
    this.schedule(); // a waiting badge's width changes with its label
  }

  remove(id: number) {
    const v = this.views.get(id);
    if (!v) return;
    v.badge.remove();
    v.chip?.remove();
    v.card.remove();
    this.views.delete(id);
  }

  setVisible(id: number, visible: boolean) {
    const v = this.views.get(id);
    if (!v) return;
    v.visible = visible;
    if (!visible && !v.chip) v.badge.style.display = v.card.style.display = "none";
    this.schedule();
  }

  /** Put the badge in the page's header row if the adapter has one, else in the floating layer. */
  private place(v: View) {
    const spot = v.model.inline?.();
    if (spot) {
      const after = "follow" in spot ? spot.follow : null;
      const anchor = after?.parentElement ?? (spot as Element);
      if (!v.chip) {
        v.chip = document.createElement(CHIP_TAG);
        v.chip.setAttribute("data-authentic-ignore", "");
        const root = v.chip.attachShadow({ mode: "open" });
        const style = el("style");
        style.textContent = CHIP_CSS;
        root.append(style, v.badge);
      }
      if (after ? v.chip.previousElementSibling !== after : v.chip.parentElement !== anchor) {
        if (after) after.after(v.chip);
        else anchor.appendChild(v.chip);
        v.chip.toggleAttribute("data-dark", pageIsDark(anchor));
      }
    } else if (!v.chip && v.badge.parentElement !== this.layer) {
      this.layer.append(v.badge);
    }
  }

  private renderBadge(v: View) {
    const { model: m, badge } = v;
    const inline = !!v.chip;
    badge.replaceChildren(el("span", "dot"));
    badge.removeAttribute("aria-expanded");
    if (m.state === "pending" && this.loading !== null) {
      badge.className = "badge pending loading tone-idle";
      badge.title = loadingTitle(this.loading, this.downloading);
      const fill = el("i");
      fill.style.width = `${Math.round(this.loading * 100)}%`;
      const bar = el("span", "load");
      bar.append(fill);
      badge.append(el("span", "", __DOWNLOAD__ && this.downloading ? DOWNLOADING_LABEL : LOADING_LABEL), bar);
      badge.setAttribute("aria-label", badge.title);
      return;
    }
    if (m.state === "pending") {
      badge.className = "badge pending tone-idle";
      badge.title = "Reading this text…";
      badge.append(el("span", "", "Reading…"));
      badge.setAttribute("aria-label", "Scoring this text");
      return;
    }
    if (m.state === "short") {
      badge.className = "badge short tone-idle";
      badge.title = SHORT_TITLE;
      badge.append(el("span", "", "Too short to tell"));
      badge.setAttribute("aria-label", SHORT_TITLE);
      return;
    }
    if (m.state === "error" || !m.result) {
      badge.className = "badge error tone-idle";
      badge.title = __SHARE__
        ? unsupported(m.error)
          ? `The model can't run on this computer: ${m.error}. The Authentic button says what it needs.`
          : `The model didn't run (${m.error ?? "unknown"}). It will retry.`
        : m.error === "unreachable"
          ? "Can't reach the local scorer on 127.0.0.1. Is the server running?"
          : `The local scorer failed (${m.error ?? "unknown"}). It will retry.`;
      if (inline) badge.append(el("span", "", __SHARE__ ? "Model unavailable" : "Scorer offline"));
      badge.setAttribute("aria-label", badge.title);
      return;
    }
    const r = m.result;
    badge.className = `badge ${r.verdict} tone-${tone(r.verdict)} ${r.strength ?? ""}`;
    badge.title = `${badgeTitle(r)} Click for details.`;
    badge.setAttribute("aria-label", badgeTitle(r));
    badge.setAttribute("aria-expanded", String(m.expanded));
    badge.append(el("span", "label", badgeLabel(r)));
  }

  private renderCard(v: View) {
    const { model: m, card } = v;
    if (!m.expanded || !m.result) {
      card.style.display = "none";
      return;
    }
    const r = m.result;
    const h = el("h2");
    const dot = el("span", "dot");
    dot.style.background = `var(--${tone(r.verdict)})`;
    const close = el("button", "close", "×");
    close.setAttribute("aria-label", "Close and hide highlights");
    close.addEventListener("click", () => this.handlers.toggle(m.id));
    h.append(dot, el("span", "", VERDICT_LABEL[r.verdict]), close);
    const parts: HTMLElement[] = [h];
    const scale = scoreScale(r);
    if (scale) {
      // The strength, and an info tip with what the scale's ranges mean; then the scale itself.
      const row = el("div", "row");
      row.style.setProperty("--tone", `var(--${tone(r.verdict)})`);
      if (r.strength) {
        const s = STRENGTH_LABEL[r.strength];
        const meter = el("span", "meter");
        meter.setAttribute("aria-hidden", "true");
        for (let i = 0; i < 3; i++) meter.append(el("i", i < STRENGTH_BARS[r.strength] ? "on" : ""));
        row.append(meter, el("span", "signal label", `${s[0].toUpperCase()}${s.slice(1)}`));
      } else row.append(el("span", "label", "Score"));
      row.append(info(calibrationLines(r), "How to read the score"));
      parts.push(row, this.scale(scale));
    }
    const caveat = caveatLine(r);
    if (caveat) parts.push(el("p", "", caveat));
    parts.push(el("p", "proof", NOT_PROOF));

    // The mix: share of words per span class, which is also the color key for the highlights.
    const mix = el("div", "mix");
    const head = el("div", "row");
    head.style.marginTop = "0";
    head.append(el("span", "label", "Where it reads as AI"), info([SPANS_TIP], "About the highlights"));
    mix.append(head);
    if (!m.highlightsSupported) {
      mix.append(el("p", "", "Highlights need a browser with the CSS Custom Highlight API."));
    } else if (noAiPassages(r)) {
      mix.append(el("p", "", NO_AI_PASSAGES));
      const inv = involvementLine(r);
      if (inv) mix.append(el("p", "", inv));
    } else if (r.spans.length) {
      const shares = spanMix(m.text, r.spans);
      const pct = percentages(shares);
      const bar = el("div", "bar");
      for (const cls of ["ai_generated", "ai_assisted"] as SpanClass[]) {
        const seg = el("i");
        seg.style.width = `${shares[cls] * 100}%`;
        seg.style.background = `var(--${cls === "ai_generated" ? "ai-gen" : "ai-asst"})`;
        bar.append(seg);
      }
      const legend = el("div", "legend");
      for (const cls of ["ai_generated", "ai_assisted", "human"] as SpanClass[]) {
        const row = el("div");
        const sw = el("span", "sw", "Aa");
        sw.setAttribute("style", HIGHLIGHT_STYLE[cls] || "outline: 1px solid var(--border); outline-offset: -1px;");
        row.title = CLASS_LABEL[cls];
        row.append(sw, el("span", "", LEGEND_LABEL[cls]), el("span", "pct", `${pct[cls]}%`));
        legend.append(row);
      }
      mix.append(bar, legend);
      const inv = involvementLine(r);
      if (inv) mix.append(el("p", "", inv));
    } else {
      mix.append(el("p", "", "No spans for this text."));
    }
    parts.push(mix);
    card.replaceChildren(...parts);
  }

  /** 0 to 1 in colored ranges (human, unclear, AI), the range this score is in at full strength, and a pin with
   * the score over it. */
  private scale(s: NonNullable<ReturnType<typeof scoreScale>>): HTMLElement {
    const box = el("div", "scale");
    const here = s.ranges.find((g) => s.at >= g.from && (s.at < g.to || g.to === 1)) ?? s.ranges[s.ranges.length - 1];
    box.setAttribute("role", "img");
    const reads = here.tone === "ai" ? "reads as AI" : here.tone === "human" ? "reads as human" : here.label.toLowerCase();
    box.setAttribute("aria-label", `Score ${s.text}: ${reads}`);
    const color = (g: { tone: string }, e: HTMLElement) => {
      e.style.setProperty("--c", `var(--${g.tone})`);
      e.style.setProperty("--c-fg", `var(--${g.tone === "idle" ? "muted" : `${g.tone}-fg`})`);
    };
    const track = el("div", "track");
    const ticks = el("div", "ticks");
    for (const g of s.ranges) {
      const seg = el("div", g === here ? "seg here" : "seg");
      seg.style.flex = String(Math.max(g.to - g.from, 0.001));
      color(g, seg);
      track.append(seg);
      const t = el("span", g === here ? "here" : "", g.label);
      const i = s.ranges.indexOf(g);
      t.style.left = `${(i === 0 ? 0 : i === s.ranges.length - 1 ? 1 : (g.from + g.to) / 2) * 100}%`;
      color(g, t);
      ticks.append(t);
    }
    // the segments share the width less their 2px gaps
    const pin = el("div", "pin");
    pin.style.left = `calc(${s.at} * (100% - ${2 * (s.ranges.length - 1)}px) + ${2 * s.ranges.indexOf(here)}px)`;
    const val = el("div", "val", s.text);
    // the value stays inside the card at either end; the pin under it marks the exact spot
    val.style.left = `clamp(22px, ${s.at * 100}%, calc(100% - 22px))`;
    color(here, val);
    box.append(val, track, pin, ticks);
    return box;
  }

  schedule() {
    if (!this.frame) this.frame = requestAnimationFrame(() => {
      this.frame = 0;
      this.position();
    });
  }

  private position() {
    // Put the layer back if the page removed it. X's React app owns the whole document, and drops what it doesn't
    // know under <html> as it starts, after this script has run (seen on 2026-12-30).
    if (!this.host.isConnected) document.documentElement.appendChild(this.host);
    const W = innerWidth, H = innerHeight;
    this.headers.clear();
    for (const v of this.views.values()) {
      if (v.chip) {
        // Sticky: a chip moves only when a re-render removes it. Re-placing on every change let a hover card's
        // own inserts move the chip under the mouse, which closed the card and moved it back, over and over.
        if (!v.chip.isConnected) this.place(v);
        const b = v.badge.getBoundingClientRect();
        if (!v.chip.isConnected || !v.model.expanded || b.bottom < 0 || b.top > H) {
          v.card.style.display = "none";
          continue;
        }
        this.placeCard(v, b, W, H, 0);
        continue;
      }
      if (!v.visible) continue;
      const rect = unionRect(v.model.els);
      // The part of the window the unit can show in: the viewport, cut down by scrolling ancestors (Notion
      // scrolls inside a div under a fixed top bar).
      const clip = this.clip(v.model.els[0], W, H);
      if (!rect || rect.bottom < clip.top || rect.top > clip.bottom || rect.width === 0 || clip.bottom <= clip.top) {
        v.badge.style.display = v.card.style.display = "none";
        continue;
      }
      v.badge.style.display = "inline-flex";
      const w = v.badge.offsetWidth, h = v.badge.offsetHeight;
      const bottom = clip.bottom - 8;
      const textTop = this.textTop(v.model) ?? rect.top;
      const gutter = v.model.placement === "right-gutter";
      const margin = gutter && rect.right + 12 + w <= W - 8;
      const x = clamp(margin ? rect.right + 12 : rect.right - w, 8, W - w - 8);
      // right-gutter: beside the first line in the right margin, or, with no room there, at the right edge of the
      // text where no line runs under it. above-right: above the first line.
      const want = margin ? textTop : gutter ? (this.spot(v, rect, x, w, h) ?? textTop) : textTop - h - 4;
      // Pinned to the top while its text scrolls past, but below the page's own header bar when one is fixed there.
      const top = this.headerBottom(v.model.els[0], x + w / 2, clip.top) + 8;
      const y = Math.min(clamp(want, top, rect.bottom - h), bottom - h);
      v.badge.style.transform = `translate(${Math.round(x)}px, ${Math.round(y)}px)`;
      if (v.model.expanded && v.model.result) this.placeCard(v, new DOMRect(x, y, w, h), W, H, top);
    }
  }

  /** Beside the unit when there is room, so the card never covers the text it explains; else under the badge. */
  private placeCard(v: View, b: DOMRect, W: number, H: number, top: number) {
    const rect = unionRect(v.model.els) ?? b;
    v.card.style.display = "block";
    const cw = v.card.offsetWidth, ch = v.card.offsetHeight;
    let cx: number, cy: number;
    if (rect.right + 16 + cw <= W - 8) [cx, cy] = [rect.right + 16, b.top];
    else if (rect.left - 16 - cw >= 8) [cx, cy] = [rect.left - 16 - cw, b.top];
    else {
      cx = b.left;
      cy = b.bottom + 6 + ch <= H - 8 ? b.bottom + 6 : b.top - ch - 6;
    }
    cx = clamp(cx, 8, W - cw - 8);
    cy = clamp(cy, top + 8, Math.max(top + 8, H - ch - 8));
    v.card.style.transform = `translate(${Math.round(cx)}px, ${Math.round(cy)}px)`;
  }

  private textRange = document.createRange();

  private textTop(m: BadgeModel): number | null {
    const first = m.texts?.[0];
    if (!first?.isConnected) return null;
    this.textRange.selectNodeContents(first);
    const r = this.textRange.getClientRects()[0];
    return r ? r.top : null;
  }

  /** Where a right-gutter badge goes at the unit's right edge (`x`) when the margin has no room: the top of the
   * first free spot of these, or null if none is.
   *   1. On the first line, when it ends short of the badge (a "Hi all," opening).
   *   2. Just above the first line, when the text before ends short of it (a byline or meta line, the end of a
   *      paragraph).
   *   3. On one of the next lines, when it ends short of it (a paragraph's last line).
   * Text usually runs to the right edge of its column, so "at the end of the first line" (the old fallback)
   * covered the line's last words. The spot moves with the unit, so it is measured again only when the unit's
   * size, the badge's size or the badge's offset in the unit changes. */
  private spot(v: View, rect: DOMRect, x: number, w: number, h: number): number | null {
    const key = [rect.width, rect.height, x - rect.left, w, h].map(Math.round).join(" ");
    if (v.spot?.key !== key) v.spot = { key, dy: this.findSpot(v.model.texts ?? [], rect.top, x, w, h) };
    const dy = v.spot.dy;
    return dy === null ? null : rect.top + dy;
  }

  /** findSpot's lines to try below the first: far enough down a long paragraph to reach its end. */
  private static SPOT_LINES = 12;

  private findSpot(texts: Text[], top: number, x: number, w: number, h: number): number | null {
    const lines = this.lines(texts, Overlay.SPOT_LINES + 1);
    if (!lines.length) return null;
    const above = this.boxesBefore(texts[0], lines[0].top - h - 8);
    // 6px clear of the text on the left, and a line may graze the badge's top or bottom by 2px
    const free = (y: number) =>
      ![...above, ...lines].some((b) => b.left < x + w && b.right > x - 6 && b.top < y + h - 2 && b.bottom > y + 2);
    const on = (b: Box) => (b.top + b.bottom - h) / 2;
    const tries = [on(lines[0]), lines[0].top - h - 4, ...lines.slice(1, Overlay.SPOT_LINES).map(on)];
    const y = tries.find(free);
    return y === undefined ? null : y - top; // from the unit's top, so it moves with the unit
  }

  /** The first `max` lines of these text nodes, each one box however many nodes share it. */
  private lines(texts: Text[], max: number): Box[] {
    const out: Box[] = [];
    let prev: Text | null = null;
    for (const t of texts) {
      if (t === prev || !t.isConnected) continue;
      prev = t;
      this.textRange.selectNodeContents(t);
      for (const r of this.textRange.getClientRects()) {
        if (!r.width || !r.height) continue;
        const last = out[out.length - 1];
        // the same line when they share most of their height (a bold word, a link, a highlight in the line)
        if (last && Math.min(last.bottom, r.bottom) - Math.max(last.top, r.top) > 0.5 * Math.min(last.bottom - last.top, r.height)) {
          last.left = Math.min(last.left, r.left);
          last.right = Math.max(last.right, r.right);
          last.top = Math.min(last.top, r.top);
          last.bottom = Math.max(last.bottom, r.bottom);
        } else if (out.length === max) {
          return out;
        } else {
          out.push({ left: r.left, right: r.right, top: r.top, bottom: r.bottom });
        }
      }
    }
    return out;
  }

  /** The boxes of the page's text just before `first` in the document, back to the first one wholly above
   * `stop`. Text before in the document is usually text above on the page. */
  private boxesBefore(first: Text, stop: number): Box[] {
    const out: Box[] = [];
    const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    walk.currentNode = first;
    for (let n = walk.previousNode(), i = 0; n && i < 40; n = walk.previousNode(), i++) {
      if (!n.textContent?.trim()) continue;
      this.textRange.selectNodeContents(n);
      const rects = [...this.textRange.getClientRects()].filter((r) => r.width && r.height);
      out.push(...rects);
      if (rects.length && rects[rects.length - 1].bottom < stop) break;
    }
    return out;
  }

  private headers = new Map<number, number>(); // per frame: probe column -> where the header bars there end

  /** The bottom of the fixed or sticky bars stacked at the top of the window over column `x` (a site's header,
   * a tab bar under it), or `from` when there are none. A bar counts if it sits at the top edge, is not taller
   * than 40% of the window (a sticky sidebar or a fixed app shell is not a header) and does not hold the text. */
  private headerBottom(unit: Element, x: number, from: number): number {
    const key = Math.round(x / 16);
    const known = this.headers.get(key);
    if (known !== undefined) return Math.max(known, from);
    let y = from;
    for (let i = 0; i < 4; i++) {
      const hit = document.elementsFromPoint(x, y + 1).find((e) => e !== this.host && !this.host.contains(e));
      let bar: Element | null = null;
      for (let e: Element | null = hit ?? null; e && e !== document.body && e !== document.documentElement; e = e.parentElement) {
        const pos = getComputedStyle(e).position;
        if (pos === "fixed" || pos === "sticky") {
          bar = e;
          break;
        }
      }
      if (!bar || bar.contains(unit)) break;
      const r = bar.getBoundingClientRect();
      if (r.top > y + 1 || r.bottom <= y || r.height > 0.4 * innerHeight) break;
      y = r.bottom;
    }
    this.headers.set(key, y);
    return y;
  }

  private scrollers = new WeakMap<Element, Element[]>();

  private clip(el: Element, W: number, H: number) {
    let list = this.scrollers.get(el);
    if (!list) {
      list = [];
      for (let p = el.parentElement; p && p !== document.body && p !== document.documentElement; p = p.parentElement) {
        const o = getComputedStyle(p).overflowY;
        if (o === "auto" || o === "scroll" || o === "hidden" || o === "clip") list.push(p);
      }
      this.scrollers.set(el, list);
    }
    let top = 0, bottom = H;
    for (const p of list) {
      const r = p.getBoundingClientRect();
      top = Math.max(top, r.top);
      bottom = Math.min(bottom, r.bottom);
    }
    return { top, bottom };
  }
}

/** Whether the page is dark behind `from`: the first mostly opaque background up the tree (white if none). */
export function pageIsDark(from: Element | undefined): boolean {
  for (let e: Element | null = from ?? document.body; e; e = e.parentElement) {
    const bg = getComputedStyle(e).backgroundColor;
    const m = bg.match(/[\d.]+/g);
    if (!m || m.length < 3) continue;
    const k = bg.startsWith("color(") ? 255 : 1; // color(srgb 0..1 ...) from color-mix and friends
    const [r, g, b] = m.slice(0, 3).map((x) => Number(x) * k);
    const a = m.length > 3 ? Number(m[3]) : 1;
    if (a < 0.5) continue;
    return 0.2126 * r + 0.7152 * g + 0.0722 * b < 128;
  }
  return false;
}

function clamp(v: number, lo: number, hi: number) {
  return Math.max(lo, Math.min(hi, v));
}

function unionRect(els: Element[]): DOMRect | null {
  let top = Infinity, left = Infinity, right = -Infinity, bottom = -Infinity;
  for (const e of els) {
    if (!e.isConnected) continue;
    const r = e.getBoundingClientRect();
    if (!r.width && !r.height) continue;
    top = Math.min(top, r.top);
    left = Math.min(left, r.left);
    right = Math.max(right, r.right);
    bottom = Math.max(bottom, r.bottom);
  }
  return top === Infinity ? null : new DOMRect(left, top, right - left, bottom - top);
}
