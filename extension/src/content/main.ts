// Content script: find units on the page, ask for scores for those in or near the viewport, and show a badge
// on each; a badge click opens its card and toggles its span highlights (or the highlights are always on, with
// "always show highlights"). Verdicts unticked in the options page's "Show badges for" get no badge and no
// highlights, though they are still scored and counted. The page is rescanned when it changes and when scrolling
// stops. Runs only where the per-site switch is on.

import { MIN_WORDS, countWords, getSettings, sha256, siteEnabled, siteKey } from "../shared/settings";
import type { Priority, ScoreResult, ToBackground, ToContent, Verdict } from "../shared/types";
import { type UnitCandidate, pickAdapter } from "./adapters";
import { Highlights, spanRanges } from "./highlights";
import { Overlay } from "./overlay";
import { type Extracted, extract, stillValid } from "./text";

interface Unit {
  id: number;
  cand: UnitCandidate;
  ex: Extracted;
  words: number;
  hash?: string;
  near: Set<Element>;
  view: Set<Element>;
  state: "idle" | "short" | "pending" | "done" | "error";
  error?: string;
  result?: ScoreResult;
  expanded: boolean;
  retry?: ReturnType<typeof setTimeout>;
}

const NEAR_MARGIN = "100% 0px 100% 0px"; // one screen above and below counts as near
const RESCAN_MS = 300;
const SCROLL_RESCAN_MS = 400; // after scrolling stops: pages that load or reveal text without a DOM change
const RETRY_MS = 6000;

class Labeller {
  private units = new Map<Element, Unit>(); // by els[0]
  private byId = new Map<number, Unit>();
  private byEl = new WeakMap<Element, Unit>();
  private nextId = 1;
  private port: chrome.runtime.Port | null = null;
  private overlay: Overlay;
  private highlights = new Highlights();
  private nearIO: IntersectionObserver;
  private viewIO: IntersectionObserver;
  private mo: MutationObserver;
  private rescanTimer?: ReturnType<typeof setTimeout>;
  private dead = false;
  private reported = new Set<string>(); // hashes already counted for the activity view
  private onScroll = () => {
    clearTimeout(this.rescanTimer);
    this.rescanTimer = setTimeout(() => this.scan(), SCROLL_RESCAN_MS);
  };

  constructor(
    private alwaysSpans = false,
    private hidden = new Set<Verdict>(),
  ) {
    this.overlay = new Overlay({ toggle: (id) => this.toggle(id) });
    this.nearIO = new IntersectionObserver((es) => this.onIntersect(es, "near"), { rootMargin: NEAR_MARGIN });
    this.viewIO = new IntersectionObserver((es) => this.onIntersect(es, "view"));
    this.mo = new MutationObserver((records) => {
      if (records.every((r) => this.overlay.ownMutation(r))) return;
      clearTimeout(this.rescanTimer);
      this.rescanTimer = setTimeout(() => this.scan(), RESCAN_MS);
    });
    this.mo.observe(document.documentElement, { childList: true, subtree: true, characterData: true });
    addEventListener("scroll", this.onScroll, { passive: true, capture: true });
    this.scan();
  }

  setAlwaysSpans(on: boolean) {
    if (on === this.alwaysSpans) return;
    this.alwaysSpans = on;
    for (const u of this.byId.values()) if (u.state === "done") this.drawHighlights(u);
  }

  /** Redraw every scored unit when the set of hidden verdicts changes. */
  setHiddenVerdicts(verdicts: Verdict[]) {
    const next = new Set(verdicts);
    if (next.size === this.hidden.size && verdicts.every((v) => this.hidden.has(v))) return;
    this.hidden = next;
    for (const u of this.byId.values()) {
      if (u.state !== "done" && u.state !== "short") continue;
      this.render(u);
      this.drawHighlights(u);
    }
  }

  /** The verdict of a unit that has one: scored, or too short to send. */
  private verdict(u: Unit): Verdict | null {
    return u.result?.verdict ?? (u.state === "short" ? "not_enough_signal" : null);
  }

  /** Whether the unit's verdict was unticked in "Show badges for". Waiting and error badges are never hidden: they
   * have no verdict yet, and hiding an error would hide breakage. */
  private hiddenVerdict(u: Unit): boolean {
    const v = this.verdict(u);
    return (u.state === "done" || u.state === "short") && v !== null && this.hidden.has(v);
  }

  private showSpans(u: Unit): boolean {
    return (u.expanded || this.alwaysSpans) && !this.hiddenVerdict(u);
  }

  /** Count a read text once per page for the activity view. */
  private report(u: Unit) {
    const v = this.verdict(u);
    if (!u.hash || !v || this.reported.has(u.hash)) return;
    this.reported.add(u.hash);
    this.post({ type: "seen", hash: u.hash, site: siteKey(location.hostname), words: u.words, verdict: v });
  }

  destroy() {
    this.dead = true;
    removeEventListener("scroll", this.onScroll, { capture: true });
    this.mo.disconnect();
    this.nearIO.disconnect();
    this.viewIO.disconnect();
    clearTimeout(this.rescanTimer);
    for (const u of this.byId.values()) clearTimeout(u.retry);
    this.highlights.clearAll();
    this.overlay.destroy();
    try {
      this.port?.disconnect();
    } catch {}
    this.units.clear();
    this.byId.clear();
  }

  // ---------------------------------------------------------------------------------------------- messaging

  private connect(): chrome.runtime.Port | null {
    if (this.port) return this.port;
    try {
      const port = chrome.runtime.connect({ name: "authentic" });
      port.onMessage.addListener((m: ToContent) => this.onMessage(m));
      port.onDisconnect.addListener(() => {
        void chrome.runtime.lastError; // read, or Chrome reports it (e.g. this page went into the back/forward cache)
        this.port = null;
        // The service worker restarted: ask again for everything still waiting.
        if (!this.dead) setTimeout(() => this.resendPending(), 200);
      });
      this.port = port;
      return port;
    } catch {
      this.destroy(); // the extension was reloaded or removed: this script is orphaned
      return null;
    }
  }

  private post(msg: ToBackground) {
    try {
      this.connect()?.postMessage(msg);
    } catch {
      this.port = null;
      try {
        this.connect()?.postMessage(msg);
      } catch {
        this.destroy();
      }
    }
  }

  private resendPending() {
    for (const u of this.byId.values()) {
      if (u.state === "pending" && u.hash && u.near.size) {
        this.post({ type: "want", hash: u.hash, text: u.ex.text, priority: this.priority(u) });
      }
    }
  }

  private onMessage(m: ToContent) {
    if (m.type === "loading") return this.overlay.setLoading(m.progress, m.download);
    for (const u of this.byId.values()) {
      if (u.hash !== m.hash || u.state !== "pending") continue;
      if (m.type === "result") {
        u.state = "done";
        u.result = m.result;
        if (m.result.verdict === "not_enough_signal") u.state = "short";
      } else {
        u.state = "error";
        u.error = m.error;
        clearTimeout(u.retry);
        u.retry = setTimeout(() => {
          if (u.state === "error" && u.near.size) this.request(u);
        }, RETRY_MS);
      }
      this.render(u);
      if (this.showSpans(u)) this.drawHighlights(u);
      if (u.state !== "error") this.report(u);
    }
  }

  // --------------------------------------------------------------------------------------------- units

  private scan() {
    if (this.dead) return;
    const adapter = pickAdapter(document, location.hostname);
    const seen = new Set<Element>();
    for (const cand of adapter.find(document)) {
      const key = cand.els[0];
      seen.add(key);
      const u = this.units.get(key);
      if (!u) {
        this.add(cand);
        continue;
      }
      const sameEls = u.cand.els.length === cand.els.length && u.cand.els.every((e, i) => e === cand.els[i]);
      if (!sameEls) {
        this.unobserve(u);
        u.cand = cand;
        this.observe(u);
      }
      u.cand = cand;
      // Re-read units near the viewport now; far ones are re-read when they come near.
      if (u.near.size || !sameEls) this.refresh(u);
    }
    for (const [key, u] of this.units) if (!seen.has(key)) this.remove(u);
  }

  private add(cand: UnitCandidate) {
    const ex = extract(cand.els, cand.skip);
    const u: Unit = {
      id: this.nextId++,
      cand,
      ex,
      words: countWords(ex.text),
      near: new Set(),
      view: new Set(),
      state: "idle",
      expanded: false,
    };
    this.units.set(cand.els[0], u);
    this.byId.set(u.id, u);
    this.observe(u);
  }

  private observe(u: Unit) {
    for (const e of u.cand.els) {
      this.byEl.set(e, u);
      this.nearIO.observe(e);
      this.viewIO.observe(e);
    }
  }

  private unobserve(u: Unit) {
    for (const e of u.cand.els) {
      this.nearIO.unobserve(e);
      this.viewIO.unobserve(e);
      this.byEl.delete(e);
    }
    u.near.clear();
    u.view.clear();
  }

  private remove(u: Unit) {
    if (u.state === "pending" && u.hash) this.post({ type: "drop", hash: u.hash });
    clearTimeout(u.retry);
    this.unobserve(u);
    this.highlights.clear(u.id);
    this.overlay.remove(u.id);
    this.units.delete(u.cand.els[0]);
    this.byId.delete(u.id);
  }

  /** Re-read a unit's text; if it changed (e.g. "see more" expanded), score it afresh. */
  private refresh(u: Unit) {
    const ex = extract(u.cand.els, u.cand.skip);
    if (ex.text === u.ex.text) {
      u.ex = ex; // same text, possibly new nodes: keep offsets pointing at live nodes
      if (this.showSpans(u)) this.drawHighlights(u);
      return;
    }
    if (u.state === "pending" && u.hash) this.post({ type: "drop", hash: u.hash });
    u.ex = ex;
    u.words = countWords(ex.text);
    u.hash = undefined;
    u.result = undefined;
    u.state = "idle";
    u.expanded = false;
    this.highlights.clear(u.id);
    this.overlay.remove(u.id);
    if (u.near.size) this.request(u);
  }

  private priority(u: Unit): Priority {
    return u.view.size ? 0 : 1;
  }

  private async request(u: Unit) {
    if (u.words < MIN_WORDS) {
      u.state = "short"; // never sent; a quiet "too short" badge where it sits inline or the unit asks, else nothing
      this.render(u);
      const text = u.ex.text;
      if (text.trim()) {
        void sha256(text).then((h) => {
          if (u.ex.text !== text || u.state !== "short") return;
          u.hash = h;
          this.report(u);
        });
      }
      return;
    }
    if (u.state === "pending" || u.state === "done") return;
    u.state = "pending";
    this.render(u);
    const text = u.ex.text;
    const hash = u.hash ?? (await sha256(text));
    if (u.ex.text !== text || u.state !== "pending") return; // changed while hashing
    u.hash = hash;
    if (u.near.size) this.post({ type: "want", hash, text, priority: this.priority(u) });
    else {
      u.state = "idle";
      this.render(u);
    }
  }

  private onIntersect(entries: IntersectionObserverEntry[], which: "near" | "view") {
    for (const e of entries) {
      const u = this.byEl.get(e.target);
      if (!u) continue;
      const set = which === "near" ? u.near : u.view;
      const before = set.size > 0;
      if (e.isIntersecting) set.add(e.target);
      else set.delete(e.target);
      const after = set.size > 0;
      if (before === after) continue;
      if (which === "near") {
        if (after) {
          if (!stillValid(u.ex)) this.refresh(u);
          if (u.state === "idle" || u.state === "error") this.request(u);
          this.overlay.setVisible(u.id, true);
        } else {
          // scrolled far away: stop waiting for it
          if (u.state === "pending" && u.hash) {
            this.post({ type: "drop", hash: u.hash });
            u.state = "idle";
            this.overlay.remove(u.id);
          }
          this.overlay.setVisible(u.id, false);
        }
      } else if (u.state === "pending" && u.hash) {
        this.post({ type: "priority", hash: u.hash, priority: this.priority(u) });
      }
    }
  }

  // ---------------------------------------------------------------------------------------- badges

  private render(u: Unit) {
    const quietShort = u.state === "short" && (u.cand.quietShort || (!u.cand.inline && !u.cand.shortPill));
    if (u.state === "idle" || quietShort || this.hiddenVerdict(u)) {
      this.overlay.remove(u.id);
      return;
    }
    this.overlay.upsert({
      id: u.id,
      els: u.cand.els,
      text: u.ex.text,
      texts: u.ex.segments.map((s) => s.node),
      placement: u.cand.placement,
      inline: u.cand.inline,
      state: u.state,
      error: u.error,
      result: u.result,
      expanded: u.expanded,
      highlightsSupported: this.highlights.supported,
    });
    this.overlay.setVisible(u.id, u.near.size > 0);
  }

  private drawHighlights(u: Unit) {
    if (!this.showSpans(u) || !u.result) return this.highlights.clear(u.id);
    if (!stillValid(u.ex)) {
      this.refresh(u);
      if (!u.result) return; // the text changed: it is being rescored
    }
    this.highlights.set(u.id, spanRanges(u.ex, u.result.spans));
  }

  private toggle(id: number) {
    const u = this.byId.get(id);
    if (!u || u.state !== "done") return;
    u.expanded = !u.expanded;
    this.drawHighlights(u);
    this.render(u);
  }
}

// ------------------------------------------------------------------------------------- per-site switch

let labeller: Labeller | null = null;

async function sync() {
  const settings = await getSettings();
  const on = siteEnabled(settings, location.hostname);
  if (on && !labeller) labeller = new Labeller(settings.alwaysSpans, new Set(settings.hiddenVerdicts));
  labeller?.setAlwaysSpans(settings.alwaysSpans);
  labeller?.setHiddenVerdicts(settings.hiddenVerdicts);
  if (!on && labeller) {
    labeller.destroy();
    labeller = null;
  }
}

// Once per page: the shareable build's popup also injects this script into the tab when a site is first switched on.
const page = window as unknown as { __authentic?: true };
if (window.top === window && !page.__authentic) {
  page.__authentic = true;
  void sync();
  chrome.storage.onChanged.addListener((changes, area) => {
    if (area === "local" && changes.settings) void sync();
  });
}
