// Options page: the activity view (what the extension has read, by verdict, over a time window, overall or by
// site), the site switches (the default sites, and every other site), and the advanced settings: "always show
// highlights" and which verdicts get a badge.

import { BUCKETS, bucketOf, SPAN_LABEL, spanStart, summarize, type ActivityEvent, type Bucket, type Span, type Tally } from "../shared/activity";
import { siteIcon, siteRow, toggle } from "../shared/controls";
import { ALL_ORIGINS, DEFAULT_SITES, defaultOn, domainKey, getSettings, originsFor, setSettings, type Settings } from "../shared/settings";
import type { Verdict } from "../shared/types";
import { CHIP_LABEL } from "../shared/wording";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

function el<K extends keyof HTMLElementTagNameMap>(tag: K, cls?: string, text?: string): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

const LABEL: Record<Bucket, string> = {
  ai: "Likely AI",
  mixed: "Part AI",
  unsure: "Unclear",
  human: "Likely human",
  short: "Too short",
};
const SCORED: Bucket[] = BUCKETS.filter((b) => b !== "short");
const scored = (t: Tally) => t.texts - t.by.short.texts;
const pct = (n: number, of: number) => (of ? `${Math.round((100 * n) / of)}%` : "–");
const fmt = (n: number) => n.toLocaleString();

// ---------------------------------------------------------------------------------------------- activity

let span: Span = "today";
let bySite = false;

function bar(t: Tally): HTMLElement {
  const b = el("div", "bar");
  const n = scored(t);
  b.setAttribute("role", "img");
  b.setAttribute("aria-label", SCORED.map((k) => `${LABEL[k]} ${pct(t.by[k].texts, n)}`).join(", "));
  for (const k of SCORED) {
    if (!t.by[k].texts) continue;
    const i = el("i", `b-${k}`);
    i.style.flex = String(t.by[k].texts);
    i.title = `${LABEL[k]}: ${fmt(t.by[k].texts)} (${pct(t.by[k].texts, n)})`;
    b.append(i);
  }
  return b;
}

function stat(value: string, label: string): HTMLElement {
  const s = el("div", "stat");
  s.append(el("b", undefined, value), el("span", undefined, label));
  return s;
}

function renderSummary(all: Tally) {
  const box = $("summary");
  if (!all.texts) {
    box.replaceChildren(el("p", "empty", `Nothing read in this window (${SPAN_LABEL[span].toLowerCase()}).`));
    return;
  }
  const n = scored(all);
  const stats = el("div", "stats");
  stats.append(
    stat(fmt(all.texts), "texts read"),
    stat(fmt(all.words), "words read"),
    stat(fmt(n), "long enough to score"),
    stat(pct(all.by.ai.texts + all.by.mixed.texts, n), "of those read as AI or part AI"),
  );
  const legend = el("div", "legend");
  for (const k of BUCKETS) {
    const item = el("span");
    const share = k === "short" ? `${fmt(all.by.short.texts)} texts, not scored` : `${pct(all.by[k].texts, n)} · ${fmt(all.by[k].texts)}`;
    item.append(el("i", `sw b-${k}`), LABEL[k], el("span", "n", share));
    legend.append(item);
  }
  box.replaceChildren(stats, bar(all), legend);
}

function renderSites(sites: [string, Tally][]) {
  const box = $("sites-table");
  if (!bySite || !sites.length) return box.replaceChildren();
  const table = el("table");
  const head = el("tr");
  for (const [h, c] of [["Site", ""], ["Read", "num"], ["Scored", "num"], ["", ""], ["AI", "num"], ["Unclear", "num"], ["Human", "num"]]) {
    head.append(el("th", c, h));
  }
  table.append(head);
  for (const [site, t] of sites) {
    const n = scored(t);
    const tr = el("tr");
    const name = el("td", "site", site);
    name.title = site;
    const barCell = el("td", "bar-cell");
    if (n) barCell.append(bar(t));
    tr.append(
      name,
      el("td", "num", fmt(t.texts)),
      el("td", "num", fmt(n)),
      barCell,
      el("td", "num", pct(t.by.ai.texts + t.by.mixed.texts, n)),
      el("td", "num", pct(t.by.unsure.texts, n)),
      el("td", "num", pct(t.by.human.texts, n)),
    );
    table.append(tr);
  }
  box.replaceChildren(table);
}

async function renderActivity() {
  const { activity } = await chrome.storage.local.get("activity");
  const log = (activity as ActivityEvent[] | undefined) ?? [];
  const { all, sites } = summarize(log, spanStart(span, Date.now()));
  renderSummary(all);
  renderSites(sites);
  for (const b of document.querySelectorAll<HTMLButtonElement>("#span button")) {
    b.setAttribute("aria-checked", String(b.dataset.span === span));
  }
}

function setupActivity(keep: boolean) {
  const seg = $("span");
  for (const s of Object.keys(SPAN_LABEL) as Span[]) {
    const b = el("button", undefined, SPAN_LABEL[s]);
    b.dataset.span = s;
    b.setAttribute("role", "radio");
    b.addEventListener("click", () => {
      span = s;
      void renderActivity();
    });
    seg.append(b);
  }
  const by = $<HTMLInputElement>("by-site");
  by.addEventListener("change", () => {
    bySite = by.checked;
    void renderActivity();
  });
  const keepBox = $<HTMLInputElement>("keep-activity");
  keepBox.checked = keep;
  keepBox.addEventListener("change", () => void setSettings({ activity: keepBox.checked }));
  $("clear").addEventListener("click", async () => {
    await chrome.storage.local.remove("activity");
    await renderActivity();
  });
  $("activity-note").textContent =
    "Each text counts once per site, with its latest verdict. Only counts are kept, on this computer: when, which " +
    "site, a short fingerprint of the text so a repeat isn't counted twice, its length and its verdict. Never the " +
    "text itself. Kept for 8 days.";
  chrome.storage.onChanged.addListener((changes, area) => {
    if (area === "local" && changes.activity) void renderActivity();
  });
  setInterval(() => void renderActivity(), 30_000); // the windows move
}

// ---------------------------------------------------------------------------------------------- sites

async function setupSites() {
  const s = await getSettings();
  const grid = $("default-sites");
  for (const { site, name, also } of DEFAULT_SITES) {
    const box = toggle(name, s.sites[site] ?? true);
    box.addEventListener("change", async () => {
      const cur = await getSettings();
      await setSettings({ sites: { ...cur.sites, [site]: box.checked } });
    });
    grid.append(siteRow(site, name, [site, ...(also ?? [])].join(" · "), box));
  }
  $("all-row").prepend(siteIcon(null));

  const all = $<HTMLInputElement>("all-sites");
  all.checked = s.allSites && (!__SHARE__ || (await chrome.permissions.contains({ origins: ALL_ORIGINS })));
  if (__SHARE__) $("all-sites-note").append(` Switching it on asks your browser to let this extension read every site.`);
  all.addEventListener("change", () => {
    if (!__SHARE__) return void setSettings({ allSites: all.checked });
    // inside the click: Chrome shows its permission prompt only during a user gesture
    const access = all.checked
      ? chrome.permissions.request({ origins: ALL_ORIGINS })
      : chrome.permissions.remove({ origins: ALL_ORIGINS }).then(() => true);
    void access.then(async (ok) => {
      if (!ok) return void (all.checked = false);
      await setSettings({ allSites: all.checked });
    });
  });

  const input = $<HTMLInputElement>("add-domain");
  $("add-site").addEventListener("submit", (e) => {
    e.preventDefault();
    const key = domainKey(input.value);
    const note = $("other-note");
    if (!key) return void (note.textContent = `“${input.value.trim()}” isn't a site name. Try something like mysite.xyz.`);
    if (defaultOn(key)) return void (note.textContent = `${key} is one of the sites above, on by default.`);
    // inside the submit: Chrome shows its permission prompt only during a user gesture
    const access = __SHARE__ ? chrome.permissions.request({ origins: originsFor(key) }) : Promise.resolve(true);
    void access.then(async (ok) => {
      if (!ok) return void (note.textContent = `The browser didn't allow reading ${key}, so it wasn't added.`);
      const cur = await getSettings();
      await setSettings({ sites: { ...cur.sites, [key]: true } });
      input.value = "";
    });
  });
  await renderOthers();
  chrome.storage.onChanged.addListener((changes, area) => {
    if (area === "local" && changes.settings) void renderOthers();
  });
  chrome.permissions.onAdded?.addListener(() => void renderOthers());
  chrome.permissions.onRemoved?.addListener(() => void renderOthers());
}

/** The added sites, each removable, and in the shareable build a way to give back access Chrome no longer has
 * (switching "All others" off can take it). Greyed out and not editable while "All others" is on: it covers them. */
async function renderOthers() {
  const s = await getSettings();
  const on = s.allSites;
  $("other-sites").classList.toggle("superseded", on);
  $<HTMLInputElement>("add-domain").disabled = on;
  $("add-site").querySelector("button")!.disabled = on;
  const keys = Object.keys(s.sites).filter((k) => s.sites[k] && !defaultOn(k)).sort();
  const items = await Promise.all(
    keys.map(async (key) => {
      const li = el("li");
      li.append(siteIcon(key), el("span", "host", key));
      if (__SHARE__ && !on && !(await chrome.permissions.contains({ origins: originsFor(key) }))) {
        const allow = el("button", undefined, "Allow access");
        allow.addEventListener("click", () => void chrome.permissions.request({ origins: originsFor(key) }));
        li.append(el("span", "warn", "The browser no longer lets it read this site"), allow);
      }
      const remove = el("button", undefined, "Remove");
      remove.disabled = on;
      remove.setAttribute("aria-label", `Remove ${key}`);
      remove.addEventListener("click", async () => {
        const sites = { ...(await getSettings()).sites };
        delete sites[key];
        await setSettings({ sites });
        if (__SHARE__) await chrome.permissions.remove({ origins: originsFor(key) }).catch(() => false);
      });
      li.append(remove);
      return li;
    }),
  );
  $("other-list").replaceChildren(...items);
  $("other-note").textContent = on
    ? "These aren’t needed while “All others” is on, which covers every site."
    : keys.length
      ? "Each covers its subdomains too. You can also add a site from the popup while you're on it."
      : "Or add sites one at a time. You can also add one from the popup while you're on it.";
}

// ---------------------------------------------------------------------------------------------- advanced

/** The verdicts in the order the activity view lists them, named as their badges are on the page. */
const VERDICTS = Object.keys(CHIP_LABEL) as Verdict[];

function setupAdvanced(s: Settings) {
  const spans = $<HTMLInputElement>("always-spans");
  spans.checked = s.alwaysSpans;
  spans.addEventListener("change", () => void setSettings({ alwaysSpans: spans.checked }));

  const boxes = VERDICTS.map((v) => {
    const box = el("input");
    box.type = "checkbox";
    box.checked = !s.hiddenVerdicts.includes(v);
    box.dataset.verdict = v;
    box.addEventListener("change", async () => {
      const hidden = new Set((await getSettings()).hiddenVerdicts);
      if (box.checked) hidden.delete(v);
      else hidden.add(v);
      // kept in the list's order, so the stored value doesn't depend on the order of the clicks
      await setSettings({ hiddenVerdicts: VERDICTS.filter((x) => hidden.has(x)) });
    });
    const row = el("label", "check");
    row.append(box, el("i", `sw b-${bucketOf(v)}`), CHIP_LABEL[v]);
    return row;
  });
  $("verdicts").replaceChildren(...boxes);
  const note = () => {
    const shown = boxes.filter((r) => r.querySelector("input")!.checked).length;
    $("verdicts-note").textContent =
      (shown ? "" : "No badges will show, though texts are still read. ") +
      "A text whose verdict is unticked gets no badge and no highlights. It is still scored and counted in " +
      "Activity. Badges for texts being scored, and for errors, always show.";
  };
  for (const r of boxes) r.querySelector("input")!.addEventListener("change", note);
  note();
}

async function main() {
  // the installed version, to quote in a bug report
  $("version").textContent = `v${chrome.runtime.getManifest().version}`;
  const s = await getSettings();
  setupActivity(s.activity);
  await setupSites();
  setupAdvanced(s);
  await renderActivity();
}

void main();
