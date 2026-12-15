// Popup: the current site's switch, every site's switch (the default sites, "All others" and the sites added one
// at a time), and the scorer (local server or in-browser engine) and its status. The shareable build
// (src/shared/flavor.d.ts) has only the in-browser engine, and asks Chrome for access to a site the first time it is
// switched on there (other than the adapted sites, which it always has).

import { siteRow, toggle } from "../shared/controls";
import {
  ALL_ORIGINS,
  DEFAULT_SITES,
  defaultOn,
  getSettings,
  originsFor,
  setSettings,
  siteEnabled,
  siteKey,
  switchKey,
  type BackendChoice,
} from "../shared/settings";
import type { EngineStatus, Health } from "../shared/types";
import { engineFailure } from "../shared/wording";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

/** The active tab's host, the match pattern for its origin, and its id; null off http(s) pages. */
async function currentTab(): Promise<{ host: string; tabId?: number } | null> {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  try {
    const u = new URL(tab?.url ?? "");
    if (u.protocol !== "http:" && u.protocol !== "https:") return null;
    return { host: u.hostname, tabId: tab?.id };
  } catch {
    return null;
  }
}

let polling: ReturnType<typeof setTimeout> | undefined;

async function showHealth() {
  clearTimeout(polling);
  const res = (await chrome.runtime.sendMessage({ type: "health" })) as
    | { ok: true; health: Health; engine?: EngineStatus }
    | { ok: false; error?: string; engine?: EngineStatus };
  const status = $("status");
  const detail = $("server");
  const bar = $<HTMLProgressElement>("progress");
  const engine = res.engine;
  bar.hidden = engine?.state !== "loading";
  if (engine) bar.value = engine.progress;
  if (res.ok && engine && engine.state !== "ready") {
    status.textContent = __DOWNLOAD__ && engine.download ? "downloading model" : "loading model";
    status.className = "status";
    detail.textContent = engine.text;
    polling = setTimeout(showHealth, 500);
  } else if (res.ok) {
    status.textContent = __SHARE__ ? "ready" : `${res.health.backend} backend`;
    status.className = "status ok";
    // the model's name and version only on hover: they mean nothing to most people
    status.title = `${res.health.model} · ${res.health.version}${engine?.adapter ? ` · ${engine.adapter}` : ""}`;
    detail.textContent = "";
  } else if (engine) {
    status.textContent = "engine failed";
    status.className = "status";
    detail.textContent = engineFailure(res.error, navigator.userAgent);
  } else {
    status.textContent = "scorer offline";
    status.className = "status";
    detail.textContent = "Start it with: uv run python -m authentic.server";
  }
}

function showBackend(b: BackendChoice) {
  $("browser-opts").hidden = !__SHARE__ && b !== "browser";
  if (__SHARE__) return; // only the in-browser engine, and none of the dev build's options in the page
  $("server-opts").hidden = b !== "server";
}

/** The switch at the top: the current tab's site. Re-read whenever the settings change (the list below has the
 * same switch for a default site). */
let shownKey = ""; // the site the switch is for, as last shown: the click needs it without waiting (setupThisSite)

async function renderThisSite(tab: { host: string; tabId?: number } | null) {
  const box = $<HTMLInputElement>("site");
  if (!tab) {
    box.disabled = true;
    $("site-note").textContent = "Not available on this page.";
    return;
  }
  const settings = await getSettings();
  const { host } = tab;
  const def = defaultOn(host);
  const key = (shownKey = switchKey(settings, host));
  const viaAll = !def && settings.allSites; // on through "All others"
  const asks = __SHARE__ && !def;
  const granted = !asks || (await chrome.permissions.contains({ origins: viaAll ? ALL_ORIGINS : originsFor(key) }));
  $("host").textContent = def ? DEFAULT_SITES.find((d) => d.site === key)?.name ?? key : siteKey(host);
  box.checked = siteEnabled(settings, host) && granted;
  box.disabled = viaAll;
  $("site-note").textContent = def
    ? ""
    : viaAll
      ? "On through “All others” below."
      : box.checked
        ? `On for ${key} and its subdomains.`
        : asks
          ? "Switching it on asks your browser to let this extension read this site."
          : "";
}

function setupThisSite(tab: { host: string; tabId?: number } | null) {
  const box = $<HTMLInputElement>("site");
  if (!tab) return;
  const { host, tabId } = tab;
  box.addEventListener("change", () => {
    const def = defaultOn(host);
    const key = shownKey;
    if (!__SHARE__ || def) return void setSite(key, def, box.checked);
    // started inside the click, before any await: browsers show the permission prompt only during a user gesture,
    // and Firefox only while the click's own handler runs
    const origins = originsFor(key);
    const access = box.checked
      ? chrome.permissions.request({ origins })
      : chrome.permissions.remove({ origins }).then(() => true);
    void access.then(async (ok) => {
      if (!ok) return void (box.checked = false);
      await setSite(key, def, box.checked);
      // the registered content script covers later visits; this tab needs it now
      if (box.checked && tabId !== undefined) {
        await chrome.scripting.executeScript({ target: { tabId }, files: ["content.js"] }).catch(() => {});
      }
    });
  });
}

/** A default site's switch is kept either way; another site is added when on and dropped when off. */
async function setSite(key: string, def: boolean, on: boolean) {
  const sites = { ...(await getSettings()).sites };
  if (def || on) sites[key] = on;
  else delete sites[key];
  await setSettings({ sites });
}

const SHOWN = 4; // default sites listed before "Show all"
let showAll = false;

/** Every default site with its switch, "All others", and the sites added one at a time (greyed out while "All
 * others" is on, which covers them). */
async function renderSites() {
  const s = await getSettings();
  const list = DEFAULT_SITES.map(({ site, name }) => {
    const box = toggle(name, s.sites[site] ?? true);
    box.addEventListener("change", () => void setSite(site, true, box.checked));
    return siteRow(site, name, null, box);
  });
  list.forEach((row, i) => (row.hidden = !showAll && i >= SHOWN));
  $("default-sites").replaceChildren(...list);
  const more = $<HTMLButtonElement>("show-all");
  more.textContent = showAll ? "Show fewer" : `Show all ${DEFAULT_SITES.length}`;
  more.setAttribute("aria-expanded", String(showAll));

  const allGranted = !__SHARE__ || (await chrome.permissions.contains({ origins: ALL_ORIGINS }));
  const all = toggle("All others", s.allSites && allGranted);
  all.id = "all-sites";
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
  const rows: HTMLElement[] = [siteRow(null, "All others", "Articles and long text on any site", all)];
  const added = Object.keys(s.sites).filter((k) => s.sites[k] && !defaultOn(k)).sort();
  for (const key of added) {
    const box = toggle(key, true);
    box.disabled = s.allSites;
    box.addEventListener("change", async () => {
      if (box.checked) return; // only listed while on: switching one off drops it
      await setSite(key, false, false);
      if (__SHARE__) await chrome.permissions.remove({ origins: originsFor(key) }).catch(() => false);
    });
    const row = siteRow(key, key, null, box);
    if (s.allSites) row.classList.add("superseded");
    rows.push(row);
  }
  $("other-sites").replaceChildren(...rows);
  $("other-note").textContent =
    s.allSites && added.length ? "The sites added one at a time aren't needed while “All others” is on." : "";
}

async function main() {
  const settings = await getSettings();
  const tab = await currentTab();
  setupThisSite(tab);
  await renderThisSite(tab);
  $("show-all").addEventListener("click", () => {
    showAll = !showAll;
    void renderSites();
  });
  await renderSites();
  const refresh = () => void Promise.all([renderThisSite(tab), renderSites()]);
  chrome.storage.onChanged.addListener((changes, area) => {
    if (area === "local" && changes.settings) refresh();
  });
  chrome.permissions.onAdded?.addListener(refresh);
  chrome.permissions.onRemoved?.addListener(refresh);

  const spans = $<HTMLInputElement>("always-spans");
  spans.checked = settings.alwaysSpans;
  spans.addEventListener("change", () => void setSettings({ alwaysSpans: spans.checked }));
  $("options").addEventListener("click", (e) => {
    e.preventDefault();
    void chrome.runtime.openOptionsPage();
  });
  // the installed version, to quote in a bug report
  $("version").textContent = `v${chrome.runtime.getManifest().version}`;

  for (const r of document.querySelectorAll<HTMLInputElement>('input[name="backend"]')) {
    r.checked = r.value === settings.backend;
    r.addEventListener("change", async () => {
      if (!r.checked) return;
      await setSettings({ backend: r.value as BackendChoice });
      showBackend(r.value as BackendChoice);
      await showHealth();
    });
  }
  showBackend(settings.backend);
  // the dev build's scorer options (the share build has neither)
  if (!__SHARE__) {
    const modelUrl = $<HTMLInputElement>("model-url");
    modelUrl.value = settings.modelUrl;
    modelUrl.addEventListener("change", async () => {
      const v = modelUrl.value.trim();
      if (v === "" || /^https?:\/\//.test(v)) {
        await setSettings({ modelUrl: v });
        await showHealth();
      }
    });

    const port = $<HTMLInputElement>("port");
    port.value = String(settings.port);
    port.addEventListener("change", async () => {
      const p = Number(port.value);
      if (Number.isInteger(p) && p > 0 && p < 65536) {
        await setSettings({ port: p });
        await showHealth();
      }
    });
  }

  await showHealth();
}

void main();
