// Settings, in chrome.storage.local. Nothing here ever leaves the machine.

import sites from "./sites.json";
import type { Verdict } from "./types";

export const DEFAULT_PORT = 8787;
export const MIN_WORDS = 75; // the server's rule; units under it are never sent
/** Sites with an adapter: labeling is on by default there, off elsewhere until switched on in the popup (or
 * everywhere, with `allSites`). */
/** A default site: its settings key and name, and its other domains (twitter.com for x.com), all one switch. In
 * alphabetical order by name, as the popup and the options page list them. */
export const DEFAULT_SITES: { site: string; name: string; also?: string[] }[] = [...sites.sites].sort((a, b) =>
  a.name.localeCompare(b.name, "en"),
);
/** Every domain of every default site (the share manifest's matches). */
export const ADAPTED_SITES: string[] = DEFAULT_SITES.flatMap((s) => [s.site, ...(s.also ?? [])]);

/** Where scoring runs: the local /score server, or the model itself in this browser (WebGPU). */
export type BackendChoice = "server" | "browser";

export interface Settings {
  port: number;
  backend: BackendChoice;
  modelUrl: string; // the browser engine's weights: "" for the built-in copy (Firefox: the pinned download), else an http(s) folder
  sites: Record<string, boolean>; // hostname (or a default site, for all its subdomains) -> on/off, overriding the default
  allSites: boolean; // every site without an adapter: read the article, or else the prose passages on screen
  alwaysSpans: boolean; // highlight spans as soon as a text is scored, without clicking its badge
  /** Verdicts whose badges (and highlights) aren't drawn; the text is still scored and counted. A list of the
   * hidden ones rather than a map of all five: getSettings merges only the top level, so a verdict added later
   * is shown without a migration. */
  hiddenVerdicts: Verdict[];
  activity: boolean; // keep counts of what was scored (src/shared/activity.ts), on this machine only
}

export const DEFAULTS: Settings = {
  port: DEFAULT_PORT,
  backend: "server",
  modelUrl: "",
  sites: {},
  allSites: false,
  alwaysSpans: false,
  hiddenVerdicts: [],
  activity: true,
};

export function siteKey(hostname: string): string {
  return hostname.replace(/^www\./, "");
}

/** The default site a hostname belongs to ("gist.github.com" -> "github.com", "twitter.com" -> "x.com"), or null. */
export function defaultSite(hostname: string): string | null {
  const h = siteKey(hostname);
  const on = (s: string) => h === s || h.endsWith("." + s);
  return DEFAULT_SITES.find((d) => on(d.site) || d.also?.some(on))?.site ?? null;
}

export function defaultOn(hostname: string): boolean {
  return defaultSite(hostname) !== null;
}

/** The added site (options page or popup) a hostname belongs to: the most specific entry in `sites` that is the
 * host or a parent domain of it ("blog.mysite.xyz" -> "mysite.xyz"), or null. Not for default sites. */
export function addedSite(settings: Settings, hostname: string): string | null {
  const parts = siteKey(hostname).split(".");
  for (let i = 0; i < parts.length - 1 || i === 0; i++) {
    const k = parts.slice(i).join(".");
    if (settings.sites[k]) return k;
  }
  return null;
}

/** On a default site, its one switch (the same in the popup and the options page, for all its domains), on
 * unless switched off. Elsewhere on with "All others", else when the site (or a parent domain) was added. */
export function siteEnabled(settings: Settings, hostname: string): boolean {
  const d = defaultSite(hostname);
  return d ? settings.sites[d] ?? true : settings.allSites || addedSite(settings, hostname) !== null;
}

/** The settings key the popup's switch writes for a hostname: the default site's, else the added entry that
 * covers it, else the host's own. */
export function switchKey(settings: Settings, hostname: string): string {
  return defaultSite(hostname) ?? addedSite(settings, hostname) ?? siteKey(hostname);
}

/** A domain typed into the options page, cleaned up ("https://www.MySite.xyz/page" -> "mysite.xyz"), or null
 * when it isn't one. */
export function domainKey(input: string): string | null {
  let h = input.trim().toLowerCase();
  if (!h) return null;
  try {
    h = new URL(/^[a-z][a-z0-9+.-]*:\/\//.test(h) ? h : `https://${h}`).hostname;
  } catch {
    return null;
  }
  h = siteKey(h.replace(/\.$/, ""));
  const ip = /^\d{1,3}(\.\d{1,3}){3}$/.test(h);
  return ip || h === "localhost" || /^([a-z0-9]([a-z0-9-]*[a-z0-9])?\.)+[a-z][a-z0-9-]*[a-z0-9]$/.test(h) ? h : null;
}

/** What "All others" asks for in the shareable build. */
export const ALL_ORIGINS = ["https://*/*", "http://*/*"];

/** The host permissions an added site needs in the shareable build: the domain and its subdomains. */
export function originsFor(key: string): string[] {
  const exact = key === "localhost" || /^\d{1,3}(\.\d{1,3}){3}$/.test(key);
  return exact ? [`https://${key}/*`, `http://${key}/*`] : [`https://*.${key}/*`, `http://*.${key}/*`];
}

export function countWords(text: string): number {
  return text.split(/\s+/).filter(Boolean).length;
}

export async function getSettings(): Promise<Settings> {
  const { settings } = await chrome.storage.local.get("settings");
  const s: Settings = { ...DEFAULTS, ...(settings ?? {}) };
  // the shareable build has one scorer: the engine in this browser, with its built-in weights (in Firefox, the ones it
  // downloads from the pinned Hugging Face commit: src/engine/weights.ts)
  return __SHARE__ ? { ...s, backend: "browser", modelUrl: "" } : s;
}

export async function setSettings(patch: Partial<Settings>): Promise<Settings> {
  const next = { ...(await getSettings()), ...patch };
  await chrome.storage.local.set({ settings: next });
  return next;
}

export async function sha256(text: string): Promise<string> {
  const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, "0")).join("");
}
