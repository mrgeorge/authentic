// Controls shared by the popup and the options page (styles in controls.css): an on/off switch, and a small icon
// for a site: its logo on a tile in its colour (src/shared/logos.ts), a monogram for LinkedIn and for sites added
// by hand.

import { LOGOS } from "./logos";

/** `full`: the logo is itself a square tile (Medium's), so it fills the tile, whose colour shows through it. */
const TILES: Record<string, { bg: string; fg?: string; glyph?: string; ring?: boolean; full?: boolean }> = {
  "facebook.com": { bg: "#0866ff" },
  "github.com": { bg: "#181717" },
  "linkedin.com": { bg: "#0a66c2", glyph: "in" },
  "medium.com": { bg: "#ffffff", fg: "#000000", full: true },
  "notion.so": { bg: "#ffffff", fg: "#000000", ring: true },
  "reddit.com": { bg: "#ff4500" },
  "substack.com": { bg: "#ff6719" },
  "threads.com": { bg: "#000000" },
  "x.com": { bg: "#000000" },
};

/** Muted colours for sites without their own: picked by the domain, so a site keeps its colour. */
const OTHER = ["#57606a", "#6e5494", "#2f6f8f", "#8a5a44", "#4d7c4f", "#8c4a6b"];

const GLOBE =
  '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" aria-hidden="true">' +
  '<circle cx="8" cy="8" r="6.3"/><path d="M1.9 8h12.2M8 1.7c1.8 1.8 2.6 3.9 2.6 6.3S9.8 12.5 8 14.3M8 1.7C6.2 3.5 5.4 5.6 5.4 8s.8 4.5 2.6 6.3"/></svg>';

export function siteIcon(site: string | null): HTMLElement {
  const i = document.createElement("span");
  i.className = "site-icon";
  i.setAttribute("aria-hidden", "true");
  if (!site) {
    // every other site
    i.innerHTML = GLOBE;
    i.style.background = "color-mix(in srgb, var(--muted) 18%, transparent)";
    i.style.color = "var(--fg)";
    return i;
  }
  const hash = [...site].reduce((a, c) => (a * 31 + c.charCodeAt(0)) >>> 0, 7);
  const look = TILES[site] ?? { bg: OTHER[hash % OTHER.length], glyph: site[0].toUpperCase() };
  i.style.background = look.bg;
  i.style.color = look.fg ?? "#fff";
  if (look.ring) i.style.boxShadow = "inset 0 0 0 1px rgba(0,0,0,.2)";
  const d = LOGOS[site];
  if (d && !look.glyph) {
    const NS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(NS, "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("fill", "currentColor");
    const path = document.createElementNS(NS, "path");
    path.setAttribute("d", d);
    svg.append(path);
    if (look.full) i.classList.add("full");
    i.append(svg);
  } else i.textContent = look.glyph ?? site[0].toUpperCase();
  return i;
}

/** A checkbox drawn as a switch (still an <input type="checkbox">, with role="switch"). */
export function toggle(label: string, checked = false): HTMLInputElement {
  const box = document.createElement("input");
  box.type = "checkbox";
  box.className = "toggle";
  box.setAttribute("role", "switch");
  box.setAttribute("aria-label", label);
  box.checked = checked;
  return box;
}

/** A row: the site's icon, its name (and a smaller second line), and a switch at the end. */
export function siteRow(site: string | null, name: string, sub: string | null, box: HTMLInputElement): HTMLLabelElement {
  const row = document.createElement("label");
  row.className = "site-row";
  const n = document.createElement("span");
  n.className = "name";
  n.textContent = name;
  if (sub) {
    const s = document.createElement("small");
    s.textContent = sub;
    n.append(s);
  }
  row.append(siteIcon(site), n, box);
  return row;
}
