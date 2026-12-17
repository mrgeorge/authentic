// The store screenshots (1280x800, 24-bit PNG): each slide is a headline and a crop of a real capture. The Chrome Web
// Store and addons.mozilla.org get the same slides, so none of them names a browser.
//   store/captures/*.png    the extension labeling synthetic pages with the real model (e2e/store-screenshots.mjs)
//   store/screenshots/*.png the slides uploaded to the stores
//   node e2e/store-slides.mjs   (no GPU or build needed)
// With --mac, the same slides at 2880x1800 for the Mac App Store (store/safari/listing.md), into
// store/safari/screenshots/: the 1280x800 layout drawn at 2.25 pixels per point. Each crop comes from
// store/captures/mac/ when that capture exists (the capture scripts' --mac, 2.25x), and otherwise from the 1x capture,
// scaled up.
// Everything inside a crop is the extension's own UI and the model's own verdict, shown at 1:1 so it stays sharp.
// The crop boxes are pixel positions in the captures: after remaking them, look at each slide again.
// Around it: a light page, the brand teal for accents, and the product's AI highlight on one phrase per headline.

import { existsSync, mkdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const root = fileURLToPath(new URL("../", import.meta.url));
const mac = process.argv.includes("--mac");
const SCALE = mac ? 2.25 : 1; // 1280x800 points: 2880x1800 pixels for the Mac App Store
const out = join(root, mac ? "store/safari/screenshots" : "store/screenshots");
mkdirSync(out, { recursive: true });
const png = (p) => `data:image/png;base64,${readFileSync(join(root, p)).toString("base64")}`;
/** A capture as a data URL, with its size in points: the 2.25x one from store/captures/mac/ if --mac and it exists. */
function capture(name) {
  const hi = `store/captures/mac/${name}.png`;
  const file = mac && existsSync(join(root, hi)) ? hi : `store/captures/${name}.png`;
  const buf = readFileSync(join(root, file));
  const scale = file === hi ? SCALE : 1;
  const [w, h] = [buf.readUInt32BE(16), buf.readUInt32BE(20)]; // the PNG's IHDR
  if (mac) console.log(`  ${name}: ${file}${scale === 1 ? " (1x, scaled up)" : ""}`);
  return { url: `data:image/png;base64,${buf.toString("base64")}`, w: Math.round(w / scale), h: Math.round(h / scale) };
}
const cap = Object.fromEntries(["feed", "details", "doc", "popup", "activity"].map((n) => [n, capture(n)]));
const icon = png("icons/icon-128.png");

// Site logos (Simple Icons paths, as in the popup), drawn in one ink color; LinkedIn keeps its monogram.
const logoSrc = readFileSync(join(root, "src/shared/logos.ts"), "utf8");
const path = (site) => logoSrc.match(new RegExp(`"${site.replace(".", "\\.")}": "([^"]+)"`))?.[1];
const SITES = [["linkedin.com", "LinkedIn"], ["x.com", "X"], ["reddit.com", "Reddit"], ["facebook.com", "Facebook"],
  ["threads.com", "Threads"], ["medium.com", "Medium"], ["substack.com", "Substack"], ["notion.so", "Notion"], ["github.com", "GitHub"]];
const logo = ([site, name]) => {
  const d = path(site);
  const glyph = d ? `<svg viewBox="0 0 24 24"><path d="${d}"/></svg>` : `<b class="mono">in</b>`;
  return `<span class="site" title="${name}">${glyph}</span>`;
};

/** A crop of a capture at 1:1 ([x, y, w, h] in the capture's points), placed at left, top on the slide. */
const crop = (img, [x, y, w, h], left, top, cls = "") =>
  `<div class="shot ${cls}" style="left:${left}px;top:${top}px;width:${w}px;height:${h}px;` +
  `background:url(${img.url}) -${x}px -${y}px / ${img.w}px ${img.h}px no-repeat"></div>`;
const hl = (s) => `<mark>${s}</mark>`;
const checks = (items) => `<ul class="checks">${items.map((i) => `<li>${i}</li>`).join("")}</ul>`;
const brand = `<div class="brand"><img src="${icon}"><span>Authentic</span></div>`;

const CSS = `
  * { box-sizing: border-box; margin: 0; padding: 0; }
  :root { --ink: #0f1a1f; --muted: #4a5a62; --teal: #0d9488; --teal-d: #0f766e; --paper: #f6f4ef; --line: #e4e0d6; }
  body { width: 1280px; height: 800px; overflow: hidden; position: relative; background: var(--paper); color: var(--ink);
    font-family: -apple-system, "SF Pro Display", "Segoe UI", system-ui, sans-serif; -webkit-font-smoothing: antialiased; }
  body::before { content: ""; position: absolute; inset: 0; pointer-events: none;
    background: radial-gradient(60% 70% at 100% 0%, rgba(13,148,136,.10), transparent 70%),
                radial-gradient(50% 60% at 0% 100%, rgba(13,148,136,.06), transparent 70%); }
  .brand { position: absolute; top: 44px; left: 72px; display: flex; align-items: center; gap: 12px; font-weight: 700;
    font-size: 22px; letter-spacing: -.01em; }
  .brand img { width: 36px; height: 36px; border-radius: 9px; }
  .eyebrow { font-size: 15px; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; color: var(--teal-d); }
  h1 { font-size: 60px; line-height: 1.06; font-weight: 800; letter-spacing: -.035em; margin-top: 18px; }
  h1.wide { font-size: 52px; margin-top: 10px; }
  mark { color: inherit; background: #f5d0fe; border-radius: 6px; padding: 0 .12em; margin: 0 -.04em;
    box-decoration-break: clone; -webkit-box-decoration-break: clone; }
  .sub { font-size: 23px; line-height: 1.42; color: var(--muted); margin-top: 22px; }
  .checks { list-style: none; margin-top: 30px; display: grid; gap: 15px; }
  .checks li { font-size: 21px; font-weight: 600; display: flex; align-items: center; gap: 14px; }
  .checks li::before { content: ""; flex: none; width: 26px; height: 26px; border-radius: 50%; background: var(--teal)
    url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='white' stroke-width='3.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M6 12.5l4 4 8-9'/%3E%3C/svg%3E") center / 16px no-repeat; }
  .shot { position: absolute; border-radius: 14px; box-shadow: 0 1px 0 rgba(0,0,0,.04), 0 24px 60px rgba(15,26,31,.16), 0 0 0 1px rgba(15,26,31,.08); }
  .bleed { border-bottom-left-radius: 0; border-bottom-right-radius: 0; }
  .left { position: absolute; left: 72px; top: 150px; width: 500px; }
  .top { position: absolute; left: 72px; right: 72px; top: 112px; }
  .top .sub { margin-top: 12px; font-size: 22px; }
  .sites { display: flex; align-items: center; gap: 18px; margin-top: 38px; }
  .sites .label { font-size: 14px; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); margin-right: 4px; }
  .site svg { width: 24px; height: 24px; fill: #33434b; display: block; }
  .site .mono { display: grid; place-items: center; width: 24px; height: 24px; border-radius: 5px; background: #33434b;
    color: var(--paper); font: 800 15px/1 -apple-system, system-ui, sans-serif; letter-spacing: -.04em; }
  .eg { position: absolute; left: 1022px; top: 272px; font-size: 14px; font-weight: 600; color: var(--muted); }
  .callout { position: absolute; background: var(--ink); color: #fff; font-size: 17px; font-weight: 600; line-height: 1.3;
    padding: 12px 16px; border-radius: 12px; box-shadow: 0 12px 30px rgba(15,26,31,.25); }
  .callout::after { content: ""; position: absolute; width: 14px; height: 14px; background: var(--ink); transform: rotate(45deg); }
  .callout.down::after { left: 26px; bottom: -6px; }
  .callout.left::after { left: -6px; top: 18px; }
  .stat { position: absolute; background: #fff; border-radius: 16px; padding: 22px 26px; box-shadow: 0 0 0 1px var(--line), 0 18px 44px rgba(15,26,31,.10); }
  .stat b { display: block; font-size: 54px; font-weight: 800; letter-spacing: -.04em; color: var(--teal-d); line-height: 1; }
  .stat span { display: block; font-size: 17px; color: var(--muted); line-height: 1.35; margin-top: 8px; }
  .pill { position: absolute; display: inline-flex; align-items: center; gap: 10px; background: #fff; border-radius: 999px;
    padding: 12px 20px 12px 14px; font-size: 18px; font-weight: 700; box-shadow: 0 0 0 1px var(--line), 0 14px 34px rgba(15,26,31,.14); }
  .pill i { display: grid; place-items: center; width: 30px; height: 30px; border-radius: 50%; background: #ccfbf1; }
  .pill svg { width: 17px; height: 17px; stroke: var(--teal-d); fill: none; stroke-width: 2.4; stroke-linecap: round; stroke-linejoin: round; }
`;
const lock = `<svg viewBox="0 0 24 24"><rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/></svg>`;
const fade = (top, h = 120) =>
  `<div style="position:absolute;left:0;right:0;top:${top}px;height:${h}px;background:linear-gradient(rgba(246,244,239,0),var(--paper))"></div>`;

const SLIDES = {
  // The feed, labeled: the pitch in one picture.
  "1-feed": `${brand}
    <div class="left" style="top:168px">
      <div class="eyebrow">AI detector for your feed</div>
      <h1>Spot ${hl("AI‑written")} posts as you scroll</h1>
      <p class="sub">Every post gets a label right where you read it. No copy‑pasting, no right‑clicking.</p>
      <div class="sites"><span class="label">Works on</span>${SITES.slice(0, 6).map(logo).join("")}<span class="label" style="margin-left:2px">+3</span></div>
    </div>
    ${crop(cap.feed, [361, 66, 558, 734], 652, 112, "bleed")}
    <div class="callout down" style="left:793px;top:52px">Labels sit in the post header</div>`,

  // A post with its details open: the highlights and the card.
  "2-details": `${brand}
    <div class="top">
      <h1 class="wide">See ${hl("which passages")} read as AI</h1>
      <p class="sub">Click a label for highlights, the strength of the signal, and how much of the text reads as AI.</p>
    </div>
    ${crop(cap.details, [361, 53, 558, 534], 227, 244)}
    ${crop(cap.details, [936, 70, 329, 317], 725, 292)}`,

  // Long documents, section by section. A spare: the store takes five screenshots.
  "6-doc": `${brand}
    <div class="top">
      <h1 class="wide">Docs and articles, ${hl("section by section")}</h1>
      <p class="sub">Notion pages, Medium and Substack posts, GitHub threads: each section gets its own label.</p>
    </div>
    ${crop(cap.doc, [72, 62, 1168, 520], 56, 254)}
    ${fade(670, 130)}`,

  // The activity view, over a made-up week (e2e/store-activity.mjs), marked as example data.
  "3-activity": `${brand}
    <div class="top">
      <h1 class="wide">How much of ${hl("your feed")} reads as AI?</h1>
      <p class="sub">A week of reading at a glance, site by site. Only counts are kept, on your computer.</p>
    </div>
    ${crop(cap.activity, [0, 0, 728, 526], 276, 262)}
    <div class="eg">Example data</div>`,

  // Privacy: the popup, which says where the model runs.
  "4-private": `${brand}
    <div class="left" style="top:180px;width:560px">
      <div class="eyebrow">Private by design</div>
      <h1>Nothing leaves<br>${hl("your computer")}</h1>
      <p class="sub">The model runs on your GPU, inside your browser. No server ever sees what you read.</p>
      ${checks(["No account, no sign‑up", "No servers, no tracking", "Free and open source"])}
    </div>
    ${crop(cap.popup, [942, 10, 320, 446], 800, 156)}
    <div class="pill" style="left:792px;top:628px"><i>${lock}</i>Text never leaves your browser</div>`,

  // Calibration: careful with human writing.
  "5-careful": `${brand}
    <div class="left" style="top:180px;width:520px">
      <div class="eyebrow">Careful with human writing</div>
      <h1>A signal, not an ${hl("accusation")}</h1>
      <p class="sub">Calibrated to give at most 1 in 100 human texts an AI label. Too short to tell? No label at all.</p>
      ${checks(["Clear strength cue on every label", "Tells AI‑edited from AI‑generated", "Says “unclear” when it’s unclear"])}
    </div>
    ${crop(cap.details, [936, 70, 329, 317], 796, 140)}
    <div class="stat" style="left:796px;top:489px;width:329px"><b>0.7%</b><span>of 50,000 human web documents from before ChatGPT got an AI label</span></div>`,
};

const browser = await chromium.launch({ channel: "chromium" });
for (const [name, html] of Object.entries(SLIDES)) {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: SCALE });
  await page.setContent(`<!doctype html><meta charset="utf-8"><style>${CSS}</style>${html}`);
  await page.evaluate(() => document.fonts.ready);
  await page.screenshot({ path: join(out, `${name}.png`) });
  await page.close();
}
await browser.close();
console.log(`  written to ${out}`);
