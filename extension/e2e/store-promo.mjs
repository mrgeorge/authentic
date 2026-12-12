// Chrome Web Store promo tiles, drawn in HTML and saved as 24-bit PNG (no alpha):
//   store/promo/small-440x280.png     the small tile, shown in search results and category pages
//   store/promo/marquee-1400x560.png  the marquee, shown if the item is featured
//   node e2e/store-promo.mjs          (no GPU or build needed)
// Following the store's image guidance: the whole canvas filled with a saturated colour, the brand first, little
// text, no screenshots, and still legible at half size. The post and card in the marquee are illustrations, not
// screenshots: grey lines for text.

import { mkdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const out = fileURLToPath(new URL("../store/promo/", import.meta.url));
mkdirSync(out, { recursive: true });
const icon = `data:image/png;base64,${readFileSync(fileURLToPath(new URL("../icons/icon-128.png", import.meta.url))).toString("base64")}`;

// The look matches the store screenshots (e2e/store-slides.mjs): the brand teal, kept bright and blue-leaning (no
// dark green), white cards, and the product's own pink AI highlight on the key phrase.
const BASE = `
  * { box-sizing: border-box; margin: 0; }
  body { width: var(--w); height: var(--h); overflow: hidden; position: relative; color: #fff;
    font-family: -apple-system, "SF Pro Display", "Segoe UI", system-ui, sans-serif; -webkit-font-smoothing: antialiased;
    background: linear-gradient(105deg, #0b8a80 0%, #0d9488 45%, #17a9a0 100%); }
  body::before { content: ""; position: absolute; inset: 0; pointer-events: none;
    background: radial-gradient(70% 90% at 100% 0%, rgba(153,246,228,.30), transparent 70%); }
  .icon { display: block; border-radius: 22%; box-shadow: 0 0 0 3px #fff, 0 10px 26px rgba(4,47,46,.22); }
  .name { font-weight: 800; letter-spacing: -.035em; line-height: 1; }
  mark { color: #0f1a1f; background: #f5d0fe; border-radius: .14em; padding: 0 .12em; }
  .pill { display: inline-flex; align-items: center; gap: .45em; border-radius: 999px; background: #fdf4ff; color: #86198f;
    font-weight: 700; white-space: nowrap; }
  .pill i { width: .5em; height: .5em; border-radius: 50%; background: #c026d3; }
`;

const SMALL = `<style>${BASE}
  body { --w: 440px; --h: 280px; display: flex; flex-direction: column; justify-content: center; padding: 0 36px; }
  .row { display: flex; align-items: center; gap: 18px; }
  .icon { width: 72px; height: 72px; }
  .name { font-size: 54px; }
  .tag { font-size: 25px; font-weight: 700; letter-spacing: -.015em; line-height: 1.3; margin-top: 26px; }
</style>
<div class="row"><img class="icon" src="${icon}"><div class="name">Authentic</div></div>
<div class="tag">Spot <mark>AI‑written</mark> posts<br>as you scroll</div>`;

const line = (w, hl = false) => `<div class="ln${hl ? " hl" : ""}" style="width:${w}%"></div>`;
const MARQUEE = `<style>${BASE}
  body { --w: 1400px; --h: 560px; display: grid; grid-template-columns: 1fr 560px; align-items: center; gap: 40px; padding: 0 90px; }
  .row { display: flex; align-items: center; gap: 26px; }
  .icon { width: 100px; height: 100px; }
  .name { font-size: 92px; }
  .tag { font-size: 44px; font-weight: 800; letter-spacing: -.03em; line-height: 1.15; margin-top: 34px; }
  .small { font-size: 22px; margin-top: 20px; color: rgba(255,255,255,.88); font-weight: 500; }
  .stage { position: relative; }
  .post { background: #fff; border-radius: 16px; padding: 26px 28px 28px; color: #0f1a1f;
    box-shadow: 0 0 0 1px rgba(4,47,46,.10), 0 28px 60px rgba(4,47,46,.28); }
  .head { display: flex; align-items: center; gap: 14px; margin-bottom: 22px; }
  .av { width: 50px; height: 50px; border-radius: 50%; background: #cbd5e1; }
  .who { width: 112px; height: 14px; border-radius: 7px; background: #33434b; }
  .sub { width: 76px; height: 10px; border-radius: 5px; background: #cbd5e1; margin-top: 8px; }
  .post .pill { font-size: 17px; padding: 6px 13px 6px 11px; }
  .ln { height: 13px; border-radius: 4px; background: #d6dbdf; margin: 0 0 13px; }
  .ln.hl { background: #f0c4f8; }
  .gap { height: 10px; }
  .card { position: absolute; right: -34px; bottom: -40px; width: 250px; background: #fff; border-radius: 14px;
    padding: 18px 20px 20px; color: #0f1a1f; box-shadow: 0 0 0 1px rgba(4,47,46,.10), 0 22px 50px rgba(4,47,46,.30); }
  .card .t { display: flex; align-items: center; gap: 9px; font-size: 17px; font-weight: 700; }
  .card .t i { width: 9px; height: 9px; border-radius: 50%; background: #c026d3; }
  .card .s { font-size: 14px; font-weight: 600; color: #4a5a62; margin-top: 6px; }
  .scale { display: flex; gap: 3px; margin-top: 16px; height: 9px; }
  .scale i { border-radius: 2px; }
  .scale i:first-child { border-radius: 5px 2px 2px 5px; } .scale i:last-child { border-radius: 2px 5px 5px 2px; }
  .lbl { display: flex; justify-content: space-between; font-size: 12px; color: #4a5a62; margin-top: 6px; }
  .lbl b { color: #a21caf; }
</style>
<div>
  <div class="row"><img class="icon" src="${icon}"><div class="name">Authentic</div></div>
  <div class="tag">Spot <mark>AI‑written</mark> posts<br>as you scroll</div>
  <div class="small">Runs on your device. Nothing leaves your browser.</div>
</div>
<div class="stage">
  <div class="post">
    <div class="head"><div class="av"></div><div><div class="who"></div><div class="sub"></div></div>
      <span class="pill" style="margin-left:14px"><i></i>Reads as AI</span></div>
    ${line(92)}${line(70, true)}<div class="gap"></div>${line(96, true)}${line(88, true)}${line(60, true)}<div class="gap"></div>${line(94)}${line(52)}
  </div>
  <div class="card">
    <div class="t"><i></i>Reads as AI‑generated</div>
    <div class="s">Strong signal</div>
    <div class="scale"><i style="flex:16;background:#99e0d6"></i><i style="flex:64;background:#bfd3fb"></i><i style="flex:20;background:#c026d3"></i></div>
    <div class="lbl"><span>Human</span><span>Unclear</span><b>AI</b></div>
  </div>
</div>`;

const browser = await chromium.launch({ channel: "chromium" });
for (const [file, html, width, height] of [
  ["small-440x280.png", SMALL, 440, 280],
  ["marquee-1400x560.png", MARQUEE, 1400, 560],
]) {
  const page = await browser.newPage({ viewport: { width, height }, deviceScaleFactor: 1 });
  await page.setContent(`<!doctype html><meta charset="utf-8">${html}`);
  await page.evaluate(() => document.fonts.ready);
  await page.screenshot({ path: join(out, file) });
  await page.close();
}
await browser.close();
console.log(`  written to ${out}`);
