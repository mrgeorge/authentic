// Chrome Web Store promo tiles, drawn in HTML and saved as 24-bit PNG (no alpha):
//   store/promo/small-440x280.png     the small tile, shown in search results and category pages
//   store/promo/marquee-1400x560.png  the marquee, shown if the item is featured
//   node e2e/store-promo.mjs          (no GPU or build needed)
// Following the store's image guidance: the whole canvas filled with a saturated colour, the brand first, little
// text, no screenshots, and still legible at half size. The post in the marquee is an illustration, not a
// screenshot: grey lines for text.

import { mkdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const out = fileURLToPath(new URL("../store/promo/", import.meta.url));
mkdirSync(out, { recursive: true });
const icon = `data:image/png;base64,${readFileSync(fileURLToPath(new URL("../icons/icon-128.png", import.meta.url))).toString("base64")}`;

const BASE = `
  * { box-sizing: border-box; margin: 0; }
  body { width: var(--w); height: var(--h); overflow: hidden; font-family: -apple-system, "SF Pro Display", "Segoe UI", system-ui, sans-serif;
    color: #fff; background: radial-gradient(120% 140% at 0% 0%, #14b8a6 0%, #0f766e 45%, #134e4a 100%); }
  .icon { display: block; border-radius: 22%; box-shadow: 0 0 0 3px rgba(255,255,255,.9), 0 10px 30px rgba(0,0,0,.25); }
  .name { font-weight: 800; letter-spacing: -.03em; line-height: 1; }
  .pill { display: inline-flex; align-items: center; gap: .45em; border-radius: 999px; background: #fdf4ff; color: #86198f;
    font-weight: 700; white-space: nowrap; box-shadow: 0 6px 18px rgba(0,0,0,.18); }
  .pill i { width: .5em; height: .5em; border-radius: 50%; background: #c026d3; }
  .tag { color: rgba(255,255,255,.88); font-weight: 500; }
`;

const SMALL = `<style>${BASE}
  body { --w: 440px; --h: 280px; display: flex; flex-direction: column; justify-content: center; padding: 0 36px; }
  .row { display: flex; align-items: center; gap: 18px; }
  .icon { width: 72px; height: 72px; }
  .name { font-size: 54px; }
  .under { display: flex; align-items: center; gap: 12px; margin-top: 26px; }
  .pill { font-size: 19px; padding: 7px 15px 7px 13px; }
  .tag { font-size: 19px; }
</style>
<div class="row"><img class="icon" src="${icon}"><div class="name">Authentic</div></div>
<div class="under"><span class="pill"><i></i>Reads as AI</span><span class="tag">labels as you scroll</span></div>`;

const line = (w, hl = false) => `<div class="ln${hl ? " hl" : ""}" style="width:${w}%"></div>`;
const MARQUEE = `<style>${BASE}
  body { --w: 1400px; --h: 560px; display: grid; grid-template-columns: 1fr 560px; align-items: center; gap: 40px; padding: 0 90px; }
  .row { display: flex; align-items: center; gap: 26px; }
  .icon { width: 108px; height: 108px; }
  .name { font-size: 96px; }
  .tag { font-size: 34px; margin-top: 30px; line-height: 1.25; max-width: 600px; }
  .small { font-size: 22px; margin-top: 18px; color: rgba(255,255,255,.75); }
  .post { background: #fff; border-radius: 18px; padding: 28px 30px 32px; color: #1f2328; transform: rotate(-2deg);
    box-shadow: 0 30px 70px rgba(0,0,0,.35); }
  .head { display: flex; align-items: center; gap: 14px; margin-bottom: 22px; }
  .av { width: 52px; height: 52px; border-radius: 50%; background: #cbd5e1; }
  .who { width: 120px; height: 14px; border-radius: 7px; background: #475569; }
  .sub { width: 80px; height: 10px; border-radius: 5px; background: #cbd5e1; margin-top: 8px; }
  .pill { font-size: 17px; padding: 6px 13px 6px 11px; box-shadow: none; }
  .ln { height: 13px; border-radius: 7px; background: #d0d7de; margin: 0 0 14px; }
  .ln.hl { background: #e9b5f2; box-shadow: 0 0 0 5px #f5d0fe; }
  .gap { height: 10px; }
  .scale { display: flex; gap: 4px; margin-top: 26px; height: 12px; }
  .scale i { border-radius: 3px; } .scale i:first-child { border-radius: 6px 3px 3px 6px; } .scale i:last-child { border-radius: 3px 6px 6px 3px; }
</style>
<div>
  <div class="row"><img class="icon" src="${icon}"><div class="name">Authentic</div></div>
  <div class="tag">Labels posts and docs that read as AI&#8209;written, as you scroll.</div>
  <div class="small">The model runs on your device. Nothing leaves your browser.</div>
</div>
<div class="post">
  <div class="head"><div class="av"></div><div><div class="who"></div><div class="sub"></div></div>
    <span class="pill" style="margin-left:14px"><i></i>Reads as AI</span></div>
  ${line(92)}${line(70, true)}<div class="gap"></div>${line(96, true)}${line(88, true)}${line(60, true)}<div class="gap"></div>${line(94)}${line(52)}
  <div class="scale"><i style="flex:18;background:#99e0d6"></i><i style="flex:66;background:#bfd3fb"></i><i style="flex:16;background:#c026d3"></i></div>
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
