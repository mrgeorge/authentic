// The extension's icons (icons/icon-<size>.png), drawn from one SVG: a teal tile with a lowercase "a" whose tail is
// an underline, the mark the badges use for "read more closely". Rerun after changing the SVG.
//
//   node scripts/make-icons.mjs
import { mkdirSync } from "node:fs";
import { chromium } from "playwright";

const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">
  <rect x="4" y="4" width="120" height="120" rx="28" fill="#0d9488"/>
  <circle cx="58" cy="60" r="25" fill="none" stroke="#fff" stroke-width="13"/>
  <path d="M83 33 V85" stroke="#fff" stroke-width="13" stroke-linecap="round"/>
  <path d="M30 104 H98" stroke="#99f6e4" stroke-width="9" stroke-linecap="round"/>
</svg>`;

mkdirSync("icons", { recursive: true });
const browser = await chromium.launch({ args: ["--disable-gpu"] });
const page = await browser.newPage();
for (const size of [16, 32, 48, 128]) {
  await page.setViewportSize({ width: size, height: size });
  await page.setContent(`<style>html,body{margin:0;background:transparent}</style>${svg.replace("<svg ", `<svg width="${size}" height="${size}" `)}`);
  await page.screenshot({ path: `icons/icon-${size}.png`, omitBackground: true });
}
await browser.close();
console.log("icons/icon-{16,32,48,128}.png");
