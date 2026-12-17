// Captures of the options page's activity view: store/captures/activity.png for the store screenshots, and
// activity-page.png (the page in the video's 700x760 window, at 2x) for the video.
//   node e2e/store-activity.mjs    (any build in dist/: npm run build; no GPU)
// With --mac, only the view, at 2.25x, into store/captures/mac/activity.png for the Mac App Store slides (store-slides.mjs).
// The counts are EXAMPLE DATA: a made-up week of reading across six sites, put in the extension's activity log so the
// real view draws it. The slide built from it (e2e/store-slides.mjs) says so. Nothing here was scored by the model.

import { existsSync, mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const ext = fileURLToPath(new URL("../dist/", import.meta.url));
const mac = process.argv.includes("--mac");
const out = fileURLToPath(new URL(mac ? "../store/captures/mac/activity.png" : "../store/captures/activity.png", import.meta.url));
if (mac) mkdirSync(fileURLToPath(new URL("../store/captures/mac/", import.meta.url)), { recursive: true });
const outPage = fileURLToPath(new URL("../store/captures/activity-page.png", import.meta.url));
if (!existsSync(join(ext, "manifest.json"))) throw new Error("no dist/: run npm run build first");

// Per site: texts read in the week, the share too short to score, and how the rest split (ai, mixed, unsure, human).
const WEEK = [
  ["linkedin.com", 640, 0.3, [0.34, 0.09, 0.12, 0.45]],
  ["x.com", 820, 0.7, [0.14, 0.04, 0.14, 0.68]],
  ["reddit.com", 410, 0.45, [0.1, 0.04, 0.12, 0.74]],
  ["github.com", 150, 0.5, [0.08, 0.03, 0.09, 0.8]],
  ["medium.com", 96, 0.05, [0.27, 0.1, 0.13, 0.5]],
  ["substack.com", 58, 0.05, [0.12, 0.06, 0.12, 0.7]],
];
let seed = 7;
const rand = () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646;
const now = Date.now();
const events = [];
for (const [site, n, short, split] of WEEK) {
  const scored = Math.round(n * (1 - short));
  const counts = split.map((p) => Math.round(scored * p));
  const verdicts = [...Array(n - scored).fill("short"), ...["ai", "mixed", "unsure", "human"].flatMap((v, i) => Array(counts[i]).fill(v))];
  for (const v of verdicts) {
    events.push({
      t: now - Math.floor(rand() * 6.9 * 24 * 3600_000),
      site,
      h: Math.floor(rand() * 2 ** 52).toString(16).padStart(16, "0"),
      words: v === "short" ? 8 + Math.floor(rand() * 60) : 80 + Math.floor(rand() * 420),
      v,
    });
  }
}
events.sort((a, b) => a.t - b.t);

const profile = mkdtempSync(join(tmpdir(), "authentic-activity-"));
const context = await chromium.launchPersistentContext(profile, {
  channel: "chromium",
  headless: true,
  viewport: { width: 900, height: 900 },
  deviceScaleFactor: mac ? 2.25 : 2,
  colorScheme: "light",
  args: [`--disable-extensions-except=${ext}`, `--load-extension=${ext}`],
});
try {
  const sw = context.serviceWorkers()[0] ?? (await context.waitForEvent("serviceworker"));
  // "Always show highlights" on, as in the video's recording.
  await sw.evaluate((events) => chrome.storage.local.set({ activity: events, settings: { alwaysSpans: true } }), events);
  const page = await context.newPage();
  await page.goto(`chrome-extension://${new URL(sw.url()).host}/options.html`);
  await page.locator("#span button", { hasText: "Last 7 days" }).click();
  await page.locator("#by-site").check();
  await page.locator("#sites-table table").waitFor();
  await page.waitForTimeout(300);
  await page.locator("#activity-section").screenshot({ path: out, scale: mac ? "device" : "css" });
  if (!mac) {
    const big = await context.newPage();
    await big.setViewportSize({ width: 700, height: 760 });
    await big.goto(page.url());
    await big.locator("#span button", { hasText: "Last 7 days" }).click();
    await big.locator("#by-site").check();
    await big.locator("#sites-table table").waitFor();
    await big.waitForTimeout(300);
    await big.screenshot({ path: outPage, scale: "device" });
  }
  console.log(`  ${events.length} example events; written ${out}`);
} finally {
  await context.close();
  rmSync(profile, { recursive: true, force: true });
}
