// Captures for the Chrome Web Store screenshots (1280x800): the built extension (dist/, with the in-browser engine) labeling the
// synthetic pages fixtures/store-feed.html and fixtures/store-doc.html with the real model, on this machine's GPU.
// Every label in the pictures is the model's own verdict; nothing is staged.
//
//   node e2e/store-screenshots.mjs        (build first with AUTHENTIC_TVMJS, AUTHENTIC_MLC_WASM, AUTHENTIC_MLC_WEIGHTS)
//
// Writes store/captures/feed.png, details.png, doc.png, and popup.png: the shareable build's popup
// (dist-share/, `npm run package` first) once its model is loaded, over the feed shot, as it shows on LinkedIn.
// e2e/store-slides.mjs then frames crops of these into the store's screenshots: check its crop boxes after a re-run.
// With --mac, the same captures at 2.25x (the same 1280x800 layout, so the same crop boxes) into store/captures/mac/,
// for the Mac App Store's 2880x1800 slides (`node e2e/store-slides.mjs --mac`, store/safari/listing.md).

import { existsSync, mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";
import { serveFixtures } from "../scripts/serve-fixtures.mjs";

const ext = fileURLToPath(new URL("../dist/", import.meta.url));
const shareExt = fileURLToPath(new URL("../dist-share/", import.meta.url));
const mac = process.argv.includes("--mac");
const SCALE = mac ? 2.25 : 1;
const out = fileURLToPath(new URL(mac ? "../store/captures/mac/" : "../store/captures/", import.meta.url));
if (!existsSync(join(ext, "engine/model.wasm"))) throw new Error("dist/ has no in-browser engine: build with the AUTHENTIC_* variables");
if (!existsSync(join(shareExt, "engine/model.wasm"))) throw new Error("no dist-share/: run npm run package first");
mkdirSync(out, { recursive: true });

const PORT = 8792;
const server = await serveFixtures(PORT);
const profile = mkdtempSync(join(tmpdir(), "authentic-shots-"));
const context = await chromium.launchPersistentContext(profile, {
  channel: "chromium",
  headless: true,
  viewport: { width: 1280, height: 800 },
  deviceScaleFactor: SCALE,
  args: [`--disable-extensions-except=${ext}`, `--load-extension=${ext}`, "--enable-unsafe-webgpu"],
});
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const badges = (page, sel = "") => page.locator(`authentic-overlay .badge${sel}, authentic-chip .badge${sel}`);

/** Open a page and wait until every badge near the viewport has a verdict (the first page also loads the model). */
async function open(path, want) {
  const page = await context.newPage();
  await page.goto(`http://127.0.0.1:${PORT}/${path}`);
  const t0 = Date.now();
  for (;;) {
    const n = await badges(page, ":is(.ai, .mixed, .unsure, .human, .short)").count();
    const pending = await badges(page, ":not(:is(.ai, .mixed, .unsure, .human, .short))").count();
    if (n >= want && pending === 0) break;
    if (Date.now() - t0 > 180_000) throw new Error(`${path}: ${n} labeled, ${pending} pending after 3 minutes`);
    await sleep(500);
  }
  await sleep(500);
  const labels = await badges(page).evaluateAll((bs) => bs.map((b) => `${b.className}: ${b.textContent}`));
  console.log(`  ${path}: ${labels.join(" | ")}`);
  return page;
}

let code = 0;
try {
  const sw = context.serviceWorkers()[0] ?? (await context.waitForEvent("serviceworker"));
  await sw.evaluate(() => chrome.storage.local.set({ settings: { backend: "browser", modelUrl: "", sites: { "127.0.0.1": true } } }));

  const feed = await open("store-feed.html", 2);
  const feed0 = await feed.screenshot({ path: join(out, "feed.png") });

  // the first post that reads as AI, with its details open and its passages highlighted
  const ai = badges(feed, ".ai").first();
  await ai.evaluate((b) => b.scrollIntoView({ block: "start" }));
  await feed.evaluate(() => scrollBy(0, -70));
  await sleep(300);
  await ai.click();
  await feed.locator("authentic-overlay .card:visible").waitFor();
  await sleep(300);
  await feed.screenshot({ path: join(out, "details.png") });

  const doc = await open("store-doc.html", 2);
  const flagged = badges(doc, ":is(.ai, .mixed)").first();
  if (await flagged.count()) {
    await flagged.evaluate((b) => b.scrollIntoView({ block: "center" }));
    await sleep(300);
    await flagged.click();
    await doc.locator("authentic-overlay .card:visible").waitFor();
    await sleep(300);
  }
  await doc.screenshot({ path: join(out, "doc.png") });
  await context.close();
  await popupShot(feed0);
  console.log(`  written to ${out}`);
} catch (e) {
  code = 1;
  console.log(`  FAIL ${e.stack ?? e}`);
} finally {
  await context.close().catch(() => {});
  server.close();
  rmSync(profile, { recursive: true, force: true });
}
process.exit(code);

/** The shareable build's popup, with the model loaded, laid over the feed shot where the toolbar popup opens. */
async function popupShot(background) {
  const dir = mkdtempSync(join(tmpdir(), "authentic-shots-share-"));
  const share = await chromium.launchPersistentContext(dir, {
    channel: "chromium",
    headless: true,
    viewport: { width: 1280, height: 800 },
    deviceScaleFactor: SCALE,
    args: [`--disable-extensions-except=${shareExt}`, `--load-extension=${shareExt}`, "--enable-unsafe-webgpu"],
  });
  try {
    const sw = share.serviceWorkers()[0] ?? (await share.waitForEvent("serviceworker"));
    const id = new URL(sw.url()).host;
    const call = (m) => sw.evaluate((m) => chrome.runtime.sendMessage(m), m);
    await sw.evaluate(() => chrome.offscreen.createDocument({ url: "offscreen.html", reasons: ["WORKERS"], justification: "screenshots" }));
    for (const t0 = Date.now(); ; await sleep(500)) {
      const st = await call({ target: "offscreen", type: "status", modelUrl: "", load: true });
      if (st.state === "error") throw new Error(st.error);
      if (st.state === "ready") break;
      if (Date.now() - t0 > 180_000) throw new Error("share build: model not loaded after 3 minutes");
    }
    // The popup reads the active tab's address, which Chrome gives it after a click on the toolbar button (activeTab).
    // A script can't click that button, so the popup is told the tab is a LinkedIn page, as after that click.
    const popup = await share.newPage();
    await popup.addInitScript(() => {
      const query = chrome.tabs.query.bind(chrome.tabs);
      chrome.tabs.query = async (q) => (q.active ? [{ id: 1, url: "https://www.linkedin.com/feed/" }] : query(q));
    });
    await popup.goto(`chrome-extension://${id}/popup.html`);
    await popup.setViewportSize({ width: 320, height: 100 }); // fullPage then crops to the popup's own height
    await popup.locator("#status", { hasText: "ready" }).waitFor({ timeout: 60_000 });
    await popup.locator("#host", { hasText: "LinkedIn" }).waitFor({ timeout: 5000 });
    await sleep(300);
    const shot = await popup.screenshot({ fullPage: true });
    const page = await share.newPage();
    await page.setContent(
      `<body style="margin:0;overflow:hidden">` +
        `<img src="data:image/png;base64,${background.toString("base64")}" style="position:absolute;inset:0;width:1280px;filter:brightness(.92)">` +
        `<img src="data:image/png;base64,${shot.toString("base64")}" style="position:absolute;top:10px;right:18px;width:320px;` +
        `border-radius:10px;box-shadow:0 14px 44px rgba(0,0,0,.28),0 0 0 1px rgba(0,0,0,.08)"></body>`,
    );
    await page.screenshot({ path: join(out, "popup.png") });
  } finally {
    await share.close();
    rmSync(dir, { recursive: true, force: true });
  }
}
