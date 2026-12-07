// The in-browser backend end to end: the extension built with the engine (see build.mjs), Chromium with WebGPU,
// the fixture pages. Badges must appear with the "browser" backend, and the texts the pages hold are scored once
// more directly through the offscreen engine, for comparison with the native MLC build
// (tools/mlc/score_texts.py).
//   node e2e/browser-engine.mjs [out dir] [more texts.json]   (writes texts.json, browser.json, screenshots there)
// Needs a GPU: run it on a machine with one, not in CI.

import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";
import { serveFixtures } from "../scripts/serve-fixtures.mjs";

const ext = fileURLToPath(new URL("../dist/", import.meta.url));
const out = process.argv[2] ?? fileURLToPath(new URL("./out/browser-engine/", import.meta.url));
mkdirSync(out, { recursive: true });
assert(existsSync(join(ext, "engine/model.wasm")), "dist/ has no engine: build with AUTHENTIC_TVMJS and AUTHENTIC_MLC_WASM");
const FIXTURES = 8792;
const fixtures = await serveFixtures(FIXTURES);
const base = `http://127.0.0.1:${FIXTURES}`;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const profile = mkdtempSync(join(tmpdir(), "authentic-webgpu-"));
const context = await chromium.launchPersistentContext(profile, {
  channel: "chromium",
  headless: !process.env.HEADED,
  viewport: { width: 1280, height: 900 },
  args: [`--disable-extensions-except=${ext}`, `--load-extension=${ext}`, "--enable-unsafe-webgpu"],
});
let failed = 0;
try {
  const sw = context.serviceWorkers()[0] ?? (await context.waitForEvent("serviceworker"));
  await sw.evaluate(() => chrome.storage.local.set({ settings: { port: 8787, backend: "browser", modelUrl: "", sites: { "127.0.0.1": true } } }));

  // Load the model first, reporting progress.
  const tl = Date.now();
  for (let last = "";;) {
    const st = await sw.evaluate(async () => {
      if (!(await chrome.runtime.getContexts({ contextTypes: ["OFFSCREEN_DOCUMENT"] })).length) {
        await chrome.offscreen.createDocument({ url: "offscreen.html", reasons: ["WORKERS"], justification: "test" });
      }
      return chrome.runtime.sendMessage({ target: "offscreen", type: "status", modelUrl: "", load: true });
    });
    const line = `${st.state} ${st.text}${st.adapter ? ` (${st.adapter})` : ""}`;
    if (line !== last) console.log(`  [${((Date.now() - tl) / 1000).toFixed(1)}s] ${line}`), (last = line);
    if (st.state === "error") throw new Error(st.error);
    if (st.state === "ready") break;
    if (Date.now() - tl > 300_000) throw new Error("model did not load in 5 minutes");
    await sleep(500);
  }

  // Badges on the fixture pages, scored in the browser.
  const t0 = Date.now();
  const texts = [];
  for (const [name, path, want] of [
    ["feed", "/feed.html", 2],
    ["article", "/article.html", 1],
    ["notion", "/notion.html", 1],
  ]) {
    const page = await context.newPage();
    page.on("pageerror", (e) => console.log(`  PAGEERROR ${name}: ${e}`));
    page.on("console", (m) => m.type() !== "debug" && console.log(`  console ${name}: ${m.text()}`));
    await page.goto(base + path);
    const done = page.locator(["authentic-overlay", "authentic-chip"].map((h) => `${h} .badge:is(.ai, .mixed, .unsure, .human)`).join(", "));
    const deadline = Date.now() + 120_000;
    const all = page.locator("authentic-overlay .badge, authentic-chip .badge");
    for (let k = 0; (await done.count()) < want && Date.now() < deadline; k++) {
      if (k % 20 === 19) console.log(`    waiting: ${(await all.evaluateAll((els) => els.map((e) => e.className))).join(" | ")}`);
      await sleep(500);
    }
    const verdicts = await done.evaluateAll((els) => els.map((e) => [...e.classList].filter((c) => c !== "badge").join(".")));
    if (verdicts.length < want) {
      failed++;
      console.log(`  FAIL ${name}: ${verdicts.length} of ${want} badges`);
    }
    console.log(`  ${name}: ${verdicts.length} badges [${verdicts.join(", ")}] at ${((Date.now() - t0) / 1000).toFixed(1)}s`);
    await page.screenshot({ path: join(out, `${name}.png`) });
    // the deepest blocks with enough words, as plain text, without the extension's own elements
    const blocks = await page.evaluate(() => {
      for (const el of document.querySelectorAll("authentic-chip, authentic-overlay")) el.remove();
      const words = (t) => t.split(/\s+/).filter(Boolean).length;
      const sel = "article, section, div, p, main";
      return [...document.querySelectorAll(sel)]
        .filter((el) => words(el.innerText) >= 75 && ![...el.querySelectorAll(sel)].some((c) => words(c.innerText) >= 75))
        .map((el) => el.innerText);
    });
    texts.push(...blocks.map((text, i) => ({ id: `${name}-${i}`, text })));
    await page.close();
  }

  // Plus the long synthetic texts of the parity fixtures (several windows, scores away from 0 and 1).
  const parity = JSON.parse(readFileSync(new URL("../test/fixtures/engine-parity.json", import.meta.url), "utf8"));
  parity.cases.filter((c) => c.n_words >= 75).forEach((c, i) => texts.push({ id: `parity-${i}`, text: c.raw }));
  // and any local texts given ([{id, text}]; e.g. a validation sample, which stays on this machine)
  if (process.argv[3]) texts.push(...JSON.parse(readFileSync(process.argv[3], "utf8")));

  // The same engine, called directly, on every text: for the comparison with native MLC.
  const ta = Date.now();
  const res = await sw.evaluate(async (items) => {
    const docs = await chrome.runtime.getContexts({ contextTypes: ["OFFSCREEN_DOCUMENT"] });
    if (!docs.length) throw new Error("no offscreen document");
    const status = await chrome.runtime.sendMessage({ target: "offscreen", type: "status", modelUrl: "", load: true });
    const t = performance.now();
    const r = await chrome.runtime.sendMessage({ target: "offscreen", type: "score", modelUrl: "", items });
    return { status, ms: performance.now() - t, r };
  }, texts);
  if (res.r.error) throw new Error(res.r.error);
  console.log(`  engine: ${res.status.adapter}; ${texts.length} texts scored in ${(res.ms / 1000).toFixed(1)}s (${((Date.now() - ta) / 1000).toFixed(1)}s with messaging)`);
  writeFileSync(join(out, "texts.json"), JSON.stringify(texts));
  writeFileSync(join(out, "browser.json"), JSON.stringify(res.r.results));
  if (!process.argv[3]) for (const r of res.r.results) console.log(`    ${r.id.padEnd(12)} ${r.verdict.padEnd(18)} p=${r.p_ai} inv=${r.involvement} spans=${r.spans.length} words=${r.n_words}`);
} catch (e) {
  failed++;
  console.log(`  FAIL ${e.stack ?? e}`);
} finally {
  await context.close();
  fixtures.close();
  rmSync(profile, { recursive: true, force: true });
}
console.log(failed ? `${failed} failed` : "ok");
process.exit(failed ? 1 : 0);
