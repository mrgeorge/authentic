// The in-browser backend end to end in Firefox, as e2e/browser-engine.mjs is in Chromium: dist-firefox/ (build.mjs,
// AUTHENTIC_BROWSER=firefox, with the engine), the fixture pages, badges with the "browser" backend, then the texts
// the pages hold scored once more directly through the engine, written to browser.json for comparison with
// Chromium's or native MLC's scores. Playwright's Firefox can't load add-ons, so this drives an installed Firefox
// over WebDriver BiDi, which can (webExtension.install, Firefox 138+).
//   node e2e/firefox-engine.mjs [out dir] [more texts.json]
//   FIREFOX=<firefox binary> (default: /Applications/Firefox.app), HEADLESS=1 to hide the window
// Needs a GPU, and Firefox with WebGPU (141+ on Windows, 145+ on Apple Silicon Macs).

import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { serveFixtures } from "../scripts/serve-fixtures.mjs";

const ext = fileURLToPath(new URL("../dist-firefox/", import.meta.url));
const out = process.argv[2] ?? fileURLToPath(new URL("./out/firefox-engine/", import.meta.url));
mkdirSync(out, { recursive: true });
assert(existsSync(join(ext, "engine/model.wasm")), "dist-firefox/ has no engine: build with AUTHENTIC_BROWSER=firefox, AUTHENTIC_TVMJS and AUTHENTIC_MLC_WASM");
const firefoxBin = process.env.FIREFOX ?? "/Applications/Firefox.app/Contents/MacOS/firefox";
assert(existsSync(firefoxBin), `no Firefox at ${firefoxBin} (set FIREFOX)`);
const addonId = JSON.parse(readFileSync(join(ext, "manifest.json"), "utf8")).browser_specific_settings.gecko.id;
const FIXTURES = 8793;
const BIDI = 9233;
const UUID = "7a1c3e5f-0b2d-4e6f-8a9b-1c2d3e4f5a6b"; // the add-on's internal UUID, fixed so its pages have a known URL
const extBase = `moz-extension://${UUID}`;
const fixtures = await serveFixtures(FIXTURES);
const base = `http://127.0.0.1:${FIXTURES}`;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// A fresh profile: no first-run pages, and the add-on's UUID fixed.
const profile = mkdtempSync(join(tmpdir(), "authentic-firefox-"));
const prefs = {
  "extensions.webextensions.uuids": JSON.stringify({ [addonId]: UUID }),
  "browser.shell.checkDefaultBrowser": false,
  "browser.startup.homepage_override.mstone": "ignore",
  "browser.aboutwelcome.enabled": false,
  "datareporting.policy.dataSubmissionEnabled": false,
  "toolkit.telemetry.reportingpolicy.firstRun": false,
  "browser.startup.page": 0,
};
writeFileSync(join(profile, "user.js"), Object.entries(prefs).map(([k, v]) => `user_pref(${JSON.stringify(k)}, ${JSON.stringify(v)});\n`).join(""));

const args = ["--remote-debugging-port", String(BIDI), "--profile", profile, "--no-remote", "--new-instance"];
if (process.env.HEADLESS) args.push("--headless");
const firefox = spawn(firefoxBin, args, { stdio: ["ignore", "ignore", "pipe"] });
await new Promise((ok, fail) => {
  const t = setTimeout(() => fail(new Error("Firefox did not start WebDriver BiDi in 60 s")), 60_000);
  firefox.stderr.on("data", (d) => /WebDriver BiDi listening/.test(String(d)) && (clearTimeout(t), ok()));
  firefox.on("exit", (code) => fail(new Error(`Firefox exited (${code})`)));
});

// A minimal WebDriver BiDi client: send a command, wait for its reply.
const ws = new WebSocket(`ws://127.0.0.1:${BIDI}/session`);
await new Promise((ok, fail) => ((ws.onopen = ok), (ws.onerror = () => fail(new Error("no BiDi socket")))));
let nextId = 1;
const waiting = new Map();
ws.onmessage = (m) => {
  const msg = JSON.parse(m.data);
  const w = waiting.get(msg.id);
  if (!w) return;
  waiting.delete(msg.id);
  msg.type === "error" ? w.fail(new Error(`${msg.error}: ${msg.message}`)) : w.ok(msg.result);
};
const cmd = (method, params = {}) =>
  new Promise((ok, fail) => {
    const id = nextId++;
    waiting.set(id, { ok, fail });
    ws.send(JSON.stringify({ id, method, params }));
  });
/** Runs `fn(arg)` in a tab and returns its JSON result (the function and its argument go over as JSON). */
const run = async (context, fn, arg) => {
  const r = await cmd("script.evaluate", {
    expression: `(async () => JSON.stringify(await (${fn})(${JSON.stringify(arg ?? null)})))()`,
    target: { context },
    awaitPromise: true,
  });
  if (r.type === "exception") throw new Error(`in page: ${r.exceptionDetails.text}`);
  return JSON.parse(r.result.value);
};
const open = async (url) => {
  const { context } = await cmd("browsingContext.create", { type: "tab" });
  await cmd("browsingContext.navigate", { context, url, wait: "complete" });
  return context;
};

let failed = 0;
try {
  await cmd("session.new", { capabilities: {} });
  await cmd("webExtension.install", { extensionData: { type: "path", path: ext } });
  // An extension page to talk to the background from (its own page, not the background page itself).
  const ctl = await open(`${extBase}/options.html`);
  const info = await run(ctl, () => ({ ua: navigator.userAgent, gpu: !!navigator.gpu }));
  console.log(`  ${info.ua}; navigator.gpu ${info.gpu ? "present" : "missing"}`);
  await run(ctl, () => browser.storage.local.set({ settings: { port: 8787, backend: "browser", modelUrl: "", sites: { "127.0.0.1": true } } }));

  // Load the model first, reporting progress.
  const tl = Date.now();
  for (let last = "";;) {
    const st = await run(ctl, () => browser.runtime.sendMessage({ target: "offscreen", type: "status", modelUrl: "", load: true }));
    const line = `${st.state} ${st.text}${st.adapter ? ` (${st.adapter})` : ""}`;
    if (line !== last) console.log(`  [${((Date.now() - tl) / 1000).toFixed(1)}s] ${line}`), (last = line);
    if (st.state === "error") throw new Error(st.error);
    if (st.state === "ready") break;
    if (Date.now() - tl > 300_000) throw new Error("model did not load in 5 minutes");
    await sleep(500);
  }

  // Badges on the fixture pages, scored in the browser.
  const badges = () =>
    [...document.querySelectorAll("authentic-overlay, authentic-chip")]
      .flatMap((h) => [...(h.shadowRoot ?? h).querySelectorAll(".badge")])
      .map((b) => [...b.classList].filter((c) => c !== "badge").join("."));
  const final = /(^|\.)(ai|mixed|unsure|human)(\.|$)/;
  const t0 = Date.now();
  const texts = [];
  for (const [name, path, want] of [
    ["feed", "/feed.html", 2],
    ["article", "/article.html", 1],
    ["notion", "/notion.html", 1],
  ]) {
    const tab = await open(base + path);
    const deadline = Date.now() + 120_000;
    let seen = [];
    for (let k = 0; Date.now() < deadline; k++) {
      seen = await run(tab, badges);
      if (seen.filter((c) => final.test(c)).length >= want) break;
      if (k % 20 === 19) console.log(`    waiting: ${seen.join(" | ")}`);
      await sleep(500);
    }
    const verdicts = seen.filter((c) => final.test(c));
    if (verdicts.length < want) {
      failed++;
      console.log(`  FAIL ${name}: ${verdicts.length} of ${want} badges`);
    }
    console.log(`  ${name}: ${verdicts.length} badges [${verdicts.join(", ")}] at ${((Date.now() - t0) / 1000).toFixed(1)}s`);
    const shot = await cmd("browsingContext.captureScreenshot", { context: tab });
    writeFileSync(join(out, `${name}.png`), Buffer.from(shot.data, "base64"));
    // the deepest blocks with enough words, as plain text, without the extension's own elements
    const blocks = await run(tab, () => {
      for (const el of document.querySelectorAll("authentic-chip, authentic-overlay")) el.remove();
      const words = (t) => t.split(/\s+/).filter(Boolean).length;
      const sel = "article, section, div, p, main";
      return [...document.querySelectorAll(sel)]
        .filter((el) => words(el.innerText) >= 75 && ![...el.querySelectorAll(sel)].some((c) => words(c.innerText) >= 75))
        .map((el) => el.innerText);
    });
    texts.push(...blocks.map((text, i) => ({ id: `${name}-${i}`, text })));
    await cmd("browsingContext.close", { context: tab });
  }

  // Plus the long synthetic texts of the parity fixtures, and any local texts given ([{id, text}]).
  const parity = JSON.parse(readFileSync(new URL("../test/fixtures/engine-parity.json", import.meta.url), "utf8"));
  parity.cases.filter((c) => c.n_words >= 75).forEach((c, i) => texts.push({ id: `parity-${i}`, text: c.raw }));
  if (process.argv[3]) texts.push(...JSON.parse(readFileSync(process.argv[3], "utf8")));

  // The same engine, called directly, on every text.
  const ta = Date.now();
  const res = await run(
    ctl,
    async (items) => {
      const status = await browser.runtime.sendMessage({ target: "offscreen", type: "status", modelUrl: "", load: true });
      const t = performance.now();
      const r = await browser.runtime.sendMessage({ target: "offscreen", type: "score", modelUrl: "", items });
      return { status, ms: performance.now() - t, r };
    },
    texts,
  );
  if (res.r.error) throw new Error(res.r.error);
  console.log(`  engine: ${res.status.adapter}; ${texts.length} texts scored in ${(res.ms / 1000).toFixed(1)}s (${((Date.now() - ta) / 1000).toFixed(1)}s with messaging)`);
  writeFileSync(join(out, "texts.json"), JSON.stringify(texts));
  writeFileSync(join(out, "browser.json"), JSON.stringify(res.r.results));
  if (!process.argv[3]) for (const r of res.r.results) console.log(`    ${r.id.padEnd(12)} ${r.verdict.padEnd(18)} p=${r.p_ai} inv=${r.involvement} spans=${r.spans.length} words=${r.n_words}`);
} catch (e) {
  failed++;
  console.log(`  FAIL ${e.stack ?? e}`);
} finally {
  await cmd("session.end").catch(() => {});
  ws.close();
  firefox.kill();
  fixtures.close();
  await sleep(500);
  rmSync(profile, { recursive: true, force: true });
}
console.log(failed ? `${failed} failed` : "ok");
process.exit(failed ? 1 : 0);
