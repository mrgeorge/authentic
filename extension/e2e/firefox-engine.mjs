// The in-browser engine end to end in Firefox, as e2e/browser-engine.mjs is in Chromium: dist-firefox/ (build.mjs,
// AUTHENTIC_BROWSER=firefox, with the engine), the fixture pages, badges from the in-browser engine, then the texts
// the pages hold scored once more directly through the engine, written to browser.json for comparison with
// Chromium's or native MLC's scores.
//   node e2e/firefox-engine.mjs [out dir] [more texts.json]
//   FIREFOX=<firefox binary> (default: /Applications/Firefox.app), HEADLESS=1 to hide the window
//   PROFILE=<dir> keeps the Firefox profile there between runs, and with it the downloaded weights; without it each
//   run starts from a fresh profile and downloads them (1.1 GB) again
// Needs a GPU, and Firefox with WebGPU (141+ on Windows, 145+ on Apple Silicon Macs).
//
// Playwright's Firefox can't load add-ons, and WebDriver (BiDi or Marionette) refuses to open moz-extension: pages.
// So this drives an installed Firefox over Marionette, its own WebDriver protocol, started with
// MOZ_REMOTE_ALLOW_SYSTEM_ACCESS: that lets the script open the extension's options page from the browser's own
// (chrome) context, to talk to the background from. It applies only to this Firefox, on a throwaway profile.

import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import net from "node:net";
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
const MARIONETTE = 2830;
const UUID = "7a1c3e5f-0b2d-4e6f-8a9b-1c2d3e4f5a6b"; // the add-on's internal UUID, fixed so its pages have a known URL
const fixtures = await serveFixtures(FIXTURES);
const base = `http://127.0.0.1:${FIXTURES}`;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// A fresh profile (or PROFILE's): no first-run pages, Marionette on its own port, and the add-on's UUID fixed. A
// temporary add-on is uninstalled when Firefox quits, which would delete its storage; keeping it (and the UUID, its
// origin) lets a kept profile load the weights from the cache on the next run, as an installed add-on does.
const keep = process.env.PROFILE;
if (keep) mkdirSync(keep, { recursive: true });
const profile = keep ?? mkdtempSync(join(tmpdir(), "authentic-firefox-"));
const prefs = {
  "marionette.port": MARIONETTE,
  "extensions.webextensions.uuids": JSON.stringify({ [addonId]: UUID }),
  "extensions.webextensions.keepStorageOnUninstall": true,
  "extensions.webextensions.keepUuidOnUninstall": true,
  "browser.shell.checkDefaultBrowser": false,
  "browser.startup.homepage_override.mstone": "ignore",
  "browser.aboutwelcome.enabled": false,
  "datareporting.policy.dataSubmissionEnabled": false,
  "toolkit.telemetry.reportingpolicy.firstRun": false,
  "browser.startup.page": 0,
};
writeFileSync(join(profile, "user.js"), Object.entries(prefs).map(([k, v]) => `user_pref(${JSON.stringify(k)}, ${JSON.stringify(v)});\n`).join(""));

const args = ["--marionette", "--profile", profile, "--no-remote", "--new-instance"];
if (process.env.HEADLESS) args.push("--headless");
const firefox = spawn(firefoxBin, args, { stdio: "ignore", env: { ...process.env, MOZ_REMOTE_ALLOW_SYSTEM_ACCESS: "1" } });

// A minimal Marionette client: messages are "<byte length>:<json>"; commands [0, id, name, params], replies
// [1, id, error, result]. The server greets first.
let sock;
for (let i = 0; !sock; i++) {
  sock = await new Promise((ok) => {
    const s = net.connect(MARIONETTE, "127.0.0.1", () => ok(s));
    s.on("error", () => ok(null));
  });
  if (!sock && i > 120) throw new Error("Firefox did not start Marionette in 60 s");
  if (!sock) await sleep(500);
}
let buf = Buffer.alloc(0);
const waiting = new Map();
sock.on("data", (d) => {
  buf = Buffer.concat([buf, d]);
  for (;;) {
    const colon = buf.indexOf(58);
    if (colon < 0) return;
    const n = Number(buf.subarray(0, colon).toString());
    if (buf.length < colon + 1 + n) return;
    const msg = JSON.parse(buf.subarray(colon + 1, colon + 1 + n).toString());
    buf = buf.subarray(colon + 1 + n);
    const w = Array.isArray(msg) && waiting.get(msg[1]);
    if (!w) continue;
    waiting.delete(msg[1]);
    msg[2] ? w.fail(new Error(`${msg[2].error}: ${msg[2].message}`)) : w.ok(msg[3]);
  }
});
let nextId = 0;
const cmd = (name, params = {}) =>
  new Promise((ok, fail) => {
    const id = ++nextId;
    waiting.set(id, { ok, fail });
    const s = JSON.stringify([0, id, name, params]);
    sock.write(`${Buffer.byteLength(s)}:${s}`);
  });
/** Runs `fn(arg)` in the tab `handle` and returns its JSON result (the function goes over as source). */
const run = async (handle, fn, arg) => {
  await cmd("WebDriver:SwitchToWindow", { handle });
  const r = await cmd("WebDriver:ExecuteScript", {
    script: `return (async () => JSON.stringify(await (${fn})(arguments[0])))()`,
    args: [arg ?? null],
  });
  return JSON.parse(r.value);
};
/** A new tab at `url`; extension pages are opened from the browser's own context, which WebDriver allows. */
const open = async (url) => {
  const before = new Set(await cmd("WebDriver:GetWindowHandles"));
  // from a tab that is still open (the last one may just have been closed)
  await cmd("WebDriver:SwitchToWindow", { handle: [...before][0] });
  if (url.startsWith("moz-extension:")) {
    await cmd("Marionette:SetContext", { value: "chrome" });
    await cmd("WebDriver:ExecuteScript", {
      script: `const w = Services.wm.getMostRecentWindow("navigator:browser");
        w.gBrowser.selectedTab = w.gBrowser.addTab(arguments[0], { triggeringPrincipal: Services.scriptSecurityManager.getSystemPrincipal() });`,
      args: [url],
    });
    await cmd("Marionette:SetContext", { value: "content" });
  } else {
    await cmd("WebDriver:NewWindow", { type: "tab" });
  }
  const handle = (await cmd("WebDriver:GetWindowHandles")).find((h) => !before.has(h));
  await cmd("WebDriver:SwitchToWindow", { handle });
  if (!url.startsWith("moz-extension:")) await cmd("WebDriver:Navigate", { url });
  else for (let k = 0; k < 40 && (await run(handle, () => document.readyState)) !== "complete"; k++) await sleep(250);
  return handle;
};

let failed = 0;
try {
  await cmd("WebDriver:NewSession", { capabilities: {} });
  await cmd("WebDriver:SetTimeouts", { script: 600_000, pageLoad: 60_000 });
  await cmd("Addon:Install", { path: ext, temporary: true });
  // The build runs on the adapted sites only, others when allowed from the popup; allow the fixtures' 127.0.0.1 the
  // same way, from the browser's side (no prompt), which registers the content script there (src/background/sites.ts)
  await cmd("Marionette:SetContext", { value: "chrome" });
  const granted = await cmd("WebDriver:ExecuteAsyncScript", {
    script: `const [id, origins, done] = arguments;
      const { ExtensionPermissions } = ChromeUtils.importESModule("resource://gre/modules/ExtensionPermissions.sys.mjs");
      ExtensionPermissions.add(id, { permissions: [], origins }, WebExtensionPolicy.getByID(id).extension).then(() => done("ok"), (e) => done(String(e)));`,
    args: [addonId, ["http://127.0.0.1/*", "https://127.0.0.1/*"]],
  });
  await cmd("Marionette:SetContext", { value: "content" });
  assert.equal(granted.value, "ok", `allowing 127.0.0.1: ${granted.value}`);
  // An extension page to talk to the background from (its own page, not the background page itself).
  const ctl = await open(`moz-extension://${UUID}/options.html`);
  const info = await run(ctl, () => ({ ua: navigator.userAgent, gpu: !!navigator.gpu }));
  console.log(`  ${info.ua}; navigator.gpu ${info.gpu ? "present" : "missing"}`);
  await run(ctl, () => browser.storage.local.set({ settings: { sites: { "127.0.0.1": true } } }));

  // Load the model first, reporting progress: the first run on a profile downloads the weights, later ones don't.
  const tl = Date.now();
  let downloaded = false;
  for (let last = "", shown = 0; ; ) {
    const st = await run(ctl, () => browser.runtime.sendMessage({ target: "offscreen", type: "status", modelUrl: "", load: true }));
    downloaded ||= !!st.download;
    const line = `${st.state} ${st.text}${st.adapter ? ` (${st.adapter})` : ""}`;
    // while downloading, a line every 10 s rather than every change
    if (line !== last && (!st.download || Date.now() - shown > 10_000)) {
      console.log(`  [${((Date.now() - tl) / 1000).toFixed(1)}s] ${line}`), (last = line), (shown = Date.now());
    }
    if (st.state === "error") throw new Error(st.error);
    if (st.state === "ready") break;
    if (Date.now() - tl > 1_800_000) throw new Error("model did not load in 30 minutes");
    await sleep(500);
  }
  console.log(`  model ready in ${((Date.now() - tl) / 1000).toFixed(1)}s, ${downloaded ? "downloaded first" : "from the cache"}`);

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
    const shot = await cmd("WebDriver:TakeScreenshot", { full: false, hash: false });
    writeFileSync(join(out, `${name}.png`), Buffer.from(shot.value, "base64"));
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
    await cmd("WebDriver:SwitchToWindow", { handle: tab });
    await cmd("WebDriver:CloseWindow");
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
  await cmd("Marionette:Quit", { flags: ["eForceQuit"] }).catch(() => {});
  sock.destroy();
  firefox.kill();
  fixtures.close();
  await sleep(500);
  if (!keep) rmSync(profile, { recursive: true, force: true });
}
console.log(failed ? `${failed} failed` : "ok");
process.exit(failed ? 1 : 0);
