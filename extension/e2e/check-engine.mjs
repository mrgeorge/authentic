// A build of the in-browser engine against its reference, through the offscreen document as the extension calls it
// (tools/mlc/check_v1j.sh runs this; tools/mlc/check_engine.py compares the outputs with MLX).
//
//   node e2e/check-engine.mjs <built extension dir> raw <texts.json> <out.jsonl> [--words N] [--tokens]
//     every text through the "raw" message: window scores, and with --tokens the token head's probabilities.
//     Appends one line per text and skips ids already in out.jsonl, so an interrupted run resumes.
//   node e2e/check-engine.mjs <built extension dir> bench <bench.json> <out.json>
//     speed: model load, single posts one at a time, and a feed's posts in one batch ("score", as the feed path calls it)
//
// texts.json is [{id, text}]; bench.json is {feed: [text], single: [text]}. These are local validation texts: they
// stay on this machine, in the check's folder. Needs a GPU.

import { appendFileSync, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { chromium } from "playwright";

const [extArg, mode, input, output, ...rest] = process.argv.slice(2);
if (!extArg || !["raw", "bench"].includes(mode) || !input || !output) {
  console.error("usage: check-engine.mjs <extension dir> raw <texts.json> <out.jsonl> [--words N] [--tokens] | bench <bench.json> <out.json>");
  process.exit(2);
}
const ext = resolve(extArg);
if (!existsSync(join(ext, "engine/model.wasm"))) throw new Error(`${ext} has no engine: build with AUTHENTIC_TVMJS and AUTHENTIC_MLC_WASM`);
const words = rest.includes("--words") ? Number(rest[rest.indexOf("--words") + 1]) : undefined;
const tokens = rest.includes("--tokens");
const BATCH = 16;

const profile = mkdtempSync(join(tmpdir(), "authentic-check-"));
const context = await chromium.launchPersistentContext(profile, {
  channel: "chromium",
  headless: !process.env.HEADED,
  args: [`--disable-extensions-except=${ext}`, `--load-extension=${ext}`, "--enable-unsafe-webgpu"],
});
const sw = context.serviceWorkers()[0] ?? (await context.waitForEvent("serviceworker"));
/** One message to the offscreen document (created if needed); its reply and the time it took. */
const call = (msg) =>
  sw.evaluate(async (m) => {
    if (!(await chrome.runtime.getContexts({ contextTypes: ["OFFSCREEN_DOCUMENT"] })).length) {
      await chrome.offscreen.createDocument({ url: "offscreen.html", reasons: ["WORKERS"], justification: "engine check" });
    }
    const t = performance.now();
    const r = await chrome.runtime.sendMessage(m);
    return { ms: performance.now() - t, r };
  }, msg);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

let code = 0;
try {
  const t0 = Date.now();
  let st;
  for (let last = ""; ; await sleep(200)) {
    st = (await call({ target: "offscreen", type: "status", modelUrl: "", load: true })).r;
    const line = `${st.state} ${st.text}`;
    if (line !== last) console.log(`  [${((Date.now() - t0) / 1000).toFixed(1)}s] ${line}`), (last = line);
    if (st.state === "error") throw new Error(st.error);
    if (st.state === "ready") break;
    if (Date.now() - t0 > 600_000) throw new Error("model did not load in 10 minutes");
  }
  const load = (Date.now() - t0) / 1000;
  console.log(`  loaded in ${load.toFixed(1)}s on ${st.adapter}`);
  const raw = async (items, opts = {}) => {
    const { ms, r } = await call({ target: "offscreen", type: "raw", modelUrl: "", items, ...opts });
    if (r?.error) throw new Error(r.error);
    return { ms, r };
  };

  if (mode === "raw") {
    const texts = JSON.parse(readFileSync(input, "utf8"));
    const done = new Set(existsSync(output) ? readFileSync(output, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l).id) : []);
    const todo = texts.filter((t) => !done.has(t.id));
    console.log(`  ${texts.length} texts, ${done.size} already scored${words ? `, first ${words} words` : ""}${tokens ? ", with token probabilities" : ""}`);
    const ta = Date.now();
    for (let i = 0; i < todo.length; i += BATCH) {
      const { r } = await raw(todo.slice(i, i + BATCH), { words, tokens });
      appendFileSync(output, r.results.map((x) => JSON.stringify({ ...x, model: r.model, version: r.version })).join("\n") + "\n");
      const k = Math.min(i + BATCH, todo.length);
      if (k % (BATCH * 10) === 0 || k === todo.length) {
        const s = (Date.now() - ta) / 1000;
        console.log(`  ${k}/${todo.length} in ${s.toFixed(0)}s (${(k / s).toFixed(1)} texts/s)`);
      }
    }
  } else {
    const groups = JSON.parse(readFileSync(input, "utf8"));
    const items = (g) => groups[g].map((text, i) => ({ id: `${g}-${i}`, text }));
    // token and window counts, from the engine itself
    const size = {};
    for (const g of ["feed", "single"]) {
      const { r } = await raw(items(g));
      size[g] = { texts: r.results.length, tokens: r.results.reduce((a, x) => a + x.n_tok, 0), windows: r.results.reduce((a, x) => a + x.windows.length, 0) };
    }
    const score = async (its) => {
      const { ms, r } = await call({ target: "offscreen", type: "score", modelUrl: "", items: its });
      if (r?.error) throw new Error(r.error);
      return { ms, r };
    };
    await score(items("single").slice(0, 2)); // warm
    const feed = [];
    for (let k = 0; k < 3; k++) feed.push((await score(items("feed"))).ms);
    const singles = [];
    for (const it of items("single")) singles.push((await score([it])).ms);
    singles.sort((a, b) => a - b);
    const best = Math.min(...feed) / 1000;
    const r0 = (await score(items("single").slice(0, 1))).r;
    const out = {
      model: r0.model,
      version: r0.version,
      adapter: st.adapter,
      load_s: load,
      feed_runs_s: feed.map((x) => x / 1000),
      feed_posts_per_s: size.feed.texts / best,
      feed_tokens_per_s: size.feed.tokens / best,
      single_median_ms: singles[Math.floor(singles.length / 2)],
      single_ms: singles,
      size,
    };
    writeFileSync(output, JSON.stringify(out, null, 1) + "\n");
    console.log(
      `  ${out.model}: feed of ${size.feed.texts} posts (${size.feed.tokens} tokens) in ${best.toFixed(2)}s = ` +
        `${out.feed_posts_per_s.toFixed(2)} posts/s, ${out.feed_tokens_per_s.toFixed(0)} tok/s; one post median ${out.single_median_ms.toFixed(0)} ms`,
    );
  }
} catch (e) {
  code = 1;
  console.log(`  FAIL ${e.stack ?? e}`);
} finally {
  await context.close();
  rmSync(profile, { recursive: true, force: true });
}
process.exit(code);
