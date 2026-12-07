// The shareable build (AUTHENTIC_FLAVOR=share), loaded in Chromium as a tester would load it.
//
//   node e2e/share-smoke.mjs [dist-share]          no GPU: checks the manifest's permissions, and that the popup has
//                                                  only the in-browser engine and explains a missing WebGPU. Refuses
//                                                  to run if WebGPU is available, so it never loads the model.
//   node e2e/share-smoke.mjs [dist-share] --gpu    with the GPU: loads the built-in model and scores two synthetic
//                                                  posts, then checks the popup reports it ready.
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { chromium } from "playwright";

const args = process.argv.slice(2);
const gpu = args.includes("--gpu");
const ext = resolve(args.find((a) => !a.startsWith("--")) ?? "dist-share");
const ok = (cond, what) => {
  if (!cond) throw new Error(`FAIL ${what}`);
  console.log(`  ok  ${what}`);
};

const POSTS = [
  "We moved our weekly planning meeting to Thursday mornings this quarter, and the change has been bigger than " +
    "expected. People arrive with the week's surprises already known, so we spend less time guessing and more " +
    "time deciding. The first two sessions ran long because nobody had trimmed the backlog, but by the third we had " +
    "a rhythm: ten minutes on blockers, twenty on priorities, and whatever is left on the one hard question of the " +
    "week. If your team plans on Mondays, try a later day for a month and see what changes.",
  "In today's fast-paced landscape, effective collaboration is more important than ever. By leveraging cross-functional " +
    "synergies and fostering a culture of transparency, organizations can unlock unprecedented levels of innovation. " +
    "It is essential to recognize that every team member brings unique strengths to the table. Ultimately, success " +
    "hinges on our collective ability to adapt, communicate, and align around shared goals. Let's continue to " +
    "empower one another and drive meaningful impact together. What strategies have you found most effective?",
];

const profile = mkdtempSync(join(tmpdir(), "authentic-share-"));
const context = await chromium.launchPersistentContext(profile, {
  channel: "chromium",
  headless: !process.env.HEADED,
  args: [`--disable-extensions-except=${ext}`, `--load-extension=${ext}`, ...(gpu ? ["--enable-unsafe-webgpu"] : ["--disable-gpu"])],
});
let code = 0;
try {
  const sw = context.serviceWorkers()[0] ?? (await context.waitForEvent("serviceworker"));
  if (!gpu) {
    // asked in the service worker, a secure context like the engine's (an about:blank page has no navigator.gpu)
    const adapter = await sw.evaluate(async () => !!(navigator.gpu && (await navigator.gpu.requestAdapter())));
    if (adapter) throw new Error("WebGPU is available in this browser: rerun with --gpu once the GPU is free");
  }
  const id = new URL(sw.url()).host;
  const { manifest, origins } = await sw.evaluate(async () => ({
    manifest: chrome.runtime.getManifest(),
    origins: (await chrome.permissions.getAll()).origins,
  }));
  ok(!manifest.host_permissions, "no host_permissions (no 127.0.0.1)");
  const sites = JSON.parse(readFileSync(new URL("../src/shared/sites.json", import.meta.url), "utf8")).sites.flatMap((x) => [x.site, ...(x.also ?? [])]);
  ok(origins.every((o) => sites.some((x) => o === `https://*.${x}/*`)), `granted at install: ${origins.join(", ")}`);
  ok(manifest.optional_host_permissions?.length === 2, "other sites are optional, asked for one at a time");

  if (gpu) {
    const call = (m) => sw.evaluate((m) => chrome.runtime.sendMessage(m), m);
    await sw.evaluate(() => chrome.offscreen.createDocument({ url: "offscreen.html", reasons: ["WORKERS"], justification: "smoke test" }));
    const t0 = Date.now();
    for (let st; ; await new Promise((r) => setTimeout(r, 500))) {
      st = await call({ target: "offscreen", type: "status", modelUrl: "", load: true });
      if (st.state === "error") throw new Error(st.error);
      if (st.state === "ready") {
        console.log(`  model ${st.model} loaded in ${((Date.now() - t0) / 1000).toFixed(1)}s on ${st.adapter}`);
        break;
      }
    }
    const res = await call({ target: "offscreen", type: "score", modelUrl: "", items: POSTS.map((text, i) => ({ id: `p${i}`, text })) });
    if (res?.error) throw new Error(res.error);
    for (const r of res.results) console.log(`  ${r.id}: ${r.verdict} (p_ai ${r.p_ai?.toFixed(3)})`);
    ok(res.results.length === 2 && res.results.every((r) => r.verdict), "both posts scored");
  }

  const popup = await context.newPage();
  await popup.goto(`chrome-extension://${id}/popup.html`);
  ok((await popup.locator("#port, input[name=backend], #model-url").count()) === 0, "popup has no server or weights options");
  ok(await popup.locator("#browser-opts").isVisible(), "popup says the model runs in the browser");
  const want = gpu ? "ready" : "engine failed";
  await popup.locator("#status", { hasText: want }).waitFor({ timeout: gpu ? 60_000 : 30_000 });
  // when ready, the model's name and version are only in the status's hover text
  const detail = (await popup.locator("#server").textContent()) || ((await popup.locator("#status").getAttribute("title")) ?? "");
  ok(true, `popup status "${want}": ${detail}`);
  if (!gpu) ok(/16-bit floats/.test(detail), "popup explains what the model needs");
} catch (e) {
  code = 1;
  console.log(`  ${e.message ?? e}`);
} finally {
  await context.close();
  rmSync(profile, { recursive: true, force: true });
}
process.exit(code);
