// The store's promo video (it takes a YouTube link): the built extension (dist/, with the in-browser engine)
// labelling the synthetic pages fixtures/store-video-feed.html and fixtures/store-doc.html with the real model, live,
// on this machine's GPU, with "Always show highlights" on, framed with captions and title cards like the store screenshots (e2e/store-slides.mjs).
//
//   node e2e/store-video.mjs     (build first with AUTHENTIC_TVMJS, AUTHENTIC_MLC_WASM, AUTHENTIC_MLC_WEIGHTS; needs ffmpeg)
//
// Writes store/video/authentic-demo.mp4 (1920x1080, 30 fps, no sound). Every label is the model's own verdict, scored
// while the page is recorded: the model is loaded first on another page, so nothing on these pages is cached. The
// recording runs in real time. The pointer is drawn into the page, since a headless browser has none. The activity
// scene near the end is a still of the options page over example data (e2e/store-activity.mjs), and says so.

import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";
import { serveFixtures } from "../scripts/serve-fixtures.mjs";

const root = fileURLToPath(new URL("../", import.meta.url));
const ext = join(root, "dist/");
const outDir = join(root, "store/video");
if (!existsSync(join(ext, "engine/model.wasm"))) throw new Error("dist/ has no in-browser engine: build with the AUTHENTIC_* variables");
mkdirSync(outDir, { recursive: true });
const work = mkdtempSync(join(tmpdir(), "authentic-video-"));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// Layout of the 1920x1080 frame: the caption on the left, a narrow browser window on the right, so the feed fills
// it. The 700x760 page (recorded at 2x) is scaled to 860x934.
const VIEW = { width: 700, height: 760 };
const W = 1920, H = 1080, PAGE = { w: 860, h: 934 }, WIN = { x: 940, y: 55, bar: 36 };

// ---- 1. Record --------------------------------------------------------------------------------------------------

const PORT = Number(process.env.FIXTURES_PORT ?? 8796);
const server = await serveFixtures(PORT);
const profile = mkdtempSync(join(tmpdir(), "authentic-video-profile-"));
const context = await chromium.launchPersistentContext(profile, {
  channel: "chromium",
  headless: true,
  viewport: VIEW,
  deviceScaleFactor: 2,
  args: [`--disable-extensions-except=${ext}`, `--load-extension=${ext}`, "--enable-unsafe-webgpu"],
});
const badges = (page, sel = "") => page.locator(`authentic-overlay .badge${sel}, authentic-chip .badge${sel}`);
const DONE = ":is(.ai, .mixed, .unsure, .human, .short)";

/** Frames from the page's screencast, each with its time in seconds; `marks` names where each scene starts. */
const frames = [];
const marks = [];
let cdp;
async function startCast(page) {
  cdp = await context.newCDPSession(page);
  cdp.on("Page.screencastFrame", async ({ data, metadata, sessionId }) => {
    const file = join(work, `f${String(frames.length).padStart(5, "0")}.jpg`);
    writeFileSync(file, Buffer.from(data, "base64"));
    frames.push({ file, t: metadata.timestamp });
    await cdp.send("Page.screencastFrameAck", { sessionId }).catch(() => {});
  });
  await cdp.send("Page.startScreencast", { format: "jpeg", quality: 95, everyNthFrame: 1 });
}
/** A scene starts (or, as "cut", the recording pauses) now. A still page sends no frames, so a scene runs to the next mark. */
const mark = (scene) => marks.push({ scene, t: Date.now() / 1000 });

/** A pointer drawn into the page, moved with an ease to a point and clicked there. */
async function pointTo(page, locator) {
  const box = await locator.boundingBox();
  const x = box.x + box.width * 0.4, y = box.y + box.height * 0.6;
  await page.evaluate(async ([x, y]) => {
    let p = document.getElementById("demo-pointer");
    if (!p) {
      p = document.createElement("div");
      p.id = "demo-pointer";
      p.innerHTML = `<svg width="26" height="26" viewBox="0 0 24 24"><path d="M5 3l14 8-6 1.6L10 19z" fill="#111" stroke="#fff" stroke-width="1.6" stroke-linejoin="round"/></svg>`;
      p.style.cssText = "position:fixed;z-index:2147483647;pointer-events:none;left:0;top:0;transition:transform .9s cubic-bezier(.4,0,.2,1);filter:drop-shadow(0 2px 3px rgba(0,0,0,.3))";
      p.style.transform = `translate(${innerWidth * 0.75}px, ${innerHeight * 0.85}px)`;
      document.body.append(p);
      await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    }
    p.style.transform = `translate(${x - 4}px, ${y - 3}px)`;
    await new Promise((r) => setTimeout(r, 1000));
  }, [x, y]);
  await sleep(250);
  await locator.click();
}

/** Scroll by `dy` over `ms` with an ease, as a reader would. */
const scrollBy = (page, dy, ms) =>
  page.evaluate(([dy, ms]) => new Promise((done) => {
    const y0 = scrollY, t0 = performance.now();
    const ease = (t) => (t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2);
    const step = (now) => {
      const t = Math.min(1, (now - t0) / ms);
      scrollTo(0, y0 + dy * ease(t));
      t < 1 ? requestAnimationFrame(step) : done();
    };
    requestAnimationFrame(step);
  }), [dy, ms]);

let code = 0;
try {
  const sw = context.serviceWorkers()[0] ?? (await context.waitForEvent("serviceworker"));
  await sw.evaluate(() => chrome.storage.local.set({ settings: { backend: "browser", modelUrl: "", sites: { "127.0.0.1": true }, alwaysSpans: true } }));

  // Load the model on another page, so the recorded pages are scored live and nothing on them is cached.
  const warm = await context.newPage();
  await warm.goto(`http://127.0.0.1:${PORT}/article.html`);
  for (const t0 = Date.now(); !(await badges(warm, DONE).count()); await sleep(500))
    if (Date.now() - t0 > 180_000) throw new Error("model not loaded after 3 minutes");
  await warm.close();
  console.log("  model loaded");

  const page = await context.newPage();
  await page.goto(`http://127.0.0.1:${PORT}/store-video-feed.html`);
  await startCast(page);
  mark("feed");
  await sleep(2600);
  const depth = await page.evaluate(() => document.documentElement.scrollHeight - innerHeight);
  await scrollBy(page, depth, 6500);
  await sleep(1200);
  await scrollBy(page, -depth, 1600);
  await sleep(400);

  mark("details");
  const ai = badges(page, ".ai").first();
  await pointTo(page, ai);
  await page.locator("authentic-overlay .card:visible").waitFor();
  await sleep(3600);

  mark("cut");
  await cdp.send("Page.stopScreencast");
  await page.goto(`http://127.0.0.1:${PORT}/store-doc.html`);
  await startCast(page);
  mark("doc");
  await sleep(2200);
  const flagged = badges(page, ":is(.ai, .mixed)").first();
  for (const t0 = Date.now(); !(await flagged.count()); await sleep(250))
    if (Date.now() - t0 > 30_000) throw new Error("doc: no section labelled AI");
  await pointTo(page, flagged);
  await page.locator("authentic-overlay .card:visible").waitFor();
  await sleep(3400);
  mark("cut");
  await cdp.send("Page.stopScreencast");
  const labels = await badges(page).evaluateAll((bs) => bs.map((b) => `${b.className}: ${b.textContent}`));
  console.log(`  ${frames.length} frames; doc labels: ${labels.join(" | ")}`);
} catch (e) {
  code = 1;
  console.log(`  FAIL ${e.stack ?? e}`);
} finally {
  await context.close().catch(() => {});
  server.close();
  rmSync(profile, { recursive: true, force: true });
}
if (code) process.exit(code);

// ---- 2. Cards and backdrops, drawn in HTML like the slides ------------------------------------------------------

const png = (p) => `data:image/png;base64,${readFileSync(join(root, p)).toString("base64")}`;
const icon = png("icons/icon-128.png");
const CSS = `
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { width: ${W}px; height: ${H}px; overflow: hidden; position: relative; background: #f6f4ef; color: #0f1a1f;
    font-family: -apple-system, "SF Pro Display", "Segoe UI", system-ui, sans-serif; -webkit-font-smoothing: antialiased; }
  body::before { content: ""; position: absolute; inset: 0;
    background: radial-gradient(60% 70% at 100% 0%, rgba(13,148,136,.10), transparent 70%),
                radial-gradient(50% 60% at 0% 100%, rgba(13,148,136,.06), transparent 70%); }
  mark { color: inherit; background: #f5d0fe; border-radius: 8px; padding: 0 .12em; }
  .side { position: absolute; left: 120px; top: 0; bottom: 0; width: 740px; display: flex; flex-direction: column; justify-content: center; }
  .logo { position: absolute; left: 120px; top: 64px; display: flex; align-items: center; gap: 14px; font-size: 30px; font-weight: 800; letter-spacing: -.02em; }
  .logo img { width: 46px; height: 46px; border-radius: 11px; }
  .cap { font-size: 76px; font-weight: 800; letter-spacing: -.035em; line-height: 1.08; }
  .eg { font-size: 22px; font-weight: 600; color: #7a868c; margin-top: 26px; }
  .capsub { font-size: 32px; line-height: 1.4; color: #4a5a62; margin-top: 30px; }
  .win { position: absolute; left: ${WIN.x}px; top: ${WIN.y}px; width: ${PAGE.w}px; height: ${PAGE.h + WIN.bar}px; border-radius: 14px;
    background: #fff; box-shadow: 0 0 0 1px rgba(15,26,31,.10), 0 30px 70px rgba(15,26,31,.18); overflow: hidden; }
  .bar { height: ${WIN.bar}px; background: #ecebe7; display: flex; align-items: center; gap: 8px; padding: 0 16px; }
  .bar i { width: 12px; height: 12px; border-radius: 50%; background: #d3d1cb; }
  .card { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center; }
  .brand { display: flex; align-items: center; gap: 30px; font-size: 104px; font-weight: 800; letter-spacing: -.04em; }
  .brand img { width: 120px; height: 120px; border-radius: 26px; }
  .big { font-size: 76px; font-weight: 800; letter-spacing: -.035em; line-height: 1.1; margin-top: 56px; }
  .sub { font-size: 38px; color: #4a5a62; margin-top: 30px; font-style: italic; }
  .ticks { display: flex; gap: 44px; margin-top: 54px; font-size: 32px; font-weight: 650; }
  .ticks span::before { content: "✓"; color: #0d9488; font-weight: 800; margin-right: 12px; }
`;
const backdrop = (caption, sub, note = "") => `<div class="logo"><img src="${icon}">Authentic</div>
  <div class="side"><div class="cap">${caption}</div><div class="capsub">${sub}</div>${note}</div>
  <div class="win"><div class="bar"><i></i><i></i><i></i></div></div>`;
const CARDS = {
  intro: `<div class="card"><div class="brand"><img src="${icon}">Authentic</div>
    <div class="big">Spot <mark>AI‑written</mark> posts as you scroll</div>
    <div class="sub">No delving required.</div></div>`,
  feed: backdrop("Labels appear<br><mark>as you scroll</mark>", "The passages that read as AI light up. Rich tapestries included."),
  details: backdrop("Click a label<br>for <mark>the details</mark>", "How strong the signal is, and how much of the text reads as AI."),
  activity: backdrop("How much of<br><mark>your feed</mark> reads as AI?", "A week of reading at a glance, site by site. Only counts are kept, on your computer.",
    `<div class="eg">Example data</div>`),
  doc: backdrop("Docs and articles,<br><mark>section by section</mark>", "Notion, Medium, Substack, GitHub and more."),
  outro: `<div class="card"><div class="brand" style="font-size:84px"><img src="${icon}" style="width:96px;height:96px;border-radius:21px">Authentic</div>
    <div class="big" style="margin-top:48px">Runs on <mark>your device</mark>.<br>Nothing leaves your browser.</div>
    <div class="ticks"><span>No account</span><span>No tracking</span><span>Free and open source</span></div></div>`,
};
const browser = await chromium.launch({ channel: "chromium" });
for (const [name, html] of Object.entries(CARDS)) {
  const page = await browser.newPage({ viewport: { width: W, height: H }, deviceScaleFactor: 1 });
  await page.setContent(`<!doctype html><meta charset="utf-8"><style>${CSS}</style>${html}`);
  await page.evaluate(() => document.fonts.ready);
  await page.screenshot({ path: join(work, `${name}.png`) });
  await page.close();
}
await browser.close();

// ---- 3. Compose with ffmpeg -------------------------------------------------------------------------------------

const ff = (...args) => execFileSync("ffmpeg", ["-loglevel", "error", "-y", ...args], { stdio: "inherit" });
const ENC = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "30", "-crf", "16", "-preset", "slow"];
const parts = [];
const still = (name, secs) => {
  const f = join(work, `part-${parts.length}.mp4`);
  ff("-loop", "1", "-t", String(secs), "-i", join(work, `${name}.png`), ...ENC, f);
  parts.push(f);
};
// Each scene: its frames, each held until the next one arrives, scaled into the window on its backdrop.
const scene = (name, t0, t1) => {
  const own = frames.filter((f) => f.t >= t0 - 0.05 && f.t < t1);
  const list = own.map((f, i) => `file '${f.file}'\nduration ${((own[i + 1]?.t ?? t1) - f.t).toFixed(4)}`).join("\n");
  const listFile = join(work, `${name}.txt`);
  writeFileSync(listFile, `${list}\nfile '${own.at(-1).file}'\n`);
  const f = join(work, `part-${parts.length}.mp4`);
  ff("-loop", "1", "-i", join(work, `${name}.png`), "-f", "concat", "-safe", "0", "-i", listFile,
    "-filter_complex", `[1]scale=${PAGE.w}:${PAGE.h}:flags=lanczos,fps=30[p];[0][p]overlay=${WIN.x}:${WIN.y + WIN.bar}:shortest=1`,
    "-t", (t1 - t0).toFixed(3), ...ENC, f);
  parts.push(f);
};
still("intro", 2.6);
for (let i = 0; i < marks.length - 1; i++) if (marks[i].scene !== "cut") scene(marks[i].scene, marks[i].t, marks[i + 1].t);
// The activity view (e2e/store-activity.mjs): a still, since its counts are example data, not this recording's.
const activity = join(root, "store/captures/activity-page.png");
if (existsSync(activity)) {
  const f = join(work, `part-${parts.length}.mp4`);
  ff("-loop", "1", "-t", "4", "-i", join(work, "activity.png"), "-loop", "1", "-t", "4", "-i", activity,
    "-filter_complex", `[1]scale=${PAGE.w}:${PAGE.h}:flags=lanczos[p];[0][p]overlay=${WIN.x}:${WIN.y + WIN.bar}`, ...ENC, f);
  parts.push(f);
}
still("outro", 3.6);
// Join with short crossfades.
const durs = parts.map((p) => Number(execFileSync("ffprobe", ["-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p]).toString()));
const X = 0.35;
let chain = "", last = "[0]", off = 0;
for (let i = 1; i < parts.length; i++) {
  off += durs[i - 1] - X;
  chain += `${last}[${i}]xfade=transition=fade:duration=${X}:offset=${off.toFixed(3)}[x${i}];`;
  last = `[x${i}]`;
}
const out = join(outDir, "authentic-demo.mp4");
ff(...parts.flatMap((p) => ["-i", p]), "-filter_complex", chain.slice(0, -1).replace(/\[x\d+\]$/, "[v]") + "", "-map", "[v]",
  ...ENC, "-movflags", "+faststart", out);
rmSync(work, { recursive: true, force: true });
console.log(`  written ${out}`);
