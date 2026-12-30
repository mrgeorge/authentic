// End-to-end check: the built extension (dist/) in headless Chromium, the stub /score server, and the fixture
// pages. A counting proxy sits between the extension and the server so the test can see every batch.
//   npm run e2e            (builds first; needs `uv` and the Python env from the repo root)
// Screenshots go to e2e/out/.

import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { createServer, request as httpRequest } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";
import { serveFixtures } from "../scripts/serve-fixtures.mjs";

const ext = fileURLToPath(new URL("../dist/", import.meta.url));
const repo = fileURLToPath(new URL("../../", import.meta.url));
const out = fileURLToPath(new URL("./out/", import.meta.url));
const SERVER = 8798, PROXY = 8799, FIXTURES = 8791;
mkdirSync(out, { recursive: true });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const results = [];
const check = async (name, fn) => {
  try {
    await fn();
    results.push(["ok", name]);
    console.log(`  ok   ${name}`);
  } catch (e) {
    results.push(["FAIL", name]);
    console.log(`  FAIL ${name}\n       ${String(e.message).split("\n").join("\n       ")}`);
  }
};

// ------------------------------------------------------------------------------------------ servers

const py = spawn("uv", ["run", "python", "-m", "authentic.server", "--port", String(SERVER), "--latency-ms", "60"], {
  cwd: repo,
  stdio: ["ignore", "inherit", "inherit"],
});
// Also on a crash (say, no browser): a server left running holds the terminal and the port.
process.on("exit", () => py.kill());
for (let i = 0; ; i++) {
  try {
    if ((await fetch(`http://127.0.0.1:${SERVER}/health`)).ok) break;
  } catch {}
  if (i > 100) throw new Error("stub server did not start");
  await sleep(200);
}

const batches = []; // {origin, ids, n}
const proxy = createServer((req, res) => {
  const chunks = [];
  req.on("data", (c) => chunks.push(c));
  req.on("end", () => {
    const body = Buffer.concat(chunks);
    if (req.url === "/score" && req.method === "POST") {
      const items = JSON.parse(body.toString()).items;
      batches.push({ origin: req.headers.origin, n: items.length, ids: items.map((i) => i.id), words: items.map((i) => i.text.split(/\s+/).length) });
    }
    const up = httpRequest(
      { host: "127.0.0.1", port: SERVER, path: req.url, method: req.method, headers: req.headers },
      (r) => {
        res.writeHead(r.statusCode, r.headers);
        r.pipe(res);
      },
    );
    up.end(body);
  });
});
await new Promise((r) => proxy.listen(PROXY, "127.0.0.1", r));
const fixtures = await serveFixtures(FIXTURES);
const base = `http://127.0.0.1:${FIXTURES}`;

// ------------------------------------------------------------------------------------------ browser

const profile = mkdtempSync(join(tmpdir(), "authentic-e2e-"));
const context = await chromium.launchPersistentContext(profile, {
  channel: "chromium",
  headless: true,
  viewport: { width: 1280, height: 900 },
  args: [`--disable-extensions-except=${ext}`, `--load-extension=${ext}`],
  ignoreDefaultArgs: ["--disable-back-forward-cache"], // Chrome's default: pages are kept when you navigate away
});
const worker = context.serviceWorkers()[0] ?? (await context.waitForEvent("serviceworker"));
const extId = new URL(worker.url()).host;
const setSettings = (s) => worker.evaluate((s) => chrome.storage.local.set({ settings: s }), s);
await setSettings({ port: PROXY, sites: { "127.0.0.1": true } });

const errors = [];
const open = async (path) => {
  const page = await context.newPage();
  page.on("pageerror", (e) => errors.push(`${path}: ${e.message}`));
  page.on("console", (m) => m.type() === "error" && errors.push(`${path}: ${m.text()}`));
  await page.goto(`${base}/${path}`);
  return page;
};
const badges = (page, sel = "") => page.locator(`authentic-overlay .badge${sel}, authentic-chip .badge${sel}`);
const done = (page) => badges(page, ":is(.ai, .mixed, .unsure, .human)");
const waitCount = async (loc, pred, what, ms = 8000) => {
  const t0 = Date.now();
  let n;
  while (Date.now() - t0 < ms) {
    n = await loc.count();
    if (pred(n)) return n;
    await sleep(100);
  }
  throw new Error(`timed out waiting for ${what} (last count ${n})`);
};
const highlightState = (page) =>
  page.evaluate(() =>
    Object.fromEntries(
      [...CSS.highlights].map(([name, h]) => [name, [...h].map((r) => r.toString().replace(/\s+/g, " "))]),
    ),
  );

console.log("feed fixture");
const feed = await open("feed.html");
await check("badges appear on long posts near the viewport; short ones get a quiet 'too short' chip", async () => {
  await waitCount(done(feed), (n) => n >= 2, "2 done badges");
  await sleep(500);
  // Alex and Sam are long and in view; Morgan's reshared post is long and may be near; Jordan, Casey's
  // comment and Riley's collapsed post are short and never get a badge.
  const n = await done(feed).count();
  assert.ok(n === 2 || n === 3, `got ${n}`);
  assert.ok((await badges(feed, ".short").count()) >= 2, "short posts lack a 'too short' chip");
  assert.equal(await badges(feed).count(), n + (await badges(feed, ".short").count()));
  assert.equal(await badges(feed, ".short").first().textContent(), "Too short to tell");
});
await check("text went only to 127.0.0.1 from the extension's origin, in batches", async () => {
  assert.ok(batches.length >= 1);
  for (const b of batches) assert.equal(b.origin, `chrome-extension://${extId}`);
  assert.ok(batches.every((b) => b.words.every((w) => w >= 75)), "a short unit was sent");
});
await check("badge wording says 'Reads as' with an uncertainty cue, or 'Unclear' between the bands", async () => {
  for (const b of await done(feed).all()) {
    const [label, title] = [await b.textContent(), await b.getAttribute("title")];
    if (label === "Unclear") assert.match(title, /^Unclear: the score falls between .* not proof\./);
    else {
      assert.match(title, /(weak|moderate|strong) signal\. A signal to read more closely, not proof\./);
      assert.match(label, /^Reads as (AI|human)$/);
    }
  }
});
await check("badges sit inline after the author's name, as chips in the page", async () => {
  assert.equal(await feed.locator(".update-components-actor__name authentic-chip").count(), await badges(feed).count());
  const name = await feed.locator(".update-components-actor__name").first().boundingBox();
  const chip = await feed.locator(".update-components-actor__name authentic-chip").first().boundingBox();
  assert.ok(chip.y >= name.y - 4 && chip.y + chip.height <= name.y + name.height + 4, "chip not on the name line");
});
await feed.screenshot({ path: join(out, "feed-badges.png") });
const flagged = badges(feed, ":is(.ai, .mixed)").first();
await check("clicking a badge draws span highlights and opens the card with a color key", async () => {
  await flagged.click();
  await feed.locator("authentic-overlay .card:visible").waitFor({ state: "visible" });
  const card = await feed.locator("authentic-overlay .card:visible").textContent();
  for (const s of ["Where it reads as AI", "AI-generated", "AI-assisted", "Human (unmarked)", "not proof"]) {
    assert.ok(card.includes(s), `card lacks "${s}"`);
  }
  assert.ok(!/spans are early|authentic-v|stub/.test(card), "card still shows the model line");
  // the score scale: the pin sits in the range it reads as, and the info tip opens on hover
  const c = feed.locator("authentic-overlay .card:visible");
  const [here, pin] = await Promise.all([c.locator(".scale .seg.here").boundingBox(), c.locator(".scale .pin").boundingBox()]);
  const mid = pin.x + pin.width / 2;
  assert.ok(mid >= here.x - 1 && mid <= here.x + here.width + 1, `pin ${mid} outside its range ${JSON.stringify(here)}`);
  await c.locator(".info").first().hover();
  assert.ok(await c.locator(".info .tip").first().isVisible(), "info tip didn't open on hover");
  assert.match(await c.locator(".info .tip").first().textContent(), /reads as AI/);
  const hl = await highlightState(feed);
  const ranges = Object.values(hl).flat();
  assert.ok(ranges.length >= 1, "no highlight ranges");
  for (const r of ranges) assert.match(r, /^\S.*\S$|^\S$/, `range with edge whitespace: "${r}"`);
  // the stub puts spans on sentence boundaries
  assert.ok(ranges.every((r) => /[.!?"')\]…\p{Extended_Pictographic}]$|#\w+$|\w$/u.test(r)), JSON.stringify(ranges));
  const unitText = await feed.locator(".update-components-text").nth(1).innerText();
  const squash = (s) => s.replace(/\s+/g, "");
  assert.equal(squash(ranges.join("")).length <= squash(unitText).length, true);
  for (const r of ranges) assert.ok(squash(unitText).includes(squash(r)), `range not in the post: ${r}`);
});
await feed.screenshot({ path: join(out, "feed-highlights.png") });
await check("the page's own DOM is not rewritten by highlights", async () => {
  const plain = await (await fetch(`${base}/feed.html`)).text();
  const n = (s) => (s.match(/<span/g) ?? []).length;
  const body = await feed.evaluate(() => document.body.innerHTML);
  assert.equal(n(body), n(plain.slice(plain.indexOf("<body>"))));
  assert.equal(await feed.locator("mark, [data-authentic-span]").count(), 0);
});
await check("the extension stores only its settings and activity counts: no page text", async () => {
  await sleep(1300); // activity rows are written a second after the last one
  const stored = await worker.evaluate(() => chrome.storage.local.get(null));
  assert.deepEqual(Object.keys(stored).filter((k) => k !== "settings" && k !== "activity"), []);
  assert.ok(!JSON.stringify(stored).includes("Leadership"), "page text in storage");
  assert.ok(stored.activity?.length >= 2, "no activity rows");
  for (const row of stored.activity) {
    assert.deepEqual(Object.keys(row).sort(), ["h", "site", "t", "v", "words"]);
    assert.match(row.h, /^[0-9a-f]{16}$/);
  }
});
await check("the card sits beside the post, not over its text", async () => {
  const card = await feed.locator("authentic-overlay .card:visible").boundingBox();
  const post = await feed.locator(".update-components-text").nth(1).boundingBox();
  assert.ok(card.x >= post.x + post.width, `card ${JSON.stringify(card)} post ${JSON.stringify(post)}`);
});
await check("clicking again hides the highlights", async () => {
  await flagged.click();
  await sleep(150);
  assert.deepEqual(Object.values(await highlightState(feed)).flat(), []);
});
await check("'see more' changes the text, so the post is read again and scored", async () => {
  const before = await done(feed).count();
  await feed.locator(".see-more").scrollIntoViewIfNeeded();
  await feed.locator(".see-more").click();
  await waitCount(done(feed), (n) => n === before + 1, "a badge on the expanded post");
});
await check("infinite scroll: new posts are found and scored as they come near", async () => {
  const before = await done(feed).count();
  for (let i = 0; i < 6; i++) {
    await feed.mouse.wheel(0, 1500);
    await sleep(250);
  }
  await waitCount(done(feed), (n) => n >= before + 2, "badges on appended posts");
});
await feed.screenshot({ path: join(out, "feed-scrolled.png") });
await check("cached by text hash: reloading never sends the same text twice", async () => {
  await feed.evaluate(() => scrollTo(0, 0));
  await feed.reload();
  await waitCount(done(feed), (k) => k >= 2, "badges after reload");
  await sleep(600);
  const ids = batches.flatMap((b) => b.ids);
  assert.equal(new Set(ids).size, ids.length, "a text was sent twice");
});

console.log("2026 feed fixture");
const feed26 = await open("feed-2026.html");
await check("current feed markup: on a promoted post the chip is in the name row, not the 'Promoted by' line", async () => {
  await waitCount(feed26.locator(".x4p authentic-chip, .x4r > authentic-chip"), (n) => n >= 3, "chips", 5000);
  assert.equal(await feed26.locator(".x4p authentic-chip").count(), 0);
});
await check("current feed markup: chips in the name row; verdicts on the long posts, 'too short' on the short one", async () => {
  await waitCount(done(feed26), (n) => n >= 3, "3 badges");
  await sleep(500);
  assert.equal(await done(feed26).count(), 3);
  assert.equal(await badges(feed26, ".short").count(), 1);
  assert.equal(await feed26.locator(".x4r > authentic-chip").count(), 4);
  assert.equal(await feed26.locator(".x7a authentic-chip, .x4s authentic-chip").count(), 0); // not on comments or "likes this"
});
await check("current feed markup: clicking the chip inside the author link opens the card, not the profile", async () => {
  const url = feed26.url();
  await done(feed26).first().click();
  await feed26.locator("authentic-overlay .card:visible").waitFor();
  assert.equal(feed26.url(), url);
  const card = await feed26.locator("authentic-overlay .card:visible").textContent();
  assert.match(card, /Where it reads as AI/);
  assert.match(card, /\d+%/);
  await done(feed26).first().click();
});
await check("current feed markup: a chip removed by a re-render comes back", async () => {
  await feed26.evaluate(() => document.querySelectorAll("authentic-chip").forEach((c) => c.remove()));
  await waitCount(feed26.locator(".x4r > authentic-chip"), (n) => n === 4, "chips re-attached", 3000);
});
await check("current feed markup: hovering the chip (the link's hover card) leaves it after the degree", async () => {
  const chip = feed26.locator(".x4r > authentic-chip").first();
  const before = await chip.boundingBox();
  await chip.hover();
  await sleep(900);
  assert.equal(await feed26.locator(".x4r > authentic-chip").count(), 4, "a chip left the name row");
  const after = await chip.boundingBox();
  assert.ok(Math.abs(after.x - before.x) < 1 && Math.abs(after.y - before.y) < 1, "chip moved on hover");
  // clicking while the hover card's spans are in: opens our card, stays in place, doesn't follow the link
  const url = feed26.url();
  await chip.click();
  await sleep(900);
  assert.equal(feed26.url(), url);
  const still = await chip.boundingBox();
  assert.ok(Math.abs(still.x - before.x) < 1, "chip moved after the click");
  await chip.click();
  await feed26.mouse.move(0, 0);
});
await check("current feed markup: the chip is centred on the name, and stays light on a light page in OS dark mode", async () => {
  const name = await feed26.locator(".x4f").first().boundingBox();
  const chip = await feed26.locator(".x4r > authentic-chip .badge").first().boundingBox();
  assert.ok(Math.abs(chip.y + chip.height / 2 - (name.y + name.height / 2)) <= 1.5, "chip off the name's center");
  await feed26.emulateMedia({ colorScheme: "dark" });
  await sleep(500);
  const bg = await feed26.locator(".x4r > authentic-chip .badge").first().evaluate((b) => getComputedStyle(b).backgroundColor);
  const nums = bg.match(/[\d.]+/g).map(Number);
  const rgb = bg.startsWith("color(") ? nums.slice(0, 3).map((c) => c * 255) : nums.slice(0, 3);
  assert.ok(rgb.every((c) => c > 180), `chip background is dark on a light page: ${bg}`);
  await feed26.emulateMedia({ colorScheme: "light" });
});
await check("current feed markup: highlights inside the clamped text box", async () => {
  await badges(feed26, ":is(.ai, .mixed, .unsure, .human)").first().click();
  await sleep(200);
  const ranges = Object.values(await highlightState(feed26)).flat();
  for (const r of ranges) assert.ok(!r.includes("… more"), `range covers the more button: ${r}`);
});
await feed26.screenshot({ path: join(out, "feed-2026.png") });

console.log("notion-like fixture");
const doc = await open("notion.html");
await check("one badge per long section", async () => {
  await waitCount(done(doc), (n) => n >= 2, "section badges");
  await sleep(600);
  const n = await done(doc).count();
  assert.ok(n === 3 || n === 2, `expected 2-3 section badges, got ${n}`); // the last may be outside the near zone
});
await doc.screenshot({ path: join(out, "notion-badges.png") });
await check("badges stay inside the nested scroller, below its top bar", async () => {
  await doc.locator('[data-block-id="b09"]').scrollIntoViewIfNeeded();
  await doc.locator(".notion-scroller").evaluate((s) => s.scrollBy(0, 120));
  await sleep(300);
  const bar = await doc.locator(".notion-topbar").boundingBox();
  for (const b of await done(doc).all()) {
    const box = await b.boundingBox();
    if (box) assert.ok(box.y >= bar.y + bar.height, `badge at ${box.y} over the top bar`);
  }
});
await check("sections in the nested scroller are scored as it scrolls", async () => {
  await doc.locator('[data-block-id="b16"]').scrollIntoViewIfNeeded();
  await waitCount(done(doc), (n) => n === 3, "3 section badges");
});
await check("editing a block rescores its section", async () => {
  const n = batches.length;
  const block = doc.locator('[data-block-id="b17"] [contenteditable]');
  await block.click();
  await doc.keyboard.press("End");
  await doc.keyboard.type(" One more sentence typed by the test.");
  await waitCount({ count: async () => batches.length }, (k) => k > n, "a new batch after the edit");
  await waitCount(done(doc), (k) => k === 3, "3 badges after rescoring");
});
await check("highlights work inside contenteditable blocks", async () => {
  await done(doc).last().click();
  await sleep(200);
  assert.ok(Object.values(await highlightState(doc)).flat().length >= 1);
});
await doc.screenshot({ path: join(out, "notion-highlights.png") });

console.log("article fixture");
const art = await open("article.html");
await check("one badge for the article body", async () => {
  await waitCount(done(art), (n) => n === 1, "article badge");
  const b = batches.at(-1);
  assert.equal(b.n, 1);
  assert.ok(b.words[0] > 350 && b.words[0] < 700, `article words ${b.words[0]}`);
});
await check("the badge stays in view while reading a long article", async () => {
  await art.mouse.wheel(0, 900);
  await sleep(300);
  const box = await done(art).boundingBox();
  assert.ok(box && box.y >= 0 && box.y < 900, JSON.stringify(box));
});
await art.mouse.wheel(0, -900);
await sleep(200);
await done(art).click();
await sleep(200);
await art.screenshot({ path: join(out, "article-highlights.png") });

console.log("forum fixture (passages)");
await check("a page with no article: its comments in passages, each scored as it comes near", async () => {
  const n0 = batches.length;
  const forum = await open("forum.html");
  await waitCount(done(forum), (n) => n >= 2, "passage badges");
  const sent = batches.slice(n0).flatMap((b) => b.words);
  assert.ok(sent.length >= 2 && sent.every((w) => w >= 75 && w < 400), `passage words ${sent}`);
  // Scrolled so the first passage runs under the sticky top bar: its badge pins below the bar, not over it.
  await forum.evaluate(() => scrollTo(0, 150));
  await sleep(300);
  const { bar, tops } = await forum.evaluate(() => {
    const bar = document.querySelector(".top").getBoundingClientRect().bottom;
    const tops = [...document.querySelector("authentic-overlay").shadowRoot.querySelectorAll(".layer > .badge")]
      .map((b) => b.getBoundingClientRect())
      .filter((r) => r.width && r.bottom > 0 && r.top < innerHeight)
      .map((r) => r.top);
    return { bar, tops };
  });
  assert.ok(tops.length >= 1 && tops.every((t) => t >= bar), `badge tops ${tops} vs bar bottom ${bar}`);
  await forum.screenshot({ path: join(out, "forum-pinned.png") });
  await forum.close();
});

console.log("live blog");
await check("a live blog: each post its own text, a short one marked too short, no highlight over the photo", async () => {
  await setSettings({ port: PROXY, sites: { "127.0.0.1": true }, alwaysSpans: true });
  const p = await open("liveblog.html");
  await waitCount(done(p), (n) => n >= 2, "post badges");
  await badges(p, ".short").first().waitFor({ timeout: 5000 });
  assert.equal(await badges(p, ".short").count(), 1, "one too-short post");
  assert.match(await badges(p, ".short").first().textContent(), /Too short to tell/);
  // whatever is highlighted, nothing is drawn over the photo or its caption
  const overFigure = await p.evaluate(() => {
    const fig = document.querySelector("figure");
    const ranges = [...CSS.highlights.values()].flatMap((h) => [...h]);
    return { n: ranges.length, over: ranges.some((r) => r.intersectsNode(fig)) };
  });
  assert.ok(overFigure.n > 0, "some highlights drawn");
  assert.equal(overFigure.over, false, "a highlight over the photo");
  await p.screenshot({ path: join(out, "liveblog.png") });
  await p.close();
  await setSettings({ port: PROXY, sites: { "127.0.0.1": true } });
});

console.log("X post page");
await check("a post's own page: chip on the name's line, and its card opens after the page drops our layer", async () => {
  await setSettings({ port: PROXY, sites: { "127.0.0.1": true, "x.com": true } });
  const p = await context.newPage();
  // the fixture under X's own address, since the adapter knows this markup by hostname; nothing reaches x.com
  await p.route("https://x.com/**", (r) =>
    r.fulfill({ contentType: "text/html", body: readFileSync(new URL("../fixtures/x-post.html", import.meta.url), "utf8") }));
  await p.goto("https://x.com/ana/status/1");
  await waitCount(p.locator("#name-line authentic-chip .badge:is(.ai, .mixed, .unsure, .human)"), (n) => n === 1, "the chip");
  await p.evaluate(() => document.querySelector("authentic-overlay").remove()); // what X's React app does as it starts
  await p.locator("#name-line authentic-chip .badge").click();
  await p.locator("authentic-overlay .card").first().waitFor({ state: "visible", timeout: 3000 });
  await p.screenshot({ path: join(out, "x-post.png") });
  await p.close();
});
await check("a floating badge comes back after the page drops our layer", async () => {
  const p = await open("article.html");
  await waitCount(done(p), (n) => n === 1, "the article badge");
  await p.evaluate(() => document.querySelector("authentic-overlay").remove());
  await waitCount(done(p), (n) => n === 1, "the badge again", 3000);
  await p.close();
});

console.log("back/forward cache");
await check("leaving a page into the back/forward cache and coming back: no errors, badges still there", async () => {
  const logged = [];
  const listen = (m) => /lastError|message channel/i.test(m.text()) && logged.push(m.text());
  context.on("console", listen);
  worker.on("console", listen);
  const p = await open("feed.html");
  p.on("console", listen);
  await waitCount(done(p), (n) => n >= 2, "done badges");
  await p.evaluate(() => (window.__kept = true));
  await p.goto(`${base}/forum.html`);
  await sleep(500);
  await p.goBack({ waitUntil: "commit" }); // a page restored from the cache fires no load event
  await sleep(300);
  const restored = await p.evaluate(() => (window.__kept ? "from the cache" : "reloaded"));
  await sleep(1500);
  await waitCount(done(p), (n) => n >= 2, "done badges after coming back");
  context.off("console", listen);
  worker.off("console", listen);
  await p.close();
  assert.equal(restored, "from the cache", "the page was reloaded, so the cache wasn't tested");
  assert.deepEqual(logged, []);
});

console.log("always show highlights");
await check("with 'always show highlights', spans are drawn without a click, and go when it is off", async () => {
  await setSettings({ port: PROXY, sites: { "127.0.0.1": true }, alwaysSpans: true });
  const p = await open("feed.html");
  await waitCount(done(p), (n) => n >= 2, "done badges");
  const t0 = Date.now();
  while (Date.now() - t0 < 4000 && !Object.values(await highlightState(p)).flat().length) await sleep(100);
  assert.ok(Object.values(await highlightState(p)).flat().length > 0, "no highlights without a click");
  assert.equal(await p.locator("authentic-overlay .card:visible").count(), 0, "a card opened by itself");
  await setSettings({ port: PROXY, sites: { "127.0.0.1": true }, alwaysSpans: false });
  await sleep(300);
  assert.deepEqual(Object.values(await highlightState(p)).flat(), []);
  await p.close();
});

console.log("show badges for");
await check("an unticked verdict gets no badge and no highlights, and comes back when ticked again", async () => {
  // the options page writes the setting: untick "Reads as human" there
  const opts = await context.newPage();
  await opts.goto(`chrome-extension://${extId}/options.html`);
  await opts.locator('#verdicts input[data-verdict="human"]').uncheck();
  await sleep(200);
  const stored = await worker.evaluate(() => chrome.storage.local.get("settings").then((r) => r.settings.hiddenVerdicts));
  assert.deepEqual(stored, ["human"]);
  await opts.close();

  const on = { port: PROXY, sites: { "127.0.0.1": true }, alwaysSpans: true };
  await setSettings(on);
  const p = await open("feed.html");
  await waitCount(done(p), (n) => n >= 2, "done badges");
  await sleep(500);
  const before = await done(p).count();
  const v = (await done(p).first().getAttribute("class")).split(/\s+/).find((c) => ["ai", "mixed", "unsure", "human"].includes(c));
  const ofV = await badges(p, `.${v}`).count();
  await setSettings({ ...on, hiddenVerdicts: [v] });
  await waitCount(badges(p, `.${v}`), (n) => n === 0, `no '${v}' badges`, 3000);
  assert.equal(await done(p).count(), before - ofV, "other verdicts' badges stayed");
  // every scored verdict hidden: no badges, and no highlights though "always show highlights" is on
  await setSettings({ ...on, hiddenVerdicts: ["ai", "mixed", "unsure", "human"] });
  await waitCount(done(p), (n) => n === 0, "no done badges", 3000);
  await sleep(200);
  assert.deepEqual(Object.values(await highlightState(p)).flat(), []);
  await setSettings(on);
  await waitCount(done(p), (n) => n === before, "badges back", 3000);
  await p.close();
  await setSettings({ port: PROXY, sites: { "127.0.0.1": true } });
});

console.log("activity view");
await check("the options page counts what was read, overall and by site", async () => {
  await sleep(1300);
  const p = await context.newPage();
  await p.goto(`chrome-extension://${extId}/options.html`);
  await p.locator("#summary .stats").waitFor({ timeout: 5000 });
  const read = Number((await p.locator("#summary .stat b").first().textContent()).replace(/,/g, ""));
  assert.ok(read >= 4, `texts read ${read}`);
  await p.locator("#by-site").check();
  await p.locator("#sites-table td.site", { hasText: "127.0.0.1" }).waitFor({ timeout: 3000 });
  await p.locator('#span button[data-span="hour"]').click();
  assert.equal(await p.locator('#span button[aria-checked="true"]').textContent(), "Last hour");
  const { version } = JSON.parse(readFileSync(new URL("../manifest.json", import.meta.url), "utf8"));
  assert.equal(await p.locator("#version").textContent(), `v${version}`);
  await p.screenshot({ path: join(out, "options.png"), fullPage: true });
  const nSites = JSON.parse(readFileSync(new URL("../src/shared/sites.json", import.meta.url), "utf8")).sites.length;
  assert.equal(await p.locator("#default-sites input").count(), nSites, "one switch per default site");
  await p.close();
});

await check("popup: a switch and icon per default site, 'All others', and the sites added one at a time", async () => {
  const before = await worker.evaluate(() => chrome.storage.local.get("settings").then((r) => r.settings));
  const p = await context.newPage();
  await p.goto(`chrome-extension://${extId}/popup.html`);
  const nSites = JSON.parse(readFileSync(new URL("../src/shared/sites.json", import.meta.url), "utf8")).sites.length;
  await p.locator("#default-sites input.toggle").first().waitFor({ timeout: 3000 });
  assert.equal(await p.locator("#default-sites input.toggle").count(), nSites);
  assert.equal(await p.locator("#default-sites .site-row:visible").count(), 4, "four shown before 'Show all'");
  await p.locator("#show-all").click();
  await waitCount(p.locator("#default-sites .site-row:visible"), (n) => n === nSites, "all default sites shown");
  await p.locator('#default-sites input[aria-label="Reddit"]').uncheck();
  await waitCount({ count: () => worker.evaluate(() => chrome.storage.local.get("settings").then((r) => (r.settings.sites["reddit.com"] === false ? 1 : 0))) },
    (n) => n === 1, "reddit.com switched off");
  assert.ok(await p.locator("#all-sites").isVisible());
  await p.locator('#other-sites input[aria-label="127.0.0.1"]').waitFor({ timeout: 3000 });
  await p.locator("#all-sites").check();
  await p.locator("#other-sites .site-row.superseded").first().waitFor({ timeout: 3000 });
  assert.ok(await p.locator('#other-sites input[aria-label="127.0.0.1"]').isDisabled(), "added site disabled under All others");
  await p.close();
  await setSettings(before);
});

await check("other sites: add one by domain, remove it; 'All others' greys the list out", async () => {
  const before = await worker.evaluate(() => chrome.storage.local.get("settings").then((r) => r.settings));
  const p = await context.newPage();
  await p.goto(`chrome-extension://${extId}/options.html`);
  await p.locator("#add-domain").fill("not a site");
  await p.locator("#add-site button").click();
  await p.locator("#other-note", { hasText: "isn't a site name" }).waitFor({ timeout: 3000 });
  await p.locator("#add-domain").fill("https://www.MySite.xyz/some/page");
  await p.locator("#add-site button").click();
  await p.locator("#other-list li", { hasText: "mysite.xyz" }).waitFor({ timeout: 3000 });
  const stored = await worker.evaluate(() => chrome.storage.local.get("settings").then((r) => r.settings.sites));
  assert.equal(stored["mysite.xyz"], true);
  await p.locator("#all-sites").check();
  await p.locator("#other-sites.superseded").waitFor({ timeout: 3000 });
  assert.ok(await p.locator("#add-domain").isDisabled(), "entry disabled while All others is on");
  assert.ok(await p.locator('#other-list button[aria-label="Remove mysite.xyz"]').isDisabled(), "remove disabled");
  await p.screenshot({ path: join(out, "options-sites.png"), fullPage: true });
  await p.locator("#all-sites").uncheck();
  await p.locator("#other-sites:not(.superseded)").waitFor({ timeout: 3000 });
  await p.locator('#other-list button[aria-label="Remove mysite.xyz"]').click();
  await p.locator("#other-list li").first().waitFor({ state: "detached", timeout: 3000 }).catch(() => {});
  assert.equal(await p.locator("#other-list li", { hasText: "mysite.xyz" }).count(), 0);
  await p.close();
  await setSettings(before);
});

console.log("per-site switch");
await check("switching the site off removes badges and highlights", async () => {
  await setSettings({ port: PROXY, sites: { "127.0.0.1": false } });
  await waitCount(badges(art), (n) => n === 0, "badges gone");
  assert.deepEqual(Object.values(await highlightState(art)).flat(), []);
  await setSettings({ port: PROXY, sites: { "127.0.0.1": true } });
  await waitCount(done(art), (n) => n === 1, "badge back");
});
await check("a site that is off by default sends nothing", async () => {
  await setSettings({ port: PROXY, sites: {} });
  const n = batches.length;
  const p = await open("article.html");
  await sleep(1200);
  assert.equal(batches.length, n);
  assert.equal(await badges(p).count(), 0);
});

console.log("server offline");
await check("badges show an offline state when the server is down", async () => {
  await setSettings({ port: 1, sites: { "127.0.0.1": true } });
  const p = await open("feed.html");
  await feed.close(); // don't let the earlier tab's cache answer: new text needed
  await p.evaluate(() => {
    const t = document.querySelector(".update-components-text span");
    t.append(" An extra sentence so this text is not in the cache.");
  });
  await waitCount(badges(p, ".error"), (n) => n >= 1, "an offline badge");
});

console.log("popup");
await check("popup shows the server status", async () => {
  await setSettings({ port: PROXY, sites: { "127.0.0.1": true } });
  const p = await context.newPage();
  await p.goto(`chrome-extension://${extId}/popup.html`);
  await p.locator("#status.ok").waitFor({ timeout: 5000 });
  assert.match(await p.locator("#status").textContent(), /stub backend/);
  assert.ok(!/this is wrong|export/i.test(await p.locator("body").innerText()), "popup still offers feedback");
  const { version } = JSON.parse(readFileSync(new URL("../manifest.json", import.meta.url), "utf8"));
  assert.equal(await p.locator("#version").textContent(), `v${version}`);
});

await check("no page errors", async () => assert.deepEqual(errors.filter((e) => !e.includes("favicon")), []));

await context.close();
rmSync(profile, { recursive: true, force: true });
proxy.close();
fixtures.close();
py.kill();
const failed = results.filter(([r]) => r === "FAIL").length;
console.log(`\n${results.length - failed} passed, ${failed} failed; ${batches.length} batches, sizes ${batches.map((b) => b.n).join(",")}`);
process.exit(failed ? 1 : 0);
