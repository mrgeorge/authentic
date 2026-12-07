// Playwright comes from the extension's dev dependencies: run `npm install` in extension/ first.
import { createRequire } from "node:module";
const { chromium } = createRequire(new URL("../../../extension/package.json", import.meta.url))("playwright");
import { writeFileSync } from "node:fs";
const [url, profile, out] = process.argv.slice(2);
const ctx = await chromium.launchPersistentContext(profile, { channel: "chrome", headless: false, args: ["--enable-unsafe-webgpu"] });
const page = await ctx.newPage();
page.on("console", (m) => console.log("  " + m.text()));
page.on("pageerror", (e) => console.log("  PAGEERROR " + e));
await page.goto(url);
await page.waitForFunction(() => window.result !== null, null, { timeout: 1800000, polling: 1000 });
const r = await page.evaluate(() => window.result);
writeFileSync(out, JSON.stringify(r));
console.log("RESULT " + (r.error ? r.error : JSON.stringify(r.bench)));
await ctx.close();
