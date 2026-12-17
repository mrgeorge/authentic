// Bundle the extension into dist/ (load dist/ as the unpacked extension).
//
// The in-browser engine needs three things from the MLC build (tools/mlc/README.md), none of them committed:
//   AUTHENTIC_TVMJS        tvmjs.bundle.js (tvm/web/dist/)
//   AUTHENTIC_MLC_WASM     the model library compiled for WebGPU (.wasm)
//   AUTHENTIC_MLC_WEIGHTS  optional: the converted weights folder, built in as engine/weights/ (hard-linked when
//                          possible, so rebuilding is quick). Without it, set a weights URL in the popup.
// Without the first two the extension still builds; the "in this browser" backend then reports it is missing.
// AUTHENTIC_DIST builds into another folder than dist/ (to keep two builds side by side, as tools/mlc/check_v1j.sh does).
//
// AUTHENTIC_FLAVOR=share makes the build to give to other people (README, "Sharing it"), into dist-share/ by default:
// the in-browser engine only, with all three engine inputs required and the weights built in; no local-server code
// and no 127.0.0.1 permission; the content script on the adapted sites only (src/shared/sites.json), other sites
// granted one at a time from the popup; the store name, icons and notices. --zip also packs it as
// release/authentic-<version>.zip, the file to upload to the Chrome Web Store or send to testers.
//
// AUTHENTIC_BROWSER=firefox makes the same build for Firefox, into dist-firefox/ by default (README, "Firefox"): a
// Manifest V2 add-on whose persistent background page runs the in-browser engine itself, since Firefox has no
// offscreen documents (src/background/engine-inline.ts). Its code calls the promise-based `browser` namespace
// wherever the source says `chrome`. It is always the share flavor, in-browser only, as the Chrome store build is,
// except that it carries no weights: Mozilla's store takes packages of at most 200 MB, so the first load downloads
// them from Hugging Face, pinned and checked (src/engine/weights.ts). It needs AUTHENTIC_TVMJS and AUTHENTIC_MLC_WASM
// only, and ignores AUTHENTIC_MLC_WEIGHTS. --zip packs it as release/authentic-firefox-<version>.zip, the file to
// upload to addons.mozilla.org; `npm run source` packs the source archive that goes with it.
//
// AUTHENTIC_BROWSER=edge makes the build for Microsoft Edge, into dist-edge/ by default (README, "Microsoft Edge"):
// the Chrome store build (Manifest V3, the engine in an offscreen document), but like Firefox's without weights,
// downloading them on first use. Edge Add-ons publishes no package limit, but its upload page is
// reported to fail above about 35 MB, far below the 1.1 GB of weights. It needs AUTHENTIC_TVMJS and
// AUTHENTIC_MLC_WASM only. --zip packs it as release/authentic-edge-<version>.zip, the file to upload to Edge Add-ons.
//
// AUTHENTIC_BROWSER=safari makes an experimental build for Safari 26 and later, into dist-safari/ by default (README,
// "Safari"): the Firefox build's Manifest V2 shape, with the engine in a persistent background page and the weights
// downloaded on first use, but always padded. Safari's WebKit kills an extension page over 4 GB, and only fixed
// window lengths keep the engine's GPU memory flat there (src/engine/pad.ts), so AUTHENTIC_MLC_WASM must be a wasm
// compiled with the pooling bias (tools/mlc/README.md, "Fixed window lengths"), and the build checks that it is.
// Other builds pad only when the downloaded authentic-model.json says so, which the published one doesn't, since
// padding costs Chrome about 20%. Safari ships an extension inside a macOS app: the folder is the input to Xcode's
// safari-web-extension-converter, or to Safari's Settings > Developer > Add Temporary Extension for testing.
import { execFileSync } from "node:child_process";
import { build, context } from "esbuild";
import { cpSync, existsSync, linkSync, mkdirSync, readdirSync, readFileSync, realpathSync, rmSync, statSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

const watch = process.argv.includes("--watch");
const browser = process.env.AUTHENTIC_BROWSER || "chrome";
if (!["chrome", "firefox", "edge", "safari"].includes(browser)) throw new Error(`unknown AUTHENTIC_BROWSER ${browser}`);
const firefox = browser === "firefox";
const edge = browser === "edge";
const safari = browser === "safari";
// Firefox and Safari: Manifest V2, the engine in a persistent background page, the `browser` namespace
const mv2 = firefox || safari;
// Firefox, Edge and Safari download the weights on first use instead of carrying them (src/engine/weights.ts)
const download = firefox || edge || safari;
// Safari always pads its windows to fixed lengths (src/engine/pad.ts), whatever authentic-model.json says
const pad = safari;
const BROWSER_NAME = { chrome: "Chrome", firefox: "Firefox", edge: "Microsoft Edge", safari: "Safari" }[browser];
if (process.env.AUTHENTIC_FLAVOR && process.env.AUTHENTIC_FLAVOR !== "share") throw new Error(`unknown AUTHENTIC_FLAVOR ${process.env.AUTHENTIC_FLAVOR}`);
// Firefox, Edge and Safari get only the in-browser engine, like the Chrome store build: no local-server option
const share = process.env.AUTHENTIC_FLAVOR === "share" || browser !== "chrome";
const dist = process.env.AUTHENTIC_DIST || (browser !== "chrome" ? `dist-${browser}` : share ? "dist-share" : "dist");
const { AUTHENTIC_TVMJS: tvmjs, AUTHENTIC_MLC_WASM: wasm } = process.env;
const weights = download ? undefined : process.env.AUTHENTIC_MLC_WEIGHTS;
if (download && process.env.AUTHENTIC_MLC_WEIGHTS) console.log(`AUTHENTIC_MLC_WEIGHTS ignored: the ${BROWSER_NAME} build downloads its weights`);
if (share) {
  const missing = Object.entries({ AUTHENTIC_TVMJS: tvmjs, AUTHENTIC_MLC_WASM: wasm, ...(download ? {} : { AUTHENTIC_MLC_WEIGHTS: weights }) })
    .filter(([, v]) => !v)
    .map(([k]) => k);
  if (missing.length) throw new Error(`the ${browser === "chrome" ? "share" : BROWSER_NAME} build needs the engine built in: set ${missing.join(", ")}`);
}
rmSync(dist, { recursive: true, force: true });
mkdirSync(`${dist}/engine`, { recursive: true });
for (const f of ["src/popup/popup.html", "src/popup/popup.css", "src/options/options.html", "src/options/options.css", "src/shared/controls.css"]) {
  cpSync(f, `${dist}/${f.split("/").pop()}`);
}
if (mv2) cpSync("src/background/background.html", `${dist}/background.html`);
else cpSync("src/offscreen/offscreen.html", `${dist}/offscreen.html`);
cpSync("icons", `${dist}/icons`, { recursive: true });
const manifest = JSON.parse(readFileSync("manifest.json", "utf8"));
if (share) {
  const sites = JSON.parse(readFileSync("src/shared/sites.json", "utf8")).sites.flatMap((s) => [s.site, ...(s.also ?? [])]);
  Object.assign(manifest, {
    name: "Authentic: Detect AI Text",
    short_name: "Authentic",
    // one description for every store: it names no browser
    description: "Labels posts and docs that read as AI-written. The model runs on your GPU, in your browser; text never leaves it.",
    // unlimitedStorage: downloaded weights (1.1 GB in the Cache API) are kept, not evicted when space runs low
    permissions: ["storage", "activeTab", "offscreen", "scripting", ...(download ? ["unlimitedStorage"] : [])],
    optional_host_permissions: ["https://*/*", "http://*/*"],
  });
  delete manifest.host_permissions;
  manifest.content_scripts[0].matches = sites.map((s) => `https://*.${s}/*`);
  for (const f of ["store/NOTICE.md", "store/LICENSE-Apache-2.0.txt"]) cpSync(f, `${dist}/${f.split("/").pop()}`);
  if (download) {
    // a package without engine/weights/: its notice says where the weights come from instead
    const built = "(`engine/weights/`, `engine/model.wasm`)";
    const notice = readFileSync("store/NOTICE.md", "utf8");
    if (!notice.includes(built)) throw new Error(`store/NOTICE.md: no "${built}" to adapt for ${BROWSER_NAME}`);
    const { repo, commit } = JSON.parse(readFileSync("src/engine/webgpu-weights.json", "utf8"));
    writeFileSync(`${dist}/NOTICE.md`, notice.replace(built, `(\`engine/model.wasm\`, and the weights it downloads on first use from https://huggingface.co/${repo} at commit ${commit})`));
  }
  const popup = readFileSync("src/popup/popup.html", "utf8").replace(/ *<!-- dev\b[\s\S]*?<!-- \/dev -->\n/g, "");
  if (popup.includes("<!-- dev")) throw new Error("popup.html: unmatched <!-- dev --> marker");
  writeFileSync(`${dist}/popup.html`, popup);
}
if (mv2) toManifestV2(manifest);
if (firefox) forGecko(manifest);
if (safari) manifest.browser_specific_settings = { safari: { strict_min_version: "26.0" } }; // WebGPU from Safari 26
writeFileSync(`${dist}/manifest.json`, JSON.stringify(manifest, null, 2) + "\n");

/**
 * tvmjs asks every GPU for 10 storage buffers per shader stage, and gives up if the adapter offers fewer. Firefox on
 * Macs offers 9. Of the model's kernels, only four KV-cache attention kernels bind 10 (prefill over cached pages,
 * tree attention). tvmjs creates those only when first called, and the engine never calls them: each window is a
 * fresh sequence with no cached prefix, so prefill takes the 9-buffer ragged kernel. So in Firefox, ask for what
 * the adapter has, up to 10. Were a 10-buffer kernel ever called, it would fail with a WebGPU error, not mis-score.
 * Checked against Chrome on the fixtures by e2e/firefox-engine.mjs (README, "Firefox").
 */
function forFirefox(js) {
  const asked = "const requiredMaxStorageBuffersPerShaderStage = 10;";
  const adapted = "const requiredMaxStorageBuffersPerShaderStage = Math.min(10, adapter.limits.maxStorageBuffersPerShaderStage);";
  // a copy already adapted (from a Firefox package, to rebuild it and compare) stays as it is
  if (js.includes(adapted) && !js.includes(asked)) return js;
  if (!js.includes(asked)) throw new Error(`AUTHENTIC_TVMJS: no "${asked}" to adapt for Firefox (a newer tvmjs?)`);
  return js.replace(asked, adapted);
}

/** The Chrome manifest as a Manifest V2 one, for Firefox and Safari. V2, because only V2 lets the background page stay
 * loaded, and the engine in it holds the model in GPU memory (a V3 background page is unloaded when idle). */
function toManifestV2(m) {
  m.manifest_version = 2;
  m.permissions = [...m.permissions.filter((p) => p !== "offscreen"), ...(m.host_permissions ?? [])];
  delete m.host_permissions;
  // V2 asks for optional sites in optional_permissions
  m.optional_permissions = m.optional_host_permissions;
  delete m.optional_host_permissions;
  m.content_security_policy = m.content_security_policy.extension_pages;
  m.background = { page: "background.html", persistent: true };
  m.browser_action = m.action;
  delete m.action;
  delete m.minimum_chrome_version;
}

function forGecko(m) {
  // WebGPU is on by default in Firefox 141 on Windows and 145 on Apple Silicon Macs; 142, since Firefox for Android
  // takes data_collection_permissions from 142 (web-ext lint warns otherwise), though the add-on is desktop only
  // and no data leaves the browser (the model runs in it; the weights' download sends nothing of the user's), so
  // there is nothing to declare
  m.browser_specific_settings = {
    gecko: {
      id: "authentic@authentic.mattneligeorge.com",
      strict_min_version: "142.0",
      data_collection_permissions: { required: ["none"] },
    },
  };
}

// Real files, never links: a build must keep working when the inputs it was made from go away (scratch folders get
// cleaned). realpathSync follows a link to its file; weights are hard-linked where possible, which keeps their data.
const engine = { tvmjs: false, wasm: false, weights: false };
if (tvmjs && firefox) writeFileSync(`${dist}/engine/tvmjs.bundle.js`, forFirefox(readFileSync(realpathSync(tvmjs), "utf8"))), (engine.tvmjs = true);
else if (tvmjs) cpSync(realpathSync(tvmjs), `${dist}/engine/tvmjs.bundle.js`), (engine.tvmjs = true);
else writeFileSync(`${dist}/engine/tvmjs.bundle.js`, 'console.error("built without AUTHENTIC_TVMJS");\n');
if (wasm && pad && !readFileSync(realpathSync(wasm)).includes("pool_bias")) {
  // a wasm without the pooling bias would be called with an argument it doesn't take
  throw new Error(`AUTHENTIC_MLC_WASM: the ${BROWSER_NAME} build pads its windows, so it needs a wasm compiled with pool_mask (tools/mlc/README.md)`);
}
if (wasm) cpSync(realpathSync(wasm), `${dist}/engine/model.wasm`), (engine.wasm = true);
if (weights) {
  mkdirSync(`${dist}/engine/weights`);
  for (const f of readdirSync(weights)) {
    const src = realpathSync(join(weights, f));
    if (!statSync(src).isFile()) continue;
    try {
      linkSync(src, `${dist}/engine/weights/${f}`);
    } catch {
      cpSync(src, `${dist}/engine/weights/${f}`);
    }
  }
  engine.weights = existsSync(`${dist}/engine/weights/tensor-cache.json`);
}
console.log(
  `in-browser engine: ${Object.entries(engine).map(([k, v]) => `${k} ${v ? "yes" : download && k === "weights" ? "downloaded on first use" : "no"}`).join(", ")}`,
);

/** In the Firefox and Safari builds, the engine runs in the background page instead of an offscreen document. */
const engineInline = {
  name: "engine-inline",
  setup(b) {
    b.onResolve({ filter: /^\.\/engine-offscreen$/ }, (a) => ({ path: resolve(a.resolveDir, "engine-inline.ts") }));
  },
};

const options = {
  entryPoints: {
    content: "src/content/main.ts",
    background: "src/background/main.ts",
    popup: "src/popup/popup.ts",
    options: "src/options/options.ts",
    ...(mv2 ? {} : { offscreen: "src/offscreen/main.ts" }),
  },
  bundle: true,
  outdir: dist,
  format: "iife",
  target: firefox ? "firefox141" : safari ? "safari26" : "chrome120",
  sourcemap: "inline",
  logLevel: "info",
  define: {
    __SHARE__: String(share),
    __FIREFOX__: String(firefox),
    __DOWNLOAD__: String(download),
    __PAD__: String(pad),
    __SAFARI__: String(safari),
    ...(mv2 ? { chrome: "browser" } : {}),
  },
  plugins: mv2 ? [engineInline] : [],
  // the share build folds the dev-only branches away (no server code ships), keeping names readable for review
  ...(share ? { minifySyntax: true, sourcemap: false } : {}),
};

if (watch) {
  const ctx = await context(options);
  await ctx.watch();
} else {
  await build(options);
  if (process.argv.includes("--zip")) {
    mkdirSync("release", { recursive: true });
    const zip = resolve(`release/authentic-${browser === "chrome" ? "" : `${browser}-`}${manifest.version}.zip`);
    rmSync(zip, { force: true });
    // the 4-bit weight shards barely compress, so they are stored as they are
    execFileSync("zip", ["-r", "-q", "-X", "-n", ".bin", zip, "."], { cwd: dist });
    const size = statSync(zip).size;
    if (download) {
      console.log(`${zip}: ${(size / 1e6).toFixed(1)} MB`);
      // addons.mozilla.org refuses larger uploads; Edge Add-ons' upload page is reported to fail above about 35 MB
      if (firefox && size > 200e6) throw new Error(`${zip} is over addons.mozilla.org's 200 MB limit`);
      if (edge && size > 35e6) console.warn(`${zip} is over the 35 MB that Edge Add-ons' upload page is reported to take`);
    } else console.log(`${zip}: ${(size / 1e9).toFixed(2)} GB`);
  }
}
