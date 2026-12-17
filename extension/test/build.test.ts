// @vitest-environment node
// The Firefox, Edge and Safari builds (build.mjs, AUTHENTIC_BROWSER=firefox, edge or safari) with stand-in engine
// files: their manifests, and packages without weights that download them from the pinned commit. The Chrome store
// build beside them keeps its own.
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync, mkdirSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import pinned from "../src/engine/webgpu-weights.json";

const root = join(import.meta.dirname, "..");
let tmp: string;
const build = (env: Record<string, string>) =>
  execFileSync(process.execPath, ["build.mjs"], { cwd: root, env: { ...process.env, ...env }, encoding: "utf8", stdio: "pipe" });
const manifest = (dir: string) => JSON.parse(readFileSync(join(dir, "manifest.json"), "utf8"));
/** What a file can show: an HTML page's text outside comments and tags, a script's strings outside comment lines
 * (the bundles keep the source's comments, which do name browsers). */
const shown = (file: string, text: string) =>
  file.endsWith(".html")
    ? text.replace(/<!--[\s\S]*?-->/g, "").replace(/<[^>]*>/g, " ")
    : [...text.replace(/^\s*\/\/.*$/gm, "").matchAll(/"[^"\n]*"|`[^`]*`/g)].map((m) => m[0]).join("\n");

beforeAll(() => {
  tmp = mkdtempSync(join(tmpdir(), "authentic-build-"));
  writeFileSync(join(tmp, "tvmjs.bundle.js"), "var tvmjs = {};\nconst requiredMaxStorageBuffersPerShaderStage = 10;\n");
  writeFileSync(join(tmp, "model.wasm"), "\0asm");
  // a padded wasm names its pooling bias (tools/mlc/patch_heads.py), which the Safari build checks for
  writeFileSync(join(tmp, "model-pad.wasm"), "\0asm pool_bias");
  mkdirSync(join(tmp, "weights"));
  writeFileSync(join(tmp, "weights", "tensor-cache.json"), '{"records":[]}');
  const engine = { AUTHENTIC_TVMJS: join(tmp, "tvmjs.bundle.js"), AUTHENTIC_MLC_WASM: join(tmp, "model.wasm") };
  // the Firefox and Edge builds ignore AUTHENTIC_MLC_WEIGHTS, so a shell set up for every build works for each
  build({ ...engine, AUTHENTIC_MLC_WEIGHTS: join(tmp, "weights"), AUTHENTIC_BROWSER: "firefox", AUTHENTIC_DIST: join(tmp, "firefox") });
  build({ ...engine, AUTHENTIC_MLC_WEIGHTS: join(tmp, "weights"), AUTHENTIC_BROWSER: "edge", AUTHENTIC_DIST: join(tmp, "edge") });
  build({ ...engine, AUTHENTIC_MLC_WEIGHTS: join(tmp, "weights"), AUTHENTIC_FLAVOR: "share", AUTHENTIC_DIST: join(tmp, "share") });
  build({ ...engine, AUTHENTIC_MLC_WASM: join(tmp, "model-pad.wasm"), AUTHENTIC_BROWSER: "safari", AUTHENTIC_DIST: join(tmp, "safari") });
}, 60_000);

afterAll(() => rmSync(tmp, { recursive: true, force: true }));

describe("the Firefox build", () => {
  it("is a Manifest V2 add-on with unlimited storage for the downloaded weights", () => {
    const m = manifest(join(tmp, "firefox"));
    expect(m.manifest_version).toBe(2);
    expect(m.permissions).toEqual(["storage", "activeTab", "scripting", "unlimitedStorage"]);
    expect(m.optional_permissions).toEqual(["https://*/*", "http://*/*"]);
    expect(m.background).toEqual({ page: "background.html", persistent: true });
    expect(m.browser_specific_settings.gecko).toMatchObject({ id: "authentic@authentic.mattneligeorge.com", strict_min_version: "142.0" });
    expect(m.browser_specific_settings.gecko.data_collection_permissions).toEqual({ required: ["none"] });
    expect(m.content_security_policy).toBe("script-src 'self' 'wasm-unsafe-eval'; object-src 'self'");
    for (const k of ["host_permissions", "optional_host_permissions", "action", "minimum_chrome_version"]) expect(m[k]).toBeUndefined();
  });

  it("lowers tvmjs's storage-buffer request to what the GPU offers", () => {
    expect(readFileSync(join(tmp, "firefox", "engine", "tvmjs.bundle.js"), "utf8")).toContain("Math.min(10, adapter.limits.maxStorageBuffersPerShaderStage)");
  });

  it("rebuilds from its own adapted tvmjs, so a package can be rebuilt and compared", () => {
    const dir = join(tmp, "firefox");
    const again = join(tmp, "firefox-again");
    build({ AUTHENTIC_BROWSER: "firefox", AUTHENTIC_TVMJS: join(dir, "engine", "tvmjs.bundle.js"), AUTHENTIC_MLC_WASM: join(dir, "engine", "model.wasm"), AUTHENTIC_DIST: again });
    for (const f of ["engine/tvmjs.bundle.js", "background.js", "content.js", "popup.js", "options.js", "manifest.json", "NOTICE.md"]) {
      expect(readFileSync(join(again, f), "utf8")).toBe(readFileSync(join(dir, f), "utf8"));
    }
  });
});

describe("the Edge build", () => {
  it("is the Chrome store build's Manifest V3, with unlimited storage for the downloaded weights", () => {
    const dir = join(tmp, "edge");
    const m = manifest(dir);
    expect(m.manifest_version).toBe(3);
    expect(m.permissions).toEqual(["storage", "activeTab", "offscreen", "scripting", "unlimitedStorage"]);
    expect(m.optional_host_permissions).toEqual(["https://*/*", "http://*/*"]);
    expect(m.background).toEqual({ service_worker: "background.js" });
    expect(existsSync(join(dir, "offscreen.html"))).toBe(true);
    expect(m.browser_specific_settings).toBeUndefined();
    // Edge's tvmjs is Chrome's, unchanged
    expect(readFileSync(join(dir, "engine", "tvmjs.bundle.js"), "utf8")).toBe(readFileSync(join(tmp, "share", "engine", "tvmjs.bundle.js"), "utf8"));
  });

});

describe("the Safari build", () => {
  it("is the Firefox build's Manifest V2, without Firefox's settings", () => {
    const dir = join(tmp, "safari");
    const m = manifest(dir);
    expect(m.manifest_version).toBe(2);
    expect(m.permissions).toEqual(["storage", "activeTab", "scripting", "unlimitedStorage"]);
    expect(m.optional_permissions).toEqual(["https://*/*", "http://*/*"]);
    expect(m.background).toEqual({ page: "background.html", persistent: true });
    expect(m.browser_specific_settings).toEqual({ safari: { strict_min_version: "26.0" } });
    expect(existsSync(join(dir, "offscreen.html"))).toBe(false);
    // Safari offers the storage buffers tvmjs asks for, so its tvmjs is Chrome's, unchanged
    expect(readFileSync(join(dir, "engine", "tvmjs.bundle.js"), "utf8")).toBe(readFileSync(join(tmp, "share", "engine", "tvmjs.bundle.js"), "utf8"));
  });

  it("always pads, and refuses a wasm compiled without the pooling bias", () => {
    // __PAD__ folds to true as engineInfo's default (src/engine/score.ts), so pool_mask no longer decides
    const padded = /engineInfo\(m, pad = (true|!0)\)/;
    expect(readFileSync(join(tmp, "safari", "background.js"), "utf8")).toMatch(padded);
    expect(readFileSync(join(tmp, "firefox", "background.js"), "utf8")).not.toMatch(padded);
    expect(readFileSync(join(tmp, "firefox", "background.js"), "utf8")).toMatch(/engineInfo\(m, pad = (false|!1)\)/);
    const engine = { AUTHENTIC_TVMJS: join(tmp, "tvmjs.bundle.js"), AUTHENTIC_MLC_WASM: join(tmp, "model.wasm") };
    expect(() => build({ ...engine, AUTHENTIC_BROWSER: "safari", AUTHENTIC_DIST: join(tmp, "safari-unpadded") })).toThrow(/compiled with pool_mask/);
  });

  it("waits for the GPU after each model call, where the other builds don't", () => {
    // __SAFARI__ folds settle (src/engine/host.ts) to a wait in Safari, whose WebKit kills the GPU process over 3 s of
    // queued work, and to nothing elsewhere
    const waits = /settle = async \(\) => \{\s*await dev\.sync\(\);\s*\}/;
    expect(readFileSync(join(tmp, "safari", "background.js"), "utf8")).toMatch(waits);
    expect(readFileSync(join(tmp, "firefox", "background.js"), "utf8")).toMatch(/settle = async \(\) => \{\s*\}/);
    expect(readFileSync(join(tmp, "edge", "offscreen.js"), "utf8")).not.toMatch(waits);
    expect(readFileSync(join(tmp, "share", "offscreen.js"), "utf8")).not.toMatch(waits);
  });
});

// Firefox, Edge and Safari carry the engine but not the weights, which the offscreen document (Edge) or the background
// page (Firefox, Safari) downloads from the pinned commit on first use.
describe.each([
  ["firefox", "background.js"],
  ["edge", "offscreen.js"],
  ["safari", "background.js"],
])("the %s build", (flavor, engineHost) => {
  it("carries the engine but no weights, and loads them from the pinned commit", () => {
    const dir = join(tmp, flavor);
    expect(existsSync(join(dir, "engine", "weights"))).toBe(false);
    expect(existsSync(join(dir, "engine", "model.wasm"))).toBe(true);
    const host = readFileSync(join(dir, engineHost), "utf8");
    expect(host).toContain(pinned.commit);
    expect(host).toContain("https://huggingface.co/");
    expect(host).toContain(pinned.files["params_shard_0.bin"].sha256);
    expect(readFileSync(join(dir, "content.js"), "utf8")).toContain("Downloading model");
    const notice = readFileSync(join(dir, "NOTICE.md"), "utf8");
    expect(notice).not.toContain("engine/weights/");
    expect(notice).toContain(`https://huggingface.co/${pinned.repo} at commit ${pinned.commit}`);
  });
});

describe("the Chrome store build", () => {
  it("keeps its Manifest V3, its permissions and its built-in weights", () => {
    const dir = join(tmp, "share");
    const m = manifest(dir);
    expect(m.manifest_version).toBe(3);
    expect(m.permissions).toEqual(["storage", "activeTab", "offscreen", "scripting"]);
    expect(existsSync(join(dir, "engine", "weights", "tensor-cache.json"))).toBe(true);
    for (const f of ["background.js", "offscreen.js", "content.js"]) expect(readFileSync(join(dir, f), "utf8")).not.toContain("huggingface.co");
  });
});

// The store builds run the in-browser engine only, under the store's name: no dev title, no local-server backend
// or its 127.0.0.1 access, and no dev-only controls in the popup.
describe.each(["share", "firefox", "edge", "safari"])("the %s store build", (flavor) => {
  it("has the store name and no local-server code", () => {
    const dir = join(tmp, flavor);
    const m = manifest(dir);
    expect(m.name).toBe("Authentic: Detect AI Text");
    expect(JSON.stringify(m)).not.toContain("127.0.0.1");
    for (const f of readdirSync(dir).filter((f) => /\.(js|html)$/.test(f))) {
      const text = readFileSync(join(dir, f), "utf8");
      expect(text, f).not.toContain("127.0.0.1");
      expect(text, f).not.toContain("Local server");
      expect(text, f).not.toContain("<!-- dev");
    }
  });

  // One text for every browser: the manifest and the wording name none (Microsoft's certification also refuses a
  // ported extension that says Chrome), apart from the gpu pages a Linux user is pointed to
  it("names no browser", () => {
    const dir = join(tmp, flavor);
    // the Safari manifest's browser_specific_settings key is "safari", lower case
    expect(JSON.stringify(manifest(dir))).not.toMatch(/Chrome|Firefox|Edge|Safari/);
    for (const f of readdirSync(dir).filter((f) => /\.(js|html)$/.test(f))) {
      expect(shown(f, readFileSync(join(dir, f), "utf8")).replace("(edge://gpu in Edge)", ""), f).not.toMatch(/\b(Chrome|Firefox|Edge|Safari)\b/);
    }
  });
});

it("the version matches in manifest.json, package.json and package-lock.json", () => {
  const read = (f: string) => JSON.parse(readFileSync(join(root, f), "utf8"));
  const lock = read("package-lock.json");
  const version = read("manifest.json").version;
  expect([read("package.json").version, lock.version, lock.packages[""].version]).toEqual([version, version, version]);
});

// AMO's "Notes to reviewer" field keeps 3,000 characters and drops the rest. A browser may send each line break as
// two characters, so count them that way.
it("the reviewer notes fit in AMO's field", () => {
  const notes = readFileSync(join(root, "store/firefox/REVIEWER-NOTES.md"), "utf8");
  const pasted = notes.slice(notes.indexOf("\n---\n") + 5).trim();
  expect(pasted.replace(/\n/g, "\r\n").length).toBeLessThanOrEqual(3000);
});
