// @vitest-environment node
// The Firefox build (build.mjs, AUTHENTIC_BROWSER=firefox) with stand-in engine files: its manifest, and a package
// without weights that downloads them from the pinned commit. The Chrome store build beside it keeps its own.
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

beforeAll(() => {
  tmp = mkdtempSync(join(tmpdir(), "authentic-build-"));
  writeFileSync(join(tmp, "tvmjs.bundle.js"), "var tvmjs = {};\nconst requiredMaxStorageBuffersPerShaderStage = 10;\n");
  writeFileSync(join(tmp, "model.wasm"), "\0asm");
  mkdirSync(join(tmp, "weights"));
  writeFileSync(join(tmp, "weights", "tensor-cache.json"), '{"records":[]}');
  const engine = { AUTHENTIC_TVMJS: join(tmp, "tvmjs.bundle.js"), AUTHENTIC_MLC_WASM: join(tmp, "model.wasm") };
  // the Firefox build ignores AUTHENTIC_MLC_WEIGHTS, so a shell set up for both builds works for each
  build({ ...engine, AUTHENTIC_MLC_WEIGHTS: join(tmp, "weights"), AUTHENTIC_BROWSER: "firefox", AUTHENTIC_DIST: join(tmp, "firefox") });
  build({ ...engine, AUTHENTIC_MLC_WEIGHTS: join(tmp, "weights"), AUTHENTIC_FLAVOR: "share", AUTHENTIC_DIST: join(tmp, "share") });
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

  it("carries the engine but no weights, and loads them from the pinned commit", () => {
    const dir = join(tmp, "firefox");
    expect(existsSync(join(dir, "engine", "weights"))).toBe(false);
    expect(existsSync(join(dir, "engine", "model.wasm"))).toBe(true);
    expect(readFileSync(join(dir, "engine", "tvmjs.bundle.js"), "utf8")).toContain("Math.min(10, adapter.limits.maxStorageBuffersPerShaderStage)");
    const bg = readFileSync(join(dir, "background.js"), "utf8");
    expect(bg).toContain(pinned.commit);
    expect(bg).toContain("https://huggingface.co/");
    expect(bg).toContain(pinned.files["params_shard_0.bin"].sha256);
    expect(readFileSync(join(dir, "content.js"), "utf8")).toContain("Downloading model");
    const notice = readFileSync(join(dir, "NOTICE.md"), "utf8");
    expect(notice).not.toContain("engine/weights/");
    expect(notice).toContain(`https://huggingface.co/${pinned.repo} at commit ${pinned.commit}`);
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

// Both store builds run the in-browser engine only, under the store's name: no dev title, no local-server backend
// or its 127.0.0.1 access, and no dev-only controls in the popup.
describe.each(["share", "firefox"])("the %s store build", (flavor) => {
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
