// Releasing the extension, step by step (RELEASING.md). Run from extension/ (`npm run release -- <step>`):
//
//   prepare [patch|minor|major|x.y.z]  on a new branch from origin/main, bump the version in manifest.json,
//                                      package.json and package-lock.json, and turn "Pending next release" into the
//                                      version's changelog entry. Commit it and merge it through a pull request.
//   publish <x.y.z> [--dry-run]        after that merge: build every browser's package from origin/main in a
//                                      throwaway worktree, check them, tag the commit extension-v<x.y.z>, and post
//                                      the packages as a GitHub pre-release (the candidate testers install).
//                                      --dry-run builds and checks them into a scratch folder and posts nothing;
//                                      --no-smoke skips the smoke tests (README, "Sharing it").
//   approve <x.y.z> [--stores a,b]     the maintainer's step: make the candidate the latest release and start the
//                                      "Extension stores" workflow, which waits for the maintainer to approve the
//                                      `stores` environment on GitHub before it uploads anything.
//   status                             what's pending, every candidate and release, and what each store has live.
//
// Builds need the engine files (build.mjs): AUTHENTIC_TVMJS, AUTHENTIC_MLC_WASM, AUTHENTIC_MLC_WEIGHTS, and
// AUTHENTIC_MLC_WASM_PADDED for Safari. Unset, they default to the main checkout's runs/mlc/ (DEFAULTS below).
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { createReadStream, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import {
  changelogSection,
  compareVersions,
  cutChangelog,
  nextVersion,
  PENDING,
  releaseNotes,
  replaceStoresBlock,
  storesBlock,
  tagFor,
  versionOfTag,
} from "./release-lib.mjs";
import { liveVersions, readStores } from "./stores.mjs";

const ext = fileURLToPath(new URL("..", import.meta.url));
const sh = (cmd, args, opts = {}) => execFileSync(cmd, args, { encoding: "utf8", stdio: ["ignore", "pipe", "inherit"], ...opts }).trim();
const run = (cmd, args, opts = {}) => execFileSync(cmd, args, { stdio: "inherit", ...opts });
const top = sh("git", ["rev-parse", "--show-toplevel"], { cwd: ext });
const git = (...args) => sh("git", args, { cwd: top });
const gh = (...args) => sh("gh", args, { cwd: top });
// The main checkout, whichever worktree this runs in: its runs/ has the engine files and its extension/release/ keeps
// every published version's packages, so they are in one place rather than in whichever worktree built them.
const mainRoot = dirname(sh("git", ["rev-parse", "--path-format=absolute", "--git-common-dir"], { cwd: ext }));
const DEFAULTS = {
  AUTHENTIC_TVMJS: "runs/mlc/tvmjs.bundle.js",
  AUTHENTIC_MLC_WASM: "runs/mlc/v1j/v1j-webgpu.wasm",
  AUTHENTIC_MLC_WEIGHTS: "runs/mlc/v1j/q4",
  AUTHENTIC_MLC_WASM_PADDED: "runs/mlc/v1j-pad/v1j-pad-webgpu.wasm",
};
const today = () => new Date().toISOString().slice(0, 10);
const fail = (msg) => {
  console.error(`release: ${msg}`);
  process.exit(1);
};

/** Every GitHub release of the extension, newest version first. */
function releases() {
  const list = JSON.parse(gh("release", "list", "--limit", "200", "--json", "tagName,name,isPrerelease,isLatest,publishedAt"));
  return list
    .map((r) => ({ ...r, version: versionOfTag(r.tagName) }))
    .filter((r) => r.version && /^\d+\.\d+\.\d+$/.test(r.version))
    .sort((a, b) => compareVersions(b.version, a.version));
}
const isSuperseded = (r) => /superseded/i.test(r.name);
const isReleased = (r) => !r.isPrerelease;
/** Candidates still waiting for a decision: pre-releases newer than the latest release, not superseded. */
function openCandidates(all = releases()) {
  const latest = all.find(isReleased)?.version ?? "0.0.0";
  return all.filter((r) => r.isPrerelease && !isSuperseded(r) && compareVersions(r.version, latest) > 0);
}

function clean() {
  const changed = git("status", "--porcelain");
  if (changed) fail(`commit or set aside these changes first:\n${changed}`);
}

function readJson(path) {
  return JSON.parse(readFileSync(path, "utf8"));
}

// ---------------------------------------------------------------------------------------------------------- prepare

function prepare(kind = "patch") {
  clean();
  git("fetch", "--quiet", "--tags", "origin", "main");
  const current = JSON.parse(git("show", "origin/main:extension/manifest.json")).version;
  const version = nextVersion(current, kind);
  if (git("ls-remote", "--tags", "origin", tagFor(version))) fail(`${tagFor(version)} already exists on GitHub`);
  // a candidate that was never approved is folded into this one, so its changes reach the stores' notes
  const fold = openCandidates().map((r) => r.version).filter((v) => compareVersions(v, version) < 0);
  const branch = `release/extension-${version}`;
  git("switch", "--quiet", "-c", branch, "origin/main");

  const changelog = join(ext, "CHANGELOG.md");
  writeFileSync(changelog, cutChangelog(readFileSync(changelog, "utf8"), version, today(), fold));
  const manifest = join(ext, "manifest.json");
  writeFileSync(manifest, JSON.stringify({ ...readJson(manifest), version }, null, 2) + "\n");
  // package.json and package-lock.json; no tag or commit, and nothing reinstalled
  run("npm", ["version", version, "--no-git-tag-version", "--allow-same-version"], { cwd: ext, stdio: ["ignore", "ignore", "inherit"] });

  console.log(`\nOn ${branch}: ${current} → ${version}${fold.length ? `, folding in the unreleased candidate(s) ${fold.join(", ")}` : ""}.`);
  console.log("Changed: extension/manifest.json, package.json, package-lock.json, CHANGELOG.md. The entry:\n");
  console.log(changelogSection(readFileSync(changelog, "utf8"), version));
  console.log(`\nNext: commit, open a pull request to main, merge it once CI passes, then \`npm run release -- publish ${version}\`.`);
}

// ---------------------------------------------------------------------------------------------------------- publish

function engineInputs() {
  const inputs = {};
  for (const [k, rel] of Object.entries(DEFAULTS)) {
    const path = process.env[k] ? resolve(process.env[k]) : join(mainRoot, rel);
    if (existsSync(path)) inputs[k] = path;
    else if (k !== "AUTHENTIC_MLC_WASM_PADDED") fail(`${k}: ${path} doesn't exist (set ${k} to the file)`);
    else console.warn(`No padded wasm at ${path}: the release will have no Safari build (set AUTHENTIC_MLC_WASM_PADDED).`);
  }
  return inputs;
}

const sha256 = (path) =>
  new Promise((ok, no) => {
    const h = createHash("sha256");
    createReadStream(path).on("data", (d) => h.update(d)).on("end", () => ok(h.digest("hex"))).on("error", no);
  });

async function publish(version, { smoke = true, dryRun = false } = {}) {
  if (!version) fail("which version? publish <x.y.z>");
  const tag = tagFor(version);
  git("fetch", "--quiet", "--tags", "origin", "main");
  const commit = git("rev-parse", "origin/main");
  const manifestVersion = JSON.parse(git("show", `${commit}:extension/manifest.json`)).version;
  if (manifestVersion !== version) fail(`origin/main is at version ${manifestVersion}, not ${version}: merge the release pull request first`);
  const changes = changelogSection(git("show", `${commit}:extension/CHANGELOG.md`), version);
  if (!changes) fail(`CHANGELOG.md on origin/main has no entry for ${version}`);
  if (git("ls-remote", "--tags", "origin", tag)) fail(`${tag} already exists on GitHub`);
  if (releases().some((r) => r.version === version)) fail(`a GitHub release for ${version} already exists`);
  const inputs = engineInputs();

  // a dry run builds and checks everything into a scratch folder, and tags and posts nothing
  const out = dryRun ? mkdtempSync(join(tmpdir(), `authentic-release-${version}-dry-`)) : join(mainRoot, "extension", "release", version);
  if (existsSync(out) && readdirSync(out).length) fail(`${out} isn't empty: remove it to build ${version} again`);
  mkdirSync(out, { recursive: true });

  // Build from a clean copy of the commit, never from a working folder: what's tagged is what's built.
  const wt = mkdtempSync(join(tmpdir(), `authentic-release-${version}-`));
  git("worktree", "add", "--quiet", "--detach", wt, commit);
  try {
    const dir = join(wt, "extension");
    run("npm", ["ci", "--no-audit", "--no-fund"], { cwd: dir });
    const env = { ...process.env, AUTHENTIC_TVMJS: inputs.AUTHENTIC_TVMJS, AUTHENTIC_MLC_WASM: inputs.AUTHENTIC_MLC_WASM };
    const build = (extra) => run("node", ["build.mjs", "--zip"], { cwd: dir, env: { ...env, ...extra } });
    build({ AUTHENTIC_FLAVOR: "share", AUTHENTIC_MLC_WEIGHTS: inputs.AUTHENTIC_MLC_WEIGHTS });
    build({ AUTHENTIC_BROWSER: "firefox" });
    build({ AUTHENTIC_BROWSER: "edge" });
    if (inputs.AUTHENTIC_MLC_WASM_PADDED) build({ AUTHENTIC_BROWSER: "safari", AUTHENTIC_MLC_WASM: inputs.AUTHENTIC_MLC_WASM_PADDED });
    run("node", ["scripts/source-archive.mjs"], { cwd: dir });
    if (smoke) {
      // no GPU needed: permissions, popup, and the message when WebGPU is missing (README, "Sharing it")
      run("node", ["e2e/share-smoke.mjs", "dist-share"], { cwd: dir });
      run("node", ["e2e/share-smoke.mjs", "dist-edge"], { cwd: dir });
      run("npx", ["web-ext", "lint", "-s", "dist-firefox"], { cwd: dir });
    }
    for (const f of readdirSync(join(dir, "release"))) renameSync(join(dir, "release", f), join(out, f));
  } finally {
    git("worktree", "remove", "--force", wt);
  }

  const assets = readdirSync(out).filter((f) => f.endsWith(".zip")).sort();
  for (const f of assets.filter((f) => !f.endsWith("-source.zip"))) {
    const v = JSON.parse(sh("unzip", ["-p", join(out, f), "manifest.json"])).version;
    if (v !== version) fail(`${f} says version ${v}`);
  }
  const sums = [];
  for (const f of assets) sums.push(`${await sha256(join(out, f))}  ${f}`);
  writeFileSync(join(out, "SHA256SUMS.txt"), sums.join("\n") + "\n");
  const repo = gh("repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner");
  const notes = join(out, "NOTES.md");
  writeFileSync(notes, releaseNotes({ version, changes, commit, repo, assets }));
  for (const f of assets) console.log(`${f}: ${(statSync(join(out, f)).size / 1e6).toFixed(1)} MB`);
  if (dryRun) return console.log(`\nDry run: built and checked ${version} in ${out}; nothing tagged or posted.`);

  git("tag", "-a", tag, commit, "-m", `Extension ${version}`);
  git("push", "--quiet", "origin", tag);
  const files = [...assets, "SHA256SUMS.txt"].map((f) => join(out, f));
  run("gh", ["release", "create", tag, "--verify-tag", "--prerelease", "--title", `Extension ${version} (candidate)`, "--notes-file", notes, ...files], { cwd: top });

  for (const old of openCandidates().filter((r) => compareVersions(r.version, version) < 0)) supersede(old, version);
  console.log(`\nCandidate ${version} is up: https://github.com/${repo}/releases/tag/${tag}`);
  console.log(`Its packages are also in ${out}.`);
}

function supersede(r, by) {
  const body = JSON.parse(gh("release", "view", r.tagName, "--json", "body")).body;
  const notes = replaceStoresBlock(body, `Superseded by ${by} before approval: never submitted to a store. Its changes are in ${by}.`);
  const file = join(mkdtempSync(join(tmpdir(), "authentic-notes-")), "NOTES.md");
  writeFileSync(file, notes);
  gh("release", "edit", r.tagName, "--title", `Extension ${r.version} (superseded by ${by})`, "--notes-file", file);
  console.log(`Marked ${r.version} superseded by ${by}.`);
}

// ---------------------------------------------------------------------------------------------------------- approve

function approve(version, { stores } = {}) {
  if (!version) fail("which version? approve <x.y.z>");
  const all = releases();
  const r = all.find((r) => r.version === version);
  if (!r) fail(`no GitHub release for ${version}: publish it first`);
  if (isSuperseded(r)) fail(`${version} was superseded; approve the newer candidate`);
  if (all[0].version !== version) fail(`${all[0].version} is newer than ${version}; approve that one`);
  const config = readStores();
  const chosen = stores ?? Object.keys(config).filter((s) => config[s].submit).join(",");
  const body = JSON.parse(gh("release", "view", r.tagName, "--json", "body")).body;
  const file = join(mkdtempSync(join(tmpdir(), "authentic-notes-")), "NOTES.md");
  if (r.isPrerelease) {
    writeFileSync(file, replaceStoresBlock(body, `Approved ${today()}. Submitting to: ${chosen}.`));
    gh("release", "edit", r.tagName, "--prerelease=false", "--latest", "--title", `Extension ${version}`, "--notes-file", file);
    console.log(`${version} is now the latest release.`);
  } else console.log(`${version} was already approved; submitting again to: ${chosen}.\nSo far:\n${storesBlock(body)}`);
  gh("workflow", "run", "extension-stores.yml", "--ref", "main", "-f", `version=${version}`, "-f", `stores=${chosen}`);
  const repo = gh("repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner");
  console.log(`Started "Extension stores" for ${chosen}. It waits for the maintainer to approve the \`stores\` environment:`);
  console.log(`https://github.com/${repo}/actions/workflows/extension-stores.yml`);
}

// ----------------------------------------------------------------------------------------------------------- status

async function status() {
  git("fetch", "--quiet", "--tags", "origin", "main");
  const pending = changelogSection(git("show", "origin/main:extension/CHANGELOG.md"), PENDING) ?? "";
  const items = pending.split("\n").filter((l) => l.startsWith("- ")).length;
  console.log(`origin/main: version ${JSON.parse(git("show", "origin/main:extension/manifest.json")).version}, ${items} change(s) under "${PENDING}"`);
  console.log("\nGitHub releases:");
  const all = releases();
  if (!all.length) console.log("  none yet");
  for (const r of all.slice(0, 8)) {
    const state = isSuperseded(r) ? "superseded" : r.isPrerelease ? "candidate" : r.isLatest ? "released (latest)" : "released";
    const stores = storesBlock(JSON.parse(gh("release", "view", r.tagName, "--json", "body")).body).replace(/\n/g, "\n      ");
    console.log(`  ${r.version.padEnd(8)} ${state.padEnd(18)} ${r.publishedAt.slice(0, 10)}\n      ${stores}`);
  }
  console.log("\nLive in the stores:");
  for (const [store, v] of Object.entries(await liveVersions())) console.log(`  ${store.padEnd(8)} ${v}`);
}

// ------------------------------------------------------------------------------------------------------------- main

const [step, arg, ...rest] = process.argv.slice(2);
const flag = (name) => {
  const i = rest.indexOf(name);
  return i < 0 ? undefined : rest[i + 1];
};
if (step === "prepare") prepare(arg);
else if (step === "publish") await publish(arg, { smoke: !rest.includes("--no-smoke"), dryRun: rest.includes("--dry-run") });
else if (step === "approve") approve(arg, { stores: flag("--stores") });
else if (step === "status") await status();
else fail("usage: release.mjs prepare [patch|minor|major|x.y.z] | publish <x.y.z> [--no-smoke] [--dry-run] | approve <x.y.z> [--stores chrome,firefox] | status");
