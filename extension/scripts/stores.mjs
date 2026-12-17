// Submitting an approved release's packages to the extension stores, and reading what each store has live
// (RELEASING.md). The "Extension stores" workflow (.github/workflows/extension-stores.yml) runs `submit` with the
// stores' credentials once the maintainer approves its `stores` environment; `live` needs no credentials.
//
//   node scripts/stores.mjs submit <x.y.z> --dir <folder with the release's files> [--stores chrome,firefox,edge]
//                                    [--dry-run] [--record]
//   node scripts/stores.mjs live
//
// --dry-run checks the packages and which credentials are set, and uploads nothing. --record writes each store's
// outcome into the GitHub release's notes (needs gh and GH_TOKEN), and refuses a release that is still a candidate.
//
// The store ids are in store/stores.json. Credentials come from the environment:
//   Chrome Web Store (API v2)   CWS_PUBLISHER_ID, CWS_CLIENT_ID, CWS_CLIENT_SECRET, CWS_REFRESH_TOKEN
//   Firefox Add-ons (web-ext)   AMO_JWT_ISSUER, AMO_JWT_SECRET
//   Microsoft Edge (API v1.1)   EDGE_PRODUCT_ID, EDGE_CLIENT_ID, EDGE_API_KEY
// Every store reviews a submission before users get it; this only submits. Uploading the same version twice is
// refused by the stores, so a store that already has the version (live or in review) is skipped.
import { execFileSync } from "node:child_process";
import { appendFileSync, existsSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { changelogSection, chromeUpdateVersion, plainText, replaceStoresBlock, storesBlock, tagFor } from "./release-lib.mjs";

const ext = fileURLToPath(new URL("..", import.meta.url));
const read = (rel) => readFileSync(join(ext, rel), "utf8");
export const readStores = () => JSON.parse(read("store/stores.json"));
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));

const packageFor = {
  chrome: (v) => `authentic-${v}.zip`,
  firefox: (v) => `authentic-firefox-${v}.zip`,
  edge: (v) => `authentic-edge-${v}.zip`,
};
const CREDENTIALS = {
  chrome: ["CWS_PUBLISHER_ID", "CWS_CLIENT_ID", "CWS_CLIENT_SECRET", "CWS_REFRESH_TOKEN"],
  firefox: ["AMO_JWT_ISSUER", "AMO_JWT_SECRET"],
  edge: ["EDGE_PRODUCT_ID", "EDGE_CLIENT_ID", "EDGE_API_KEY"],
};

async function api(url, init = {}) {
  const res = await fetch(url, init);
  const text = await res.text();
  if (!res.ok) throw new Error(`${init.method ?? "GET"} ${url}: ${res.status} ${text.slice(0, 500)}`);
  return text ? JSON.parse(text) : {};
}

/** curl for uploads: it streams a 1 GB file without holding it in memory. Headers go through a file, not argv. */
function curl(url, { method = "POST", headers = {}, file, data }) {
  const tmp = mkdtempSync(join(tmpdir(), "authentic-curl-"));
  writeFileSync(join(tmp, "headers"), Object.entries(headers).map(([k, v]) => `${k}: ${v}`).join("\n") + "\n", { mode: 0o600 });
  const args = ["-sS", "--max-time", "3600", "-X", method, "-H", `@${join(tmp, "headers")}`, "-D", join(tmp, "response-headers"), "-o", join(tmp, "body"), "-w", "%{http_code}"];
  if (file) args.push("-T", file); // streamed from disk; -X keeps the method POST
  if (data !== undefined) args.push("--data-binary", data);
  const status = Number(execFileSync("curl", [...args, url], { encoding: "utf8" }));
  const body = existsSync(join(tmp, "body")) ? readFileSync(join(tmp, "body"), "utf8") : "";
  const location = readFileSync(join(tmp, "response-headers"), "utf8").match(/^location:\s*(\S+)/im)?.[1];
  if (status >= 400) throw new Error(`${method} ${url}: ${status} ${body.slice(0, 500)}`);
  return { status, body, location };
}

async function poll(what, check, { every = 10_000, limit = 30 * 60_000 } = {}) {
  for (const end = Date.now() + limit; Date.now() < end; await sleep(every)) {
    const done = await check();
    if (done) return done;
  }
  throw new Error(`${what}: still not done after ${limit / 60_000} minutes`);
}

// ------------------------------------------------------------------------------------------------- Chrome Web Store

async function submitChrome(version, zip, config) {
  const env = process.env;
  const { access_token } = await api("https://oauth2.googleapis.com/token", {
    method: "POST",
    body: new URLSearchParams({ client_id: env.CWS_CLIENT_ID, client_secret: env.CWS_CLIENT_SECRET, refresh_token: env.CWS_REFRESH_TOKEN, grant_type: "refresh_token" }),
  });
  const auth = { Authorization: `Bearer ${access_token}` };
  const item = `publishers/${env.CWS_PUBLISHER_ID}/items/${config.itemId}`;
  const base = `https://chromewebstore.googleapis.com/v2/${item}`;
  const fetchStatus = () => api(`${base}:fetchStatus`, { headers: auth });
  const versionsOf = (rev) => (rev?.distributionChannels ?? []).map((c) => c.crxVersion);

  const before = await fetchStatus();
  if (versionsOf(before.publishedItemRevisionStatus).includes(version)) return `already live (${version})`;
  if (versionsOf(before.submittedItemRevisionStatus).includes(version)) return `already submitted (${before.submittedItemRevisionStatus.state})`;

  const up = JSON.parse(curl(`https://chromewebstore.googleapis.com/upload/v2/${item}:upload`, { headers: auth, file: zip }).body);
  let state = up.uploadState;
  if (state === "IN_PROGRESS") {
    state = await poll("Chrome Web Store upload", async () => {
      const s = (await fetchStatus()).lastAsyncUploadState;
      return s && s !== "IN_PROGRESS" ? s : null;
    });
  }
  if (state !== "SUCCEEDED") throw new Error(`upload ${state}: ${JSON.stringify(up).slice(0, 500)}`);
  // DEFAULT_PUBLISH: published as soon as the review passes, at the deploy percentage set in the dashboard
  const published = await api(`${base}:publish`, {
    method: "POST",
    headers: { ...auth, "Content-Type": "application/json" },
    body: JSON.stringify({ publishType: "DEFAULT_PUBLISH" }),
  });
  return `submitted for review (${published.state ?? "no state returned"})`;
}

// -------------------------------------------------------------------------------------------------- Firefox Add-ons

async function submitFirefox(version, zip, config, dir) {
  if ((await liveFirefox(config)) === version) return `already live (${version})`;
  const source = join(dir, `authentic-firefox-${version}-source.zip`);
  if (!existsSync(source)) throw new Error(`no source archive ${source}`);
  const tmp = mkdtempSync(join(tmpdir(), "authentic-amo-"));
  const unpacked = join(tmp, "package");
  // web-ext signs a folder, so the package is unpacked; it zips the same files again
  execFileSync("unzip", ["-q", zip, "-d", unpacked]);
  const notes = read("store/firefox/REVIEWER-NOTES.md").split(/\n---\n/)[1].trim();
  const changes = changelogSection(read("CHANGELOG.md"), version) ?? "";
  const metadata = join(tmp, "amo-metadata.json");
  writeFileSync(
    metadata,
    JSON.stringify({
      version: {
        approval_notes: notes,
        release_notes: { "en-US": `${plainText(changes)}\n\nAll changes: https://github.com/mrgeorge/authentic/blob/main/extension/CHANGELOG.md` },
      },
    }),
  );
  // listed: the public listing; --approval-timeout 0 returns once it is submitted rather than waiting for review
  const args = ["web-ext", "sign", "--channel", "listed", "--source-dir", unpacked, "--artifacts-dir", join(tmp, "signed")];
  args.push("--upload-source-code", source, "--amo-metadata", metadata, "--approval-timeout", "0");
  execFileSync("npx", args, {
    cwd: ext,
    stdio: "inherit",
    env: { ...process.env, WEB_EXT_API_KEY: process.env.AMO_JWT_ISSUER, WEB_EXT_API_SECRET: process.env.AMO_JWT_SECRET },
  });
  return "submitted for review";
}

// ------------------------------------------------------------------------------------------- Microsoft Edge Add-ons

async function submitEdge(version, zip) {
  const env = process.env;
  const base = `https://api.addons.microsoftedge.microsoft.com/v1/products/${env.EDGE_PRODUCT_ID}`;
  const auth = { Authorization: `ApiKey ${env.EDGE_API_KEY}`, "X-ClientID": env.EDGE_CLIENT_ID };
  const operation = async (what, location, statusUrl) => {
    const id = location?.split("/").pop();
    if (!id) throw new Error(`${what}: no operation id in the reply`);
    const op = await poll(`Edge ${what}`, async () => {
      const r = await api(`${statusUrl}/${id}`, { headers: auth });
      return r.status && r.status !== "InProgress" ? r : null;
    });
    if (op.status !== "Succeeded") throw new Error(`${what} ${op.status}: ${op.message ?? ""} ${JSON.stringify(op.errors ?? [])}`);
    return op;
  };
  const up = curl(`${base}/submissions/draft/package`, { headers: { ...auth, "Content-Type": "application/zip" }, file: zip });
  await operation("upload", up.location, `${base}/submissions/draft/package/operations`);
  const notes = read("store/edge/listing.md").match(/## Notes for certification\n\n([\s\S]+?)\n\n## /)?.[1].replace(/^> ?/gm, "") ?? "";
  const pub = curl(`${base}/submissions`, { headers: { ...auth, "Content-Type": "application/json" }, data: JSON.stringify({ notes }) });
  await operation("publish", pub.location, `${base}/submissions/operations`);
  return `submitted for certification (${version})`;
}

// --------------------------------------------------------------------------------------------------- live versions

async function liveChrome(config) {
  const x = encodeURIComponent(`id=${config.itemId}&uc`);
  const res = await fetch(`https://clients2.google.com/service/update2/crx?response=updatecheck&acceptformat=crx3&prodversion=140.0&x=${x}`);
  return chromeUpdateVersion(await res.text()) ?? "unknown";
}

async function liveFirefox(config) {
  return (await api(`https://addons.mozilla.org/api/v5/addons/addon/${config.slug}/`)).current_version?.version ?? "unknown";
}

async function liveEdge(config) {
  if (!config.crxId) return "not listed";
  return (await api(`https://microsoftedge.microsoft.com/addons/getproductdetailsbycrxid/${config.crxId}`)).version ?? "unknown";
}

/** What each store gives users today, from public endpoints. */
export async function liveVersions() {
  const config = readStores();
  const get = { chrome: liveChrome, firefox: liveFirefox, edge: liveEdge };
  const out = {};
  for (const store of Object.keys(config)) out[store] = await get[store](config[store]).catch((e) => `unknown (${e.message.slice(0, 80)})`);
  return out;
}

// ---------------------------------------------------------------------------------------------------------- submit

export async function submit(version, { dir, stores, dryRun = false, record = false }) {
  const config = readStores();
  const chosen = stores.split(",").map((s) => s.trim()).filter(Boolean);
  for (const s of chosen) if (!config[s]) throw new Error(`unknown store ${s} (store/stores.json has ${Object.keys(config).join(", ")})`);
  const tag = tagFor(version);
  if (record) {
    const r = JSON.parse(execFileSync("gh", ["release", "view", tag, "--json", "isPrerelease"], { encoding: "utf8" }));
    if (r.isPrerelease) throw new Error(`${tag} is still a candidate: approve it first (npm run release -- approve ${version})`);
  }
  const results = [];
  for (const store of chosen) {
    const zip = join(dir, packageFor[store](version));
    let line;
    try {
      if (!existsSync(zip)) throw new Error(`no ${zip}`);
      const v = JSON.parse(execFileSync("unzip", ["-p", zip, "manifest.json"], { encoding: "utf8" })).version;
      if (v !== version) throw new Error(`${zip} is version ${v}`);
      const missing = CREDENTIALS[store].filter((k) => !process.env[k]);
      if (dryRun) line = `dry run: would submit ${packageFor[store](version)}${missing.length ? `; missing ${missing.join(", ")}` : ""}`;
      else {
        if (missing.length) throw new Error(`missing ${missing.join(", ")}`);
        const fn = { chrome: submitChrome, firefox: submitFirefox, edge: submitEdge }[store];
        line = await fn(version, zip, config[store], dir);
      }
      results.push({ store, ok: true, line });
    } catch (e) {
      results.push({ store, ok: false, line: `failed: ${e.message}` });
    }
    console.log(`${config[store].name}: ${results.at(-1).line}`);
  }

  const date = new Date().toISOString().slice(0, 10);
  const run = process.env.GITHUB_RUN_ID ? ` ([run](${process.env.GITHUB_SERVER_URL}/${process.env.GITHUB_REPOSITORY}/actions/runs/${process.env.GITHUB_RUN_ID}))` : "";
  const lines = results.map((r) => `- ${config[r.store].name}: ${r.line.split("\n")[0]}, ${date}${run}`);
  if (process.env.GITHUB_STEP_SUMMARY) appendFileSync(process.env.GITHUB_STEP_SUMMARY, `## Extension ${version}\n\n${lines.join("\n")}\n`);
  if (record && !dryRun) {
    const body = JSON.parse(execFileSync("gh", ["release", "view", tag, "--json", "body"], { encoding: "utf8" })).body;
    // a store's new line replaces its old one, so a retry leaves one line per store
    const names = results.map((r) => `- ${config[r.store].name}:`);
    const kept = storesBlock(body).split("\n").filter((l) => l && !names.some((n) => l.startsWith(n)));
    const file = join(mkdtempSync(join(tmpdir(), "authentic-notes-")), "NOTES.md");
    writeFileSync(file, replaceStoresBlock(body, [...kept, ...lines].join("\n")));
    execFileSync("gh", ["release", "edit", tag, "--notes-file", file], { stdio: "inherit" });
  }
  return results;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [cmd, version, ...rest] = process.argv.slice(2);
  const opt = (name) => (rest.includes(name) ? rest[rest.indexOf(name) + 1] : undefined);
  if (cmd === "live") for (const [s, v] of Object.entries(await liveVersions())) console.log(`${s.padEnd(8)} ${v}`);
  else if (cmd === "submit" && version) {
    const config = readStores();
    const stores = opt("--stores") ?? Object.keys(config).filter((s) => config[s].submit).join(",");
    const results = await submit(version, { dir: opt("--dir") ?? join(ext, "release", version), stores, dryRun: rest.includes("--dry-run"), record: rest.includes("--record") });
    if (results.some((r) => !r.ok)) process.exit(1);
  } else {
    console.error("usage: stores.mjs submit <x.y.z> --dir <folder> [--stores chrome,firefox,edge] [--dry-run] [--record] | live");
    process.exit(2);
  }
}
