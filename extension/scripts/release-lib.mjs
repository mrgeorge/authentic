// The pure parts of releasing the extension (RELEASING.md): reading and rewriting CHANGELOG.md, version numbers, and
// the GitHub release's notes. scripts/release.mjs and scripts/stores.mjs do the git, build and network work around
// them; test/release.test.ts checks these.

export const PENDING = "Pending next release";
export const tagFor = (version) => `extension-v${version}`;
export const versionOfTag = (tag) => (tag.startsWith("extension-v") ? tag.slice("extension-v".length) : null);

/** Stores take one to four dot-separated integers, so no "-rc.1": a candidate's pre-release status is on GitHub. */
export function parseVersion(v) {
  if (!/^\d+\.\d+\.\d+$/.test(v)) throw new Error(`not a version: ${v} (want x.y.z)`);
  return v.split(".").map(Number);
}

export function compareVersions(a, b) {
  const [x, y] = [parseVersion(a), parseVersion(b)];
  for (let i = 0; i < 3; i++) if (x[i] !== y[i]) return x[i] - y[i];
  return 0;
}

/** The next version: "patch", "minor", "major", or an explicit x.y.z that must be greater than the current one. */
export function nextVersion(current, kind = "patch") {
  const [major, minor, patch] = parseVersion(current);
  const next = { patch: `${major}.${minor}.${patch + 1}`, minor: `${major}.${minor + 1}.0`, major: `${major + 1}.0.0` }[kind] ?? kind;
  if (compareVersions(next, current) <= 0) throw new Error(`${next} isn't greater than the current version ${current}`);
  return next;
}

/** The changelog as its head (title and preamble) and its "## " sections, in order. */
export function splitChangelog(text) {
  const lines = text.split("\n");
  const starts = lines.flatMap((l, i) => (l.startsWith("## ") ? [i] : []));
  const head = lines.slice(0, starts[0] ?? lines.length).join("\n");
  const sections = starts.map((s, k) => ({
    title: lines[s].slice(3).trim(),
    body: lines.slice(s + 1, starts[k + 1] ?? lines.length).join("\n").trim(),
  }));
  return { head, sections };
}

export function joinChangelog({ head, sections }) {
  return [head.trimEnd(), ...sections.map((s) => `## ${s.title}${s.body ? `\n\n${s.body}` : ""}`)].join("\n\n") + "\n";
}

const isVersionSection = (title, version) => title === version || title.startsWith(`${version} (`);

/** The body of a version's section ("## 0.3.21 (2026-12-16)"), or of "Pending next release". */
export function changelogSection(text, version) {
  const s = splitChangelog(text).sections.find((s) => (version === PENDING ? s.title === PENDING : isVersionSection(s.title, version)));
  return s?.body ?? null;
}

/** The version of the newest released section, the first after "Pending next release". */
export function latestChangelogVersion(text) {
  const s = splitChangelog(text).sections.find((s) => s.title !== PENDING);
  return s?.title.match(/^(\d+\.\d+\.\d+)/)?.[1] ?? null;
}

/**
 * Turn "Pending next release" into the version's section and leave an empty "Pending next release" above it.
 * `fold` lists candidates that were never released (superseded on GitHub): their sections move into this one, so a
 * store user going from the last released version sees every change in one entry.
 */
export function cutChangelog(text, version, date, fold = []) {
  const doc = splitChangelog(text);
  const pending = doc.sections.find((s) => s.title === PENDING);
  if (!pending) throw new Error(`CHANGELOG.md has no "## ${PENDING}" section`);
  if (doc.sections.some((s) => isVersionSection(s.title, version))) throw new Error(`CHANGELOG.md already has a section for ${version}`);
  const folded = fold.map((v) => {
    const s = doc.sections.find((s) => isVersionSection(s.title, v));
    if (!s) throw new Error(`CHANGELOG.md has no section for the unreleased candidate ${v}`);
    return s;
  });
  if (!pending.body && !folded.length) throw new Error(`"${PENDING}" is empty: there is nothing to release`);
  const note = folded.length
    ? `${folded.length > 1 ? "Includes test builds" : "Includes the test build"} ${listOf(fold)}, which ${folded.length > 1 ? "weren't" : "wasn't"} released to the stores.`
    : "";
  const body = [pending.body, ...folded.map((s) => s.body), note].filter(Boolean).join("\n\n");
  const sections = doc.sections.filter((s) => !folded.includes(s));
  const i = sections.indexOf(pending);
  sections.splice(i, 1, { title: PENDING, body: "" }, { title: `${version} (${date})`, body });
  return joinChangelog({ head: doc.head, sections });
}

const listOf = (xs) => (xs.length < 2 ? xs.join("") : `${xs.slice(0, -1).join(", ")} and ${xs.at(-1)}`);

// The release notes keep a block between these markers for the store submissions, rewritten as a candidate is
// approved and submitted (scripts/stores.mjs).
export const STORES_START = "<!-- stores -->";
export const STORES_END = "<!-- /stores -->";

export function replaceStoresBlock(notes, content) {
  const block = `${STORES_START}\n${content.trim()}\n${STORES_END}`;
  const a = notes.indexOf(STORES_START);
  const b = notes.indexOf(STORES_END);
  if (a < 0 || b < a) return `${notes.trimEnd()}\n\n## Stores\n\n${block}\n`;
  return notes.slice(0, a) + block + notes.slice(b + STORES_END.length);
}

export function storesBlock(notes) {
  const a = notes.indexOf(STORES_START);
  const b = notes.indexOf(STORES_END);
  return a < 0 || b < a ? "" : notes.slice(a + STORES_START.length, b).trim();
}

/** The GitHub release's notes for a candidate: the changelog entry, how to try each build, and the store status. */
export function releaseNotes({ version, changes, commit, repo, assets }) {
  const has = (name) => assets.includes(name);
  const url = (name) => `https://github.com/${repo}/releases/download/${tagFor(version)}/${name}`;
  const row = (browser, name, how) => (has(name) ? [`- **${browser}:** [\`${name}\`](${url(name)}). ${how}`] : []);
  return [
    `Extension ${version}, built from ${commit.slice(0, 7)} ([CHANGELOG](https://github.com/${repo}/blob/${commit}/extension/CHANGELOG.md)).`,
    "",
    "## Changes",
    "",
    unwrap(changes.trim()),
    "",
    "## Try it",
    "",
    "Each zip is the package that goes to that browser's store. To test one before it's there:",
    "",
    ...row(
      "Chrome",
      `authentic-${version}.zip`,
      "About 1.1 GB, with the weights inside. Unzip it, turn on Developer mode at `chrome://extensions`, and choose **Load unpacked**.",
    ),
    ...row(
      "Firefox",
      `authentic-firefox-${version}.zip`,
      "Downloads the weights on first use. At `about:debugging#/runtime/this-firefox`, choose **Load Temporary Add-on…** and pick the zip. It stays until Firefox quits.",
    ),
    ...row(
      "Microsoft Edge",
      `authentic-edge-${version}.zip`,
      "Downloads the weights on first use. Unzip it, turn on Developer mode at `edge://extensions`, and choose **Load unpacked**.",
    ),
    ...row(
      "Safari (experimental)",
      `authentic-safari-${version}.zip`,
      "Unzip it; in Safari's Settings › Developer, choose **Add Temporary Extension…** and pick the folder.",
    ),
    "",
    "A GPU with WebGPU is needed (`extension/README.md`). `SHA256SUMS.txt` has each file's checksum. The Firefox source " +
      `archive (\`authentic-firefox-${version}-source.zip\`) is the repository at this commit, for Mozilla's review.`,
    "",
    "## Stores",
    "",
    STORES_START,
    "A candidate: not submitted to any store. If it holds up in testing, the maintainer approves it (`extension/RELEASING.md`).",
    STORES_END,
    "",
  ].join("\n");
}

/**
 * Join the changelog's wrapped lines (it wraps at about 120 characters) into one line per paragraph or list item:
 * GitHub's release page and addons.mozilla.org both show a single line break as a break.
 */
export function unwrap(md) {
  return md
    .split(/\n{2,}/)
    .map((block) =>
      block
        .split("\n")
        .reduce((lines, l) => (lines.length && !/^\s*([-*]|\d+\.|#)\s/.test(l) ? [...lines.slice(0, -1), `${lines.at(-1)} ${l.trim()}`] : [...lines, l]), [])
        .join("\n"),
    )
    .join("\n\n");
}

/** Markdown to the plain text addons.mozilla.org shows as release notes. */
export function plainText(md) {
  return unwrap(md)
    .replace(/\*\*(.+?)\*\*/g, "$1")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .trim();
}

/** The version in a Chrome Web Store update check's reply (the public endpoint Chrome polls for updates). */
export function chromeUpdateVersion(xml) {
  return xml.match(/<updatecheck[^>]*\sversion="([^"]+)"/)?.[1] ?? xml.match(/_(\d+)_(\d+)_(\d+)(?:_\d+)?\.crx/)?.slice(1, 4).join(".") ?? null;
}
