// The release process's pure parts (scripts/release-lib.mjs, RELEASING.md), and the changelog rules it relies on.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import {
  changelogSection,
  chromeUpdateVersion,
  compareVersions,
  cutChangelog,
  joinChangelog,
  latestChangelogVersion,
  nextVersion,
  PENDING,
  plainText,
  releaseNotes,
  replaceStoresBlock,
  splitChangelog,
  storesBlock,
  unwrap,
} from "../scripts/release-lib.mjs";

const root = join(import.meta.dirname, "..");
const read = (f: string) => readFileSync(join(root, f), "utf8");

const LOG = `# Extension changelog

> Written with Claude Code.

Preamble.

## Pending next release

- **New.** A thing.

## 0.3.21 (2026-12-16)

- A candidate's change.

## 0.3.20 (2026-12-15)

- Old.
`;

describe("versions", () => {
  it("bumps patch, minor and major, and takes an explicit greater version", () => {
    expect(nextVersion("0.3.20")).toBe("0.3.21");
    expect(nextVersion("0.3.20", "minor")).toBe("0.4.0");
    expect(nextVersion("0.3.20", "major")).toBe("1.0.0");
    expect(nextVersion("0.3.20", "0.3.25")).toBe("0.3.25");
  });

  it("refuses a version that isn't greater, or isn't x.y.z (stores take integers only)", () => {
    expect(() => nextVersion("0.3.20", "0.3.20")).toThrow();
    expect(() => nextVersion("0.3.20", "0.3.21-rc.1")).toThrow();
    expect(compareVersions("0.3.9", "0.3.10")).toBeLessThan(0);
  });
});

describe("changelog", () => {
  it("splits and joins without changing the file", () => {
    const real = read("CHANGELOG.md");
    expect(joinChangelog(splitChangelog(real))).toBe(real);
  });

  it("turns Pending next release into the version's entry, leaving Pending empty above it", () => {
    const out = cutChangelog(LOG, "0.3.22", "2026-12-17");
    expect(changelogSection(out, PENDING)).toBe("");
    expect(changelogSection(out, "0.3.22")).toBe("- **New.** A thing.");
    expect(splitChangelog(out).sections.map((s: { title: string }) => s.title)).toEqual([PENDING, "0.3.22 (2026-12-17)", "0.3.21 (2026-12-16)", "0.3.20 (2026-12-15)"]);
    expect(out.split("\n").slice(0, 5).join("\n")).toBe(LOG.split("\n").slice(0, 5).join("\n"));
  });

  it("folds an unreleased candidate into the new entry", () => {
    const out = cutChangelog(LOG, "0.3.22", "2026-12-17", ["0.3.21"]);
    expect(changelogSection(out, "0.3.21")).toBeNull();
    expect(changelogSection(out, "0.3.22")).toBe(
      "- **New.** A thing.\n\n- A candidate's change.\n\nIncludes the test build 0.3.21, which wasn't released to the stores.",
    );
  });

  it("refuses to cut with nothing pending, or a version it already has", () => {
    const empty = cutChangelog(LOG, "0.3.22", "2026-12-17");
    expect(() => cutChangelog(empty, "0.3.23", "2026-12-18")).toThrow(/nothing to release/);
    expect(() => cutChangelog(LOG, "0.3.21", "2026-12-17")).toThrow(/already has/);
  });

  it("starts with Pending next release, then the version in manifest.json", () => {
    const real = read("CHANGELOG.md");
    expect(splitChangelog(real).sections[0].title).toBe(PENDING);
    expect(latestChangelogVersion(real)).toBe(JSON.parse(read("manifest.json")).version);
  });
});

describe("release notes", () => {
  const assets = ["authentic-0.3.22.zip", "authentic-firefox-0.3.22.zip", "authentic-firefox-0.3.22-source.zip"];
  const notes = releaseNotes({ version: "0.3.22", changes: "- A thing.", commit: "0123456789abcdef", repo: "o/r", assets });

  it("lists how to try each built package, and only those", () => {
    expect(notes).toContain("https://github.com/o/r/releases/download/extension-v0.3.22/authentic-0.3.22.zip");
    expect(notes).toContain("about:debugging");
    expect(notes).not.toContain("authentic-edge-0.3.22.zip");
    expect(notes).toContain("- A thing.");
  });

  it("keeps the store status in a block that can be rewritten", () => {
    expect(storesBlock(notes)).toMatch(/^A candidate: not submitted/);
    const approved = replaceStoresBlock(notes, "Approved 2026-12-17.");
    expect(storesBlock(approved)).toBe("Approved 2026-12-17.");
    expect(approved.replace("Approved 2026-12-17.", "")).toBe(notes.replace(storesBlock(notes), ""));
    expect(storesBlock(replaceStoresBlock("No block.", "x"))).toBe("x");
  });

  it("joins the changelog's wrapped lines, keeping items and paragraphs apart", () => {
    const md = "- **A.** One\n  two.\n- B.\n\nA paragraph\nwrapped.\n\n1. First\n   cont.";
    expect(unwrap(md)).toBe("- **A.** One two.\n- B.\n\nA paragraph wrapped.\n\n1. First cont.");
  });

  it("reads plain text for addons.mozilla.org", () => {
    expect(plainText("- **GitHub.** Badges in `code` and [a link](https://x).")).toBe("- GitHub. Badges in code and a link.");
  });
});

it("reads the version from the Chrome Web Store's update check", () => {
  const xml = `<gupdate><app appid="x" status="ok"><updatecheck codebase="https://x/CPG_0_3_18_0.crx" fp="1" status="ok" version="0.3.18"/></app></gupdate>`;
  expect(chromeUpdateVersion(xml)).toBe("0.3.18");
  expect(chromeUpdateVersion(`<updatecheck codebase="https://x/CPG_0_3_19_0.crx"/>`)).toBe("0.3.19");
});

it("names every store the release can submit to in store/stores.json", () => {
  const stores = JSON.parse(read("store/stores.json"));
  expect(Object.keys(stores).sort()).toEqual(["chrome", "edge", "firefox"]);
  for (const s of Object.values<{ submit: boolean; url: string | null }>(stores)) if (s.submit) expect(s.url).toMatch(/^https:/);
});
