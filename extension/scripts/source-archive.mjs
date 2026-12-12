// The source archive addons.mozilla.org asks for with the Firefox package, since the package's code is bundled by
// esbuild: the whole repository at the current commit (git archive), as release/authentic-firefox-<version>-source.zip.
// It refuses to run with uncommitted changes to tracked files, which the archive would leave out, so the archive is
// always the source of a build made from the same checkout. store/firefox/REVIEWER-NOTES.md says how to build from it.
//   npm run source
import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync, rmSync, statSync } from "node:fs";
import { fileURLToPath } from "node:url";

const git = (...args) => execFileSync("git", args, { encoding: "utf8" }).trim();
// the version the add-on package is named with (build.mjs)
const { version } = JSON.parse(readFileSync(new URL("../manifest.json", import.meta.url), "utf8"));
const changed = git("status", "--porcelain", "--untracked-files=no");
if (changed) throw new Error(`commit or stash these first; the archive holds only committed files:\n${changed}`);
const commit = git("rev-parse", "HEAD");
const release = fileURLToPath(new URL("../release/", import.meta.url));
mkdirSync(release, { recursive: true });
const zip = `${release}authentic-firefox-${version}-source.zip`;
rmSync(zip, { force: true });
const top = git("rev-parse", "--show-toplevel");
execFileSync("git", ["archive", "--format=zip", `--prefix=authentic-${version}/`, "-o", zip, "HEAD"], { cwd: top });
console.log(`${zip}: ${(statSync(zip).size / 1e6).toFixed(1)} MB, commit ${commit}`);
