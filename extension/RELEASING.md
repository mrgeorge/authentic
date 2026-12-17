# Releasing the extension

> Written with Claude Code.

How a change to the extension reaches testers and then the stores. A **change** here is anything a user of the
extension would notice: what it labels, shows, asks for or does. Training, data, docs and internal refactors aren't
changes in this sense and need none of this.

| Stage | Where it shows | Who moves it on |
| --- | --- | --- |
| Pending | a line under "Pending next release" in [CHANGELOG.md](CHANGELOG.md) | lands with the change's pull request |
| Candidate | a GitHub pre-release, `extension-v<version>`, with a package for each browser | anyone asked to cut a release (`prepare`, `publish`) |
| Approved | the latest GitHub release | the maintainer (`approve`) |
| Submitted | each store's line in the release's notes | the "Extension stores" workflow, after the maintainer's approval on GitHub |
| Live | the store itself | the store's review |

`npm run release -- status` (in `extension/`) shows all of it: what is pending on `main`, each candidate and
release, and the version each store gives users today.

## Rules

- **One version, one build.** A version number names exactly one set of packages, built once from one tagged
  commit, and never rebuilt. A candidate that fails testing isn't fixed in place: the fix goes under "Pending next
  release" and the next candidate gets the next number. The skipped number stays on GitHub, marked superseded.
- **Versions are x.y.z integers.** Chrome, Firefox and Edge take only dot-separated integers, so a pre-release can't
  be called `0.3.21-rc.1`. Being a candidate is the GitHub release's pre-release flag instead, and approval
  promotes that same release, so the stores get the very files testers tried.
- **Feature pull requests don't bump the version.** They add their line under "Pending next release". Only
  `release prepare` changes `manifest.json`, `package.json`, `package-lock.json` and the changelog's headings
  (`test/build.test.ts` and `test/release.test.ts` check they agree).
- **Packages are built from a clean copy of the tagged commit**, never from a working folder, and kept in the main
  checkout's `extension/release/<version>/` as well as on the GitHub release.
- **Nothing reaches a store without the maintainer.** The store credentials live only in the `stores` environment on
  GitHub, which needs the maintainer's approval for each run.

## Recording a change

In the pull request that makes the change, add a line under `## Pending next release` at the top of
[CHANGELOG.md](CHANGELOG.md): what a user would notice, in their words, with the site in bold when it is about
one site (`- **GitHub.** ...`). Leave the version alone.

## Cutting a candidate

From `extension/`, with a clean working tree:

```bash
npm run release -- prepare
```

`prepare` takes `patch` (the default), `minor`, `major` or an explicit `x.y.z`. It makes a branch
`release/extension-<version>` from `origin/main`, bumps the version in the three files, and turns "Pending next
release" into `## <version> (<date>)`, leaving an empty "Pending next release" above it. If an earlier candidate was
never approved, its entry moves into the new one, so the stores' users see every change since the version they
have. Commit that, open a pull request, and merge it when CI passes.

Then, from any checkout of the repository:

```bash
npm run release -- publish 0.3.21
```

`publish` checks that `origin/main` is at that version and has its changelog entry, then:

1. checks out `origin/main` into a throwaway worktree and runs `npm ci` there;
2. builds the Chrome store package (weights inside), Firefox, Edge, Safari (when the padded wasm is there) and the
   Firefox source archive;
3. runs the smoke tests that need no GPU (`e2e/share-smoke.mjs` on the Chrome and Edge builds, `web-ext lint` on
   Firefox's) and checks every package's manifest says the version;
4. writes `SHA256SUMS.txt`, tags the commit `extension-v<version>`, and creates the GitHub pre-release
   "Extension <version> (candidate)" with the packages, the changelog entry and how to install each one;
5. marks any older open candidate superseded.

`--dry-run` does steps 1 to 3 in a scratch folder and posts nothing. The build needs the engine files
(`build.mjs`): `AUTHENTIC_TVMJS`, `AUTHENTIC_MLC_WASM`, `AUTHENTIC_MLC_WEIGHTS`, and `AUTHENTIC_MLC_WASM_PADDED` for
Safari. Unset, they default to the main checkout's `runs/mlc/tvmjs.bundle.js`, `runs/mlc/v1j/v1j-webgpu.wasm`,
`runs/mlc/v1j/q4` and `runs/mlc/v1j-pad/v1j-pad-webgpu.wasm`. The Chrome package is about 1.1 GB, under both the
Chrome Web Store's 2 GB limit and GitHub's 2 GiB limit per release file.

## Testing a candidate

Anyone can test a candidate from its release page: each browser's zip, with how to load it unpacked. A GPU test
(`node e2e/share-smoke.mjs <dist> --gpu`, README "Sharing it") on the maintainer's machine is worth doing before
approval, since CI and `publish` have no GPU.

If it fails, fix it on a branch as usual, with the fix's line under "Pending next release", then cut the next
candidate. `prepare` folds the failed candidate's entry into the new one and `publish` marks it superseded.

## Approving and submitting

When the maintainer is happy with a candidate:

```bash
npm run release -- approve 0.3.21
```

That makes the candidate GitHub's latest release, notes the approval in its "Stores" section, and starts the
"Extension stores" workflow (`.github/workflows/extension-stores.yml`) for each store marked `submit` in
[store/stores.json](store/stores.json). The workflow waits until the maintainer approves the `stores` deployment
in GitHub's Actions tab (GitHub emails a link). Then it downloads the release's files, checks them against
`SHA256SUMS.txt`, and runs `scripts/stores.mjs submit`:

- **Chrome Web Store** (API v2): uploads the package, waits for it to be processed, and submits it for review, to
  publish as soon as the review passes.
- **Firefox Add-ons**: `web-ext sign --channel listed` with the source archive, the notes for reviewers from
  [store/firefox/REVIEWER-NOTES.md](store/firefox/REVIEWER-NOTES.md) and the changelog entry as release notes. It
  returns once the version is submitted, without waiting for the review.
- **Microsoft Edge Add-ons** (API v1.1): uploads the package and submits it with the certification notes from
  [store/edge/listing.md](store/edge/listing.md). Off while the listing is on hold.

A store that already has the version, live or in review, is skipped. Each store's outcome is written into the
release's "Stores" section and the run's summary. To retry one store, run `approve` again with
`--stores firefox` (it leaves an approved release as it is). The reviews then take from hours to days; `status`
shows when each store's live version catches up.

To check the packages and credentials without uploading anything, run `npm run stores -- submit <version> --dir
<folder> --dry-run`.

## Setup (once)

The maintainer does these; none of the credentials belong in the repository or in chat.

**The `stores` environment.** On GitHub: Settings › Environments › New environment `stores`. Tick **Required
reviewers** and add yourself, and under **Deployment branches and tags** allow `main` only. The workflow refuses to
run if the environment has no required reviewer, since GitHub would otherwise create it unprotected. Add each
secret below to that environment (Environment secrets › Add secret, or `gh secret set <NAME> --env stores`, which
asks for the value).

**Chrome Web Store.** In Google Cloud, create a project and enable the Chrome Web Store API. Set up the OAuth
consent screen (External), and publish the app (unverified is fine for your own account): while it is in
"Testing", Google expires its refresh tokens after 7 days. Create an OAuth client of type Web application with
`https://developers.google.com/oauthplayground` as a redirect URI. In the OAuth Playground, under its settings, use
your own client, authorize the scope `https://www.googleapis.com/auth/chromewebstore`, and exchange the code for a
refresh token. Secrets: `CWS_CLIENT_ID`, `CWS_CLIENT_SECRET`, `CWS_REFRESH_TOKEN`, and `CWS_PUBLISHER_ID` from the
Developer Dashboard's settings. Google's guide: https://developer.chrome.com/docs/webstore/using-api.

**Firefox Add-ons.** Generate API credentials on addons.mozilla.org (Developer Hub › Tools › Manage API Keys).
Secrets: `AMO_JWT_ISSUER` and `AMO_JWT_SECRET`.

**Microsoft Edge Add-ons**, once the listing exists: in Partner Center, Microsoft Edge › Publish API › Create API
credentials. Secrets: `EDGE_CLIENT_ID`, `EDGE_API_KEY` (it expires; Partner Center shows when), and
`EDGE_PRODUCT_ID` from the extension's Overview page. In `store/stores.json`, set Edge's `crxId` and `url`, and
`submit` to `true`. Microsoft's guide: https://learn.microsoft.com/microsoft-edge/extensions/update/api/using-addons-api.

## Files

- `scripts/release.mjs`: `prepare`, `publish`, `approve`, `status`.
- `scripts/release-lib.mjs`: the changelog, version and notes rules, tested in `test/release.test.ts`.
- `scripts/stores.mjs`: `submit` and `live`, the stores' APIs.
- `store/stores.json`: each store's public ids and whether releases go to it.
- `.github/workflows/extension-stores.yml`: the submission, behind the `stores` environment.
- `.claude/skills/extension-*`: this process as Claude Code skills (see `AGENTS.md`).
