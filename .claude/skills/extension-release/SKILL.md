---
name: extension-release
description: Cut and post a new version of the Authentic browser extension as a GitHub pre-release with a zip for each browser, or report what is pending, released and live in the stores. Use when asked to release, cut, build, package or bump the extension, make a new version or zip for testers or another machine, or asked which version the stores have. Never uploads to a store.
---

# Releasing the extension: a candidate for testers

Follow `extension/RELEASING.md`; this is the checklist. Run commands from `extension/` in this checkout. The
scripts work from `origin/main`, so it doesn't matter which worktree you are in, but the working tree must be clean.

## 0. Look first

```bash
npm run release -- status
```

Report what it shows: version on `main`, the pending lines, open candidates, store versions. If "Pending next
release" is empty and no candidate is open, there is nothing to release: say so and stop. If a pending change is
on a branch that hasn't merged, it isn't in the release; say which.

## 1. Prepare

```bash
npm run release -- prepare            # or minor, major, x.y.z if the maintainer asked for one
```

It switches to a new branch `release/extension-<version>` from `origin/main` and edits four files. Read the new
changelog entry it prints: tidy wording if needed (no new claims), then commit with the message
`Release extension <version>` and the attribution lines, push, and open a pull request titled the same, whose body
is the changelog entry. Wait for CI and merge it (squash) when it passes: the maintainer asking for a release
covers merging this pull request.

## 2. Publish the candidate

Once the pull request has merged:

```bash
npm run release -- publish <version>
```

It takes several minutes (the Chrome package is 1.1 GB, and uploading it to GitHub takes a while): run it in the
background with its output in a log file. It builds from a clean worktree of `origin/main`, runs the smoke tests,
tags `extension-v<version>`, and creates the GitHub pre-release with every package. If it fails before tagging, fix
the cause and run it again. If it fails after tagging, read the error before doing anything: never delete or move a
tag or release that testers may already have.

## 3. Report

Tell the maintainer:
- the release page URL and the version;
- the local folder with the packages (`<main checkout>/extension/release/<version>/`) and the Chrome zip's path;
- what changed (the entry), and any older candidate it superseded;
- that it is a candidate, not in any store: when they've tested it, they approve it with `/extension-ship
  <version>` or by asking in chat.

A GPU check is worth offering: `node e2e/share-smoke.mjs <dist-share folder> --gpu` loads the real model.

## Never

- Bump the version or build a zip outside these steps, or hand out a zip from a working folder as a version.
- Reuse a version number, rebuild a published version, or re-post its files. A broken candidate is fixed by a new
  candidate (`prepare` again), which folds the old one's entry in and marks it superseded.
- Run `release approve`, `stores.mjs submit` without `--dry-run`, or upload to a store. That is the maintainer's
  step (`extension-ship`).
