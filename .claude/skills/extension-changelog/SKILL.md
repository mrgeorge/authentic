---
name: extension-changelog
description: Record a user-visible extension change under "Pending next release" in extension/CHANGELOG.md. Use whenever a change to the browser extension (extension/src, manifest.json, build.mjs, src/shared/sites.json, the engine, store builds) alters what a user sees or what the extension does, before committing it or opening its pull request. Not for docs, tests, training or refactors with no visible effect.
---

# Recording an extension change

The release process (`extension/RELEASING.md`) builds each version's notes from `extension/CHANGELOG.md`, so every
user-visible change needs its line there, in the same pull request as the change.

1. Decide whether it is a change in this sense: would someone using the extension notice it (a label, badge,
   wording, setting, site, permission, speed, a fix)? If not, stop: no changelog line.
2. Add one bullet under `## Pending next release` at the top of `extension/CHANGELOG.md`, after the
   lines already there. Write what the user notices, in plain words, wrapped at about 120 characters with two-space
   continuation indents. Start with the site in bold when it is about one site: `- **GitHub.** ...`. Match the
   existing entries' style.
3. If an existing pending line already describes this behavior (an earlier part of the same work), edit that line
   instead of adding a second one.
4. Do not change the version in `manifest.json`, `package.json` or `package-lock.json`, and do not add a version
   heading. Only `npm run release -- prepare` does that (the `extension-release` skill).
5. Commit the changelog line with the change.

If the maintainer wants testers to have the change now, that is a release: use the `extension-release` skill.
