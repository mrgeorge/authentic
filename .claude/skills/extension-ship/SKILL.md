---
name: extension-ship
description: Approve a tested extension candidate and start its submission to the Chrome, Firefox and Edge stores. Only the maintainer starts this, by typing /extension-ship <version>.
disable-model-invocation: true
argument-hint: <version> [stores, e.g. firefox]
---

# Approving a candidate and submitting it to the stores

The maintainer typed this, which is their approval for the version named in the arguments: `$ARGUMENTS`. It covers
that version only. If no version was given, run `npm run release -- status` (in `extension/`) and ask which.

1. Check, with `npm run release -- status`, that the version is the newest open candidate (or an approved release
   being resubmitted to a store that failed). If a newer candidate exists, or the version was superseded, stop and
   say so.
2. Approve it and start the workflow:

   ```bash
   npm run release -- approve <version>                     # every store marked submit in store/stores.json
   npm run release -- approve <version> --stores firefox    # only the stores named, e.g. to retry one
   ```

   This makes the release GitHub's latest, records the approval in its notes, and starts "Extension stores".
3. Tell the maintainer the run is waiting for them: GitHub's Actions tab (or the email GitHub sends) has
   **Review deployments** for the `stores` environment. Nothing is uploaded until they approve it there. Give the
   workflow's URL that `approve` printed.
4. If they ask you to follow it, watch the run with `gh run watch` (in the background), then read the release's
   "Stores" section and report each store's line. A failed store: report its error; a missing secret or expired key
   is theirs to fix (`extension/RELEASING.md`, "Setup"). Retry only the failed store, and only when they ask.

Never approve the `stores` deployment yourself, enter or set store credentials, or upload to a store any other way.
