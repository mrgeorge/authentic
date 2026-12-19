# Example viewer

> Written with Claude Code.

A local page for flipping through texts from our datasets and seeing how each run labels them against the ground
truth: the document badge, P(AI) and involvement, and the token head's spans, for several runs side by side.
It is for sanity checks, for finding failure modes, and for keeping notes on particular examples.

```bash
uv run python -m authentic.viewer                       # http://127.0.0.1:8790, runs v1-f and v1-j
uv run python -m authentic.viewer --runs v1-f v1-j v1-k --port 8790
```

It binds to 127.0.0.1 only. It reads `data/` and `runs/` from this checkout, or from the main checkout when
started in a git worktree that doesn't have them (`--root` overrides). It writes only under `runs/viewer/`
(scores it computed, token output, notes), which is local-only like the rest of `runs/`.

## Choosing examples

- **Set:** `val` and `train` (ours), `ext-val` and `ext-train` (external), every test set in `data/eval/`, and
  `test-splice` (the held-out test splices and their human sources).
- **Filters:** label, workflow, kind, generator, words (the calibration buckets: <75, 75–99, 100–149, 150–249,
  250+), slice (test sets' truncations), and search on the id or text.
- **Outcome**, at each run's badge: false positive (a human text badged AI or mixed), false negative (an AI text
  badged human), unsure, under 75 words, unscored, or correct; for any of the chosen runs, all of them, or one.
- **Runs disagree:** the chosen runs give different badges (AI, human or unclear).
- **Has spans of:** only examples with that run's token output.
- **Note:** examples with any note, or a given tag.
- **Order:** data order, shuffled, P(AI) high to low or low to high, or the P(AI) gap between two runs.

Then Prev and Next (← → or k j), Random (r), or jump to an id or `#position`. The URL keeps the set, runs,
filters and example, so a view can be bookmarked.

## What each example shows

- **Truth:** the label, workflow, generator, kind and length, and the true AI spans where the data has them:
  - human texts: none;
  - brief, notes, short and other fully generated texts: the whole text, AI-generated;
  - splices: the words the diff against the human source doesn't keep (`editspans.splice_labels`);
  - polished drafts: the words the diff rewrote (`editspans.word_labels`), AI-assisted. Training runs the same
    diff on normalized text; here it runs on the text as shown, so a word at an edge can differ;
  - AITDNA: its character-level authorship (words that are mostly the model's).

  The human source of a polish or splice is shown under the texts.
- **Each run:**
  - the badge the server would give, in the extension's colors: the run's calibrated bands from
    `runs/models/<run>/calibration.json` where it has them, else its 1%-FPR threshold (stored in
    `authentic.server.thresholds`, or computed from its scores on the val humans);
  - P(AI) (temperature-scaled under bands, with the raw score), involvement, the length bucket and its edges, and
    whether the badge is right;
  - the token head's output: the server's spans (voted by sentence, then short runs folded), as the extension highlights them, or (Heat, h) each
    word shaded by P(not human), unsmoothed.
- **Split** shows the truth and every run side by side. **Single** (s) shows one text, and 1–9 switch overlays.
- **Note:** a free-text note and tags per example, saved when you leave the box, in `runs/viewer/notes.json`.

## Where scores come from

Doc scores, per set and run, later sources winning:

1. `runs/scores/<set>/authentic-<run>.parquet`: the first 512 tokens;
2. `runs/check-<run>/mlx-win.parquet`: v1-j's window scores for the longer val texts, from the browser check;
3. `runs/scores/<set>/authentic-<run>-win.parquet`: the max over 512-token windows, as the server scores;
4. external validation: the run's training-time predictions at its selected step (2,000 rows, no involvement);
5. `runs/viewer/scores/<set>/<run>.parquet`: what the viewer scored (max over windows).

Token output comes from `runs/viewer/spans/<set>/<run>.pkl`, or from the span evaluation's caches in
`runs/spans/` (val splices and polished drafts, test splices, AITDNA). All of these are re-read when they change,
so new scores and a new `calibration.json` show up without a restart. Each lane says which file its scores came
from.

## Scoring what's missing

- **One example:** "Score with <run>" on its lane. It runs on a queue inside the viewer, a few examples at a
  time (at most 50 per request).
- **Many:** "Score filtered…" starts a separate process for the filtered examples, or from a terminal:

  ```bash
  uv run python -m authentic.viewer.scoring --set val --runs v1-f v1-j               # all that's missing
  uv run python -m authentic.viewer.scoring --set linkedin --runs v1-j --where "slice != '50'"
  uv run python -m authentic.viewer.scoring --set train --runs v1-j --what spans --limit 500
  ```

It only scores what no cache has: doc scores where there are none, and token output. It shares the GPU:
- both ways wait while a training or scoring job runs (`authentic.model.train`, `authentic.eval`,
  `post_scores`, `check-engine.mjs`);
- they take turns through `runs/viewer/gpu.lock`;
- `--alongside check-engine.mjs` lets the bulk command start while a browser check runs. Both get slower, and the
  browser's timings mean nothing while it runs;
- the bulk command waits under its own name, then re-runs itself as `python -m authentic.eval.viewer_scores`, so
  other jobs' GPU checks, which look for `authentic.eval`, see it while it scores.

The viewer's own queue doesn't show up in those checks, which is why it's kept to a few examples. Progress shows
at the top right of the page. Bulk jobs log to `runs/viewer/jobs/`.

## Limits

- `ext-val` has doc scores for the 2,000-row subsample only, on the first 512 tokens; `train` and `ext-train`
  have none until scored here.
- v1-j's val doc scores are first-512-token scores, with the window maximum for the 1,150 longer texts. That's
  the server's aggregation for every text.
- `wild_2026` labels are Pangram's, not ground truth, so its "errors" are disagreements with Pangram.
