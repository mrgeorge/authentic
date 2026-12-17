# Working on Authentic

Guidance for AI coding agents (and people) working in this repository. `CLAUDE.md` imports this file.

Authentic is a 2B-parameter AI-text detector (Qwen3.5-2B-Base, LoRA and three heads) and a browser extension for
Chrome, Firefox and Microsoft Edge that runs it on the user's GPU with WebGPU. This repository holds the deployable code and its
docs: the Python package that builds data, trains, calibrates and evaluates the model, the local `/score` server,
the example viewer, the MLC compile tools and the extension. Experiment logs, ablation queues and paper drafts are
not kept here.

## Layout

```
src/authentic/data/       training pool, generations, splits, gates, canonical text (docs/data.md)
src/authentic/model/      the detector, training (MLX), calibration (docs/reproducing.md)
src/authentic/eval/       test sets, scoring, metrics, reports
src/authentic/detectors/  our runs and the open baselines behind one interface
src/authentic/server/     the local /score server (stub and real backends)
src/authentic/viewer/     the example viewer (docs/viewer.md)
extension/                the browser extension in TypeScript, with its in-browser engine (extension/README.md)
tools/mlc/                compiling a run with MLC-LLM for WebGPU and Metal, and checking it (tools/mlc/README.md)
tests/                    Python tests
docs/                     model card, data recipe, reproducing guide, viewer guide, architecture figure
```

`data/` and `runs/` hold datasets, weights and scores. They are gitignored and may be symlinks to another checkout.
Never commit anything from them, or any weights (`*.safetensors`, `*.bin`, `*.wasm`), or generated score files.

## Commands

```bash
uv sync                                 # Python env (Apple silicon: MLX needs it)
make test                               # uv run pytest -q
make lint                               # ruff check and ruff format --check
make format                             # ruff format
cd extension && npm ci                  # Node 22+
cd extension && npm run typecheck && npm test
cd extension && npm run e2e             # builds, then headless Chromium against a stub server (npx playwright install chromium once)
```

CI (`.github/workflows/ci.yml`) runs all of these on Linux for every pull request and push to `main`. It installs
the `ci` dependency group instead of `dev` (`uv sync --no-default-groups --group ci`), which adds mlx's CPU backend
and torch's CPU-only build. Tests must pass there: without a GPU, without `data/` or `runs/`, and without network
access to Hugging Face. Mark anything that needs those so it skips cleanly.

Before you say a change is done, run the checks for what you touched and report the results as they are.

## Constraints

- **Hardware.** Training, scoring and the real server use MLX on Apple silicon. The GPU runs one model at a time:
  `authentic.server --backend v1` refuses to start while training or scoring runs, so don't start GPU jobs in
  parallel.
- **Long jobs.** Run training, scoring and data generation in the background, with their output in a log file.
  Generation is cached and resumable, and training writes checkpoints, so a job stopped by sleep can be resumed
  rather than restarted. Don't poll with `sleep` loops. macOS has no `timeout` command.
- **Numbers.** Every accuracy figure in the docs comes from the evaluation code (`authentic.eval.*`). Don't
  write a number you haven't produced or found in a results file, and keep the framing that a label is a signal
  to read more closely, not proof.
- **Licenses.** The code is Apache 2.0. The weights are CC BY-NC-SA 4.0 because of their training data. Datasets
  are never redistributed. Check the license of any new data source or baseline before adding it (`docs/data.md`).

## Things that must stay in step

- `extension/src/shared/types.ts` mirrors `src/authentic/server/schema.py`.
- The extension's engine (`extension/src/engine/`) reimplements the canonicalizer, tokenizer, windows and span
  rules from the Python side. After changing canon-2/canon-3, the span rules or the tokenizer, regenerate the parity
  fixtures with `uv run python extension/scripts/make_parity.py` (and `make_surprisal_parity.py` for the
  surprisal channel), and check that `npm test` passes.
- Calibration (`calibration.json`, `calibration-browser.json`) belongs to a run. Refit it when the model changes.
- The docs. When behavior changes, update the doc that describes it, and link to it rather than repeating it.
  The top-level README stays short.

## The extension

- **Five builds** from `extension/build.mjs`: the dev build (`npm run build`: can score through the local server,
  titled "(dev)"), the Chrome store build (`AUTHENTIC_FLAVOR=share`, `npm run package`), the Firefox build
  (`AUTHENTIC_BROWSER=firefox`, `npm run package:firefox`), the Edge build (`AUTHENTIC_BROWSER=edge`,
  `npm run package:edge`) and an experimental, unpublished Safari build (`AUTHENTIC_BROWSER=safari`, always padded). The store builds run the in-browser engine only, under the store name "Authentic: Detect
  AI Text", with no local-server code or 127.0.0.1 access. `extension/test/build.test.ts` checks this. Every
  browser gets the same features; describe them as one extension with a download for each browser.
- **Changes and releases** follow `extension/RELEASING.md`. A pull request that changes what a user of the
  extension would notice adds a line under "Pending next release" at the top of `extension/CHANGELOG.md`, and
  doesn't touch the version. Only `npm run release -- prepare` bumps it; `publish` builds every browser's package
  from the tagged commit and posts them as a GitHub pre-release for testers. One version number is one build: never
  rebuild or re-post a version, and never hand out a zip from a working folder as a version. The skills in
  `.claude/skills/extension-*` walk through each step.
- **Stores.** Never upload to the Chrome Web Store, addons.mozilla.org or Edge Add-ons yourself, never run
  `scripts/stores.mjs submit` without `--dry-run`, and never publish weights. Packages reach the stores only through
  the "Extension stores" workflow, which waits for the maintainer's approval on GitHub. Run `release approve` only
  when the maintainer asks for that version in chat. Store listing text and assets are in `extension/store/`.
- **Privacy.** The extension sends no text anywhere and keeps only counts (`src/shared/activity.ts`). Don't add
  network calls, analytics or remote code. Stores forbid remote code, so `model.wasm` ships inside the package.

## How to work here

- **Branches and PRs.** Work on a branch and open a pull request to `main`. CI must pass before merge. Commit
  each coherent step as it lands, with a message that says what changed and why.
- **Act on what you were asked.** When the request already covers a step (committing, merging a tested change,
  starting the next job in an agreed plan), do it. Don't stop to ask again. Ask only when a decision is genuinely
  open, or before anything outward-facing that wasn't requested (publishing, uploading, spending money on APIs).
- **Keep to one task per session.** Very long sessions lose track of earlier decisions after their context is
  summarized. Write down decisions that matter in the relevant doc or the PR description, not only in the chat.
- **Explain design choices.** For data splits, training settings, metrics and anything else a reader will
  question, give the reason in the code comment or doc where the choice is made.
- **Research before building.** For a new method, dataset or baseline, look for prior work and current open models
  first, and say what you checked.

## Writing style

- US English. Plain, specific sentences; no marketing language.
- Docs open with the "Written with Claude Code." note, as the existing ones do.
- Markdown prose wraps at about 120 characters. Python follows `ruff format`.
