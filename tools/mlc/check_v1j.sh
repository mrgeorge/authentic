#!/bin/zsh
# v1-j in the browser engine against v1-j in MLX, on the full validation set and its splices, then the speed of
# both browser builds (v1-f and v1-j) on the same texts. One command; it waits for the GPU before each GPU step.
#
#   zsh tools/mlc/check_v1j.sh            (from this checkout; the defaults are this machine's runs/mlc)
#
# Inputs (environment, with defaults):
#   W            the v1-j build: $W/q4 (weights + authentic-model.json) and $W/v1j-webgpu.wasm (README, section 5)
#   V1F_WEIGHTS  v1-f's converted weights;  V1F_WASM  its WebGPU library
#   TVMJS        tvmjs.bundle.js from the TVM web build
#   C            where everything this writes goes (texts, scores, builds, report.md); resumable
#   REPO         the checkout whose runs/ and data/ hold the MLX references (the main one)
# Writes the refit threshold into $W/q4/authentic-model.json, so the v1-j build gives verdicts afterwards.
set -euo pipefail

HERE=${0:A:h}
EXT=${HERE:h:h}/extension
REPO=${REPO:-$(git -C $HERE worktree list --porcelain | awk '/^worktree /{print $2; exit}')}
MLC=$REPO/runs/mlc  # this machine's build inputs (local only; runs/mlc/README.md lists them)
W=${W:-$MLC/v1j}
V1F_WEIGHTS=${V1F_WEIGHTS:-$MLC/out/stable-v1f-q4f16_1}
V1F_WASM=${V1F_WASM:-$MLC/out/v1f-q4f16_1-webgpu.wasm}
TVMJS=${TVMJS:-$MLC/tvmjs.bundle.js}
C=${C:-$REPO/runs/check-v1j}
RUN=v1-j
py() { uv run --no-sync --project $REPO python "$@"; }  # --no-sync: never touch the env a training job may be using
log() { print -- "$(date -u +%H:%M:%SZ) $*"; }

for f in $W/q4/tensor-cache.json $W/q4/authentic-model.json $W/v1j-webgpu.wasm $V1F_WEIGHTS/tensor-cache.json $V1F_WASM $TVMJS \
  $REPO/runs/models/$RUN/config.json $REPO/runs/scores/trainset/authentic-$RUN.parquet $REPO/runs/reports/post/val100-$RUN.parquet \
  $REPO/runs/spans/authentic-$RUN.val-splice.tokens.pkl $REPO/data/train/val.parquet; do
  [[ -e $f ]] || { print "missing: $f"; exit 1; }
done

# One GPU job at a time: wait while training, evaluation or a queue of them runs.
gpu_free() {
  while pgrep -f after_vk.sh >/dev/null || pgrep -f "authentic.model.train|authentic.eval|post_scores" >/dev/null; do
    log "waiting for a free GPU"
    sleep 120
  done
}

mkdir -p $C/$RUN
log "prep: texts into $C"
[[ -e $C/bench.json ]] || py $HERE/prep_check.py $C

build() {  # build <dir> <wasm> <weights>
  (cd $EXT && AUTHENTIC_DIST=$1 AUTHENTIC_TVMJS=$TVMJS AUTHENTIC_MLC_WASM=$2 AUTHENTIC_MLC_WEIGHTS=$3 node build.mjs >/dev/null)
}
log "build: both extensions"
build $C/ext-v1j $W/v1j-webgpu.wasm $W/q4
build $C/ext-v1f $V1F_WASM $V1F_WEIGHTS

gpu_free
log "browser engine: full validation, its first 100 words, the splices"
(cd $EXT && node e2e/check-engine.mjs $C/ext-v1j raw $C/val.json $C/$RUN/val.jsonl)
(cd $EXT && node e2e/check-engine.mjs $C/ext-v1j raw $C/val.json $C/$RUN/val100.jsonl --words 100)
(cd $EXT && node e2e/check-engine.mjs $C/ext-v1j raw $C/splices.json $C/$RUN/splices.jsonl --tokens)

gpu_free
log "MLX: windows for the rows longer than one"
[[ -e $C/mlx-win.parquet ]] || py $HERE/mlx_windows.py $RUN $C/$RUN/val.jsonl $C/mlx-win.parquet

log "compare, and write the refit threshold into the build"
py $HERE/check_engine.py $C $RUN --write-threshold $W/q4/authentic-model.json > $C/report-accuracy.md
build $C/ext-v1j $W/v1j-webgpu.wasm $W/q4

gpu_free
log "speed: v1-f, then v1-j, on the same texts"
(cd $EXT && node e2e/check-engine.mjs $C/ext-v1f bench $C/bench.json $C/bench-v1f.json)
(cd $EXT && node e2e/check-engine.mjs $C/ext-v1j bench $C/bench.json $C/bench-v1j.json)

py $HERE/check_engine.py $C $RUN > $C/report.md
cat $C/report.md
log "done: $C/report.md"
