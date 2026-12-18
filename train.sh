#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# Edit this block or set the same variables before invoking the script.
MODEL="${MODEL:-terrafm}"              # prithvi | satmae | dofa | terrafm
DATASET="${DATASET:-mmearth}"          # eurosat | bigearthnet | sa_crop | mmearth | cloudsen12
METHOD="${METHOD:-erm}"                # erm | groupdro | dbr | bolp
GROUPING="${GROUPING:-macro6}"         # macro6 | raw14 (global datasets only)
SEED="${SEED:-42}"                    # experiment seed
GPU="${GPU:-0}"                       # one physical GPU ID per process
MODE="${MODE:-train}"                 # train | eval
PYTHON_BIN="${PYTHON_BIN:-python}"

# DATA_ROOT is GEO-Bench's root for all three regional datasets.
if [[ "$DATASET" == eurosat || "$DATASET" == bigearthnet || "$DATASET" == sa_crop ]]; then
    DATA_ROOT="${GEO_BENCH_DIR:-${DATA_ROOT:-$SCRIPT_DIR/data/geobench}}"
else
    DATA_ROOT="${DATA_ROOT:-$SCRIPT_DIR/data/$DATASET}"
fi
PRETRAINED_CHECKPOINT="${PRETRAINED_CHECKPOINT:-$SCRIPT_DIR/weights/$MODEL.pth}"
EVAL_CHECKPOINT="${EVAL_CHECKPOINT:-}"

export PYTHONPATH="$SCRIPT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
args=(--model "$MODEL" --dataset "$DATASET" --method "$METHOD" --grouping "$GROUPING"
      --seed "$SEED" --gpu "$GPU" --mode "$MODE"
      --data-root "$DATA_ROOT" --checkpoint "$PRETRAINED_CHECKPOINT")
if [[ -n "$EVAL_CHECKPOINT" ]]; then args+=(--eval-checkpoint "$EVAL_CHECKPOINT"); fi
if [[ -n "${OUTPUT_DIR:-}" ]]; then args+=(--output-dir "$OUTPUT_DIR"); fi
exec "$PYTHON_BIN" -m fairrsfm.cli "${args[@]}" "$@"
