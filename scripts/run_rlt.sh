#!/usr/bin/env bash
# Train a host with the reliability-routed loss, then run the post-task RLT
# stage over its per-task checkpoints and report Final/Avg top-1.
#
#   scripts/run_rlt.sh <host> <dataset> <noise> <seed> [key=value ...]
#
#   host     l2p | dualprompt | coda_prompt | inflora
#   dataset  cifar100 | cifar100_superclass | stanford_cars | imagenet_r
#   noise    flip rate in [0, 1], e.g. 0.2 (0 = clean labels)
#   seed     1993, 1994, 1995 in the paper
#   key=value  optional config overrides, e.g. label_noise_type=asymmetric
#
# Environment:
#   RLT_DATA_ROOT     datasets (default: <repo>/data)
#   RLT_OUTPUT_ROOT   runs (default: <repo>/runs)
#   PILOT_PYTHON      python for l2p/dualprompt/coda_prompt (default: <repo>/.venv)
#   INFLORA_PYTHON    python for inflora (default: <repo>/hosts/inflora/.venv)
#   KEEP_CHECKPOINTS  1 keeps the per-task checkpoints (~0.7 GB per task for
#                     the PILOT hosts, ~0.45 GB for InfLoRA); default deletes
#                     them after the RLT stage succeeds.
#   RUN_TAG           optional suffix for the run directory name.
set -euo pipefail

if (( $# < 4 )); then
    sed -n '2,21p' "$0"
    exit 2
fi
HOST=$1 DATASET=$2 NOISE=$3 SEED=$4
shift 4
MODE=${RLT_MODE:-rlt}

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DATA_ROOT=${RLT_DATA_ROOT:-$REPO/data}
OUT_ROOT=${RLT_OUTPUT_ROOT:-$REPO/runs}
RUN=$OUT_ROOT/$DATASET/$HOST/$MODE/noise${NOISE}_seed${SEED}${RUN_TAG:+_$RUN_TAG}

case "$HOST" in
    l2p|dualprompt|coda_prompt)
        HOST_ROOT=$REPO/hosts/pilot
        PYTHON=${PILOT_PYTHON:-}
        VENV=$REPO/.venv
        CHECKPOINT=$RUN/checkpoints/model
        TRAIN=(main.py --config "$RUN/config.json") ;;
    inflora)
        HOST_ROOT=$REPO/hosts/inflora
        PYTHON=${INFLORA_PYTHON:-}
        VENV=$REPO/hosts/inflora/.venv
        CHECKPOINT=$RUN/train/$SEED
        TRAIN=(main.py --device 0 --config "$RUN/config.json") ;;
    *) echo "Unknown host: $HOST" >&2; exit 2 ;;
esac
if [[ -z "$PYTHON" ]]; then
    if [[ -x "$VENV/bin/python" ]]; then PYTHON=$VENV/bin/python; else PYTHON=python; fi
fi

if [[ -e "$RUN/summary.json" ]]; then
    echo "Refusing to overwrite the finished run $RUN" >&2
    exit 73
fi
rm -rf "$RUN/rlt"
mkdir -p "$RUN"
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}

"$PYTHON" "$REPO/scripts/make_config.py" --host "$HOST" --dataset "$DATASET" \
    --noise "$NOISE" --seed "$SEED" --mode "$MODE" --run-dir "$RUN" \
    --data-root "$DATA_ROOT" "$@"

echo "== Training $HOST on $DATASET, noise $NOISE, seed $SEED ($MODE) -> $RUN"
(cd "$HOST_ROOT" && "$PYTHON" "${TRAIN[@]}") 2>&1 | tee "$RUN/train.log"

if [[ "$MODE" == native ]]; then
    "$PYTHON" "$REPO/scripts/summarize.py" native "$RUN"
    exit 0
fi

echo "== Post-task RLT stage"
(cd "$REPO" && "$PYTHON" -m rlt.evaluate \
    --host "$HOST" \
    --host-root "$HOST_ROOT" \
    --config "$RUN/config.json" \
    --checkpoint "$CHECKPOINT" \
    --output-dir "$RUN/rlt") 2>&1 | tee "$RUN/rlt.log"
cp "$RUN/rlt/summary.json" "$RUN/summary.json"

if [[ "${KEEP_CHECKPOINTS:-0}" != 1 ]]; then
    rm -f "$RUN"/checkpoints/model_*.pkl "$RUN"/train/"$SEED"/task_*.pth
fi
