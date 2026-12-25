#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
LOCALE=${1:?Usage: 03_gr.sh <us|es|jp> [options]}
shift
PY="${PYTHON:-python}"
NPROC="${NPROC_PER_NODE:-1}"
# Optional train-split self-mined hard-negative refinement (disabled by default).
# Set MINE_HARD_NEGATIVES=1 to run Stage-1 -> train-split mining -> Stage-2 refinement.
MINE_HN="${MINE_HARD_NEGATIVES:-0}"

run_train() {
  if [[ "$NPROC" -gt 1 ]]; then
    "$PY" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" -m restd.train --locale "$LOCALE" "$@"
  else
    "$PY" -m restd.train --locale "$LOCALE" "$@"
  fi
}

if [[ "$MINE_HN" != "1" ]]; then
  if [[ "$NPROC" -gt 1 ]]; then
    exec "$PY" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" -m restd.train --locale "$LOCALE" "$@"
  else
    exec "$PY" -m restd.train --locale "$LOCALE" "$@"
  fi
fi

# Opt-in two-stage pipeline: Stage-1 -> train-split hard-negative mining -> Stage-2 refinement.
DATA_ROOT="data"
OUTPUT_ROOT="outputs"
OUT_DIR=""
SEED="42"
INDEX_FILE=""
DEVICE=""
args=("$@")
i=0
while [[ $i -lt ${#args[@]} ]]; do
  case "${args[$i]}" in
    --data-root) DATA_ROOT="${args[$((i + 1))]}"; i=$((i + 2)) ;;
    --data-root=*) DATA_ROOT="${args[$i]#*=}"; i=$((i + 1)) ;;
    --output-root) OUTPUT_ROOT="${args[$((i + 1))]}"; i=$((i + 2)) ;;
    --output-root=*) OUTPUT_ROOT="${args[$i]#*=}"; i=$((i + 1)) ;;
    --output) OUT_DIR="${args[$((i + 1))]}"; i=$((i + 2)) ;;
    --output=*) OUT_DIR="${args[$i]#*=}"; i=$((i + 1)) ;;
    --seed) SEED="${args[$((i + 1))]}"; i=$((i + 2)) ;;
    --seed=*) SEED="${args[$i]#*=}"; i=$((i + 1)) ;;
    --index-file) INDEX_FILE="${args[$((i + 1))]}"; i=$((i + 2)) ;;
    --index-file=*) INDEX_FILE="${args[$i]#*=}"; i=$((i + 1)) ;;
    --device) DEVICE="${args[$((i + 1))]}"; i=$((i + 2)) ;;
    --device=*) DEVICE="${args[$i]#*=}"; i=$((i + 1)) ;;
    *) i=$((i + 1)) ;;
  esac
done

FINAL_OUT="${OUT_DIR:-${OUTPUT_ROOT}/${LOCALE}/seed${SEED}}"
STAGE1_OUT="${FINAL_OUT}/stage1"
MINED_HN_OUT="${STAGE1_OUT}/mined_hn.pt"

run_train "$@" --output "$STAGE1_OUT" --skip-evaluation

MINE_ARGS=(--locale "$LOCALE" --checkpoint "${STAGE1_OUT}/checkpoint" --output "$MINED_HN_OUT" --data-root "$DATA_ROOT")
[[ -n "$INDEX_FILE" ]] && MINE_ARGS+=(--index-file "$INDEX_FILE")
[[ -n "$DEVICE" ]] && MINE_ARGS+=(--device "$DEVICE")
"$PY" -m restd.mine_hard_negatives "${MINE_ARGS[@]}"

run_train "$@" --stage2 --init-mode calir --init-checkpoint "${STAGE1_OUT}/checkpoint" --mined-hn-file "$MINED_HN_OUT" --output "$FINAL_OUT"
