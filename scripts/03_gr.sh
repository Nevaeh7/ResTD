#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
LOCALE=${1:?Usage: 03_gr.sh <us|es|jp> [options]}
shift
NPROC="${NPROC_PER_NODE:-1}"
if [[ "$NPROC" -gt 1 ]]; then
  exec "${PYTHON:-python}" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" -m restd.train --locale "$LOCALE" "$@"
else
  exec "${PYTHON:-python}" -m restd.train --locale "$LOCALE" "$@"
fi
