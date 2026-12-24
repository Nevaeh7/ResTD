#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
DATASET=${1:?Usage: 05_rec_tokenize.sh <beauty|instruments|yelp> [options]}
shift
exec "${PYTHON:-python}" -m restd.rec.tokenize --dataset "$DATASET" "$@"
