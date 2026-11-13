#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 ]]; then
  echo "Usage: bash scripts/run.sh {yelp|books|goodreads|movietv} [sager run options]" >&2
  exit 2
fi
dataset="$1"
shift
case "$dataset" in
  yelp|books|goodreads|movietv) ;;
  *) echo "Unknown dataset: $dataset" >&2; exit 2 ;;
esac
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec python3 -m sager run --config "$project_dir/configs/$dataset.yaml" "$@"
