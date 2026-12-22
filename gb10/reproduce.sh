#!/usr/bin/env bash
# Run from any directory. Prefer the original local Qwen virtual environment.
set -euo pipefail
cd "$(dirname "$0")/.."
root="${GB10_ROOT:-$HOME/STC-GB10}"
python_bin="${GB10_PYTHON:-$root/.venv-qwen3-vl/bin/python}"
if [[ ! -x "$python_bin" ]]; then python_bin=python3; fi
mode="${1:-check}"
if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in
    full|smoke)
        exec "$python_bin" -u -m gb10.run "$mode" --root "$root" --out "outputs/gb10-$mode" "$@"
        ;;
    prepare|check)
        exec "$python_bin" -u -m gb10.run "$mode" --root "$root" "$@"
        ;;
    *)
        echo "Usage: bash gb10/reproduce.sh {check|prepare|smoke|full} [--resume] [options]" >&2
        exit 2
        ;;
esac
