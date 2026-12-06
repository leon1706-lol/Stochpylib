#!/usr/bin/env bash
# Sets up a Linux server (or any POSIX box) for Stochpylib: venv, editable install, proof.
#
#   development/scripts/server_setup.sh [--gpu] [--numba] [--venv DIR] [--python python3.14]
#
# --gpu   adds the CUDA 13 CuPy wheel (needs an NVIDIA driver >= R580)
# --numba adds the numba extra (JIT kernels, jit="auto")
set -euo pipefail

PYTHON="python3.14"
VENV=".venv"
EXTRAS="dev"

while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) EXTRAS="$EXTRAS,gpu-cuda13" ;;
    --numba) EXTRAS="$EXTRAS,numba" ;;
    --venv) VENV="$2"; shift ;;
    --python) PYTHON="$2"; shift ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "server_setup.sh: unknown option $1" >&2; exit 2 ;;
  esac
  shift
done

for tool in git "$PYTHON"; do
  command -v "$tool" >/dev/null 2>&1 || { echo "server_setup.sh: $tool not found" >&2; exit 1; }
done

cd "$(dirname "$0")/../.."
[ -x "$VENV/bin/python" ] || "$PYTHON" -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install -e ".[$EXTRAS]" lifelines
"$VENV/bin/spl" --version
"$VENV/bin/spl" hardware show
"$VENV/bin/spl" hardware verify --quick

echo
echo "next: $VENV/bin/spl bench --matrix --save"
echo "      $VENV/bin/spl hardware profile --set server --yes   (applies with STOCHPYLIB_PROFILE=1)"
echo "      $VENV/bin/python development/scripts/run_tests.py --workers auto"
