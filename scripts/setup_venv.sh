#!/usr/bin/env bash
# Create/update the development virtualenv in .venv and install dependencies.
#
# Usage:
#   scripts/setup_venv.sh              # create .venv if missing, install dev deps
#   scripts/setup_venv.sh --recreate   # delete and rebuild .venv from scratch
#   scripts/setup_venv.sh --runtime    # install only requirements.txt (no dev tools)
#
# The Python version is read from .python-version (falls back to python3).
# Uses `uv` when available (much faster), otherwise python -m venv + pip.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VENV_DIR="$ROOT/.venv"
REQ_FILE="requirements-dev.txt"
RECREATE=0

for arg in "$@"; do
  case "$arg" in
    --recreate) RECREATE=1 ;;
    --runtime)  REQ_FILE="requirements.txt" ;;
    -h|--help)  sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown option: $arg" >&2; exit 1 ;;
  esac
done

PY_VERSION=""
[[ -f .python-version ]] && PY_VERSION="$(tr -d '[:space:]' < .python-version)"

if [[ $RECREATE -eq 1 && -d "$VENV_DIR" ]]; then
  echo "==> Removing existing $VENV_DIR"
  rm -rf "$VENV_DIR"
fi

if command -v uv >/dev/null 2>&1; then
  if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    echo "==> Creating venv with uv (python ${PY_VERSION:-default})"
    uv venv ${PY_VERSION:+--python "$PY_VERSION"} "$VENV_DIR"
  fi
  echo "==> Installing $REQ_FILE"
  uv pip install --python "$VENV_DIR/bin/python" -r "$REQ_FILE"
else
  if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    PY_BIN="python3"
    if [[ -n "$PY_VERSION" ]] && command -v pyenv >/dev/null 2>&1 \
        && pyenv prefix "$PY_VERSION" >/dev/null 2>&1; then
      PY_BIN="$(pyenv prefix "$PY_VERSION")/bin/python"
    elif command -v "python${PY_VERSION%.*}" >/dev/null 2>&1; then
      PY_BIN="python${PY_VERSION%.*}"
    fi
    echo "==> Creating venv with $PY_BIN"
    "$PY_BIN" -m venv "$VENV_DIR"
  fi
  echo "==> Installing $REQ_FILE"
  "$VENV_DIR/bin/python" -m pip install --upgrade pip
  "$VENV_DIR/bin/python" -m pip install -r "$REQ_FILE"
fi

# Register a Jupyter kernel for the notebooks (dev installs only).
if [[ "$REQ_FILE" == "requirements-dev.txt" ]]; then
  "$VENV_DIR/bin/python" -m ipykernel install --user --name ascii-tune \
    --display-name "Python (ascii-tune)" >/dev/null
fi

echo "==> Sanity check"
"$VENV_DIR/bin/python" - <<'EOF'
import sys, torch, transformers
print(f"python       {sys.version.split()[0]}")
print(f"torch        {torch.__version__}  (mps={torch.backends.mps.is_available()}, cuda={torch.cuda.is_available()})")
print(f"transformers {transformers.__version__}")
EOF

echo
echo "Done. Activate with:  source .venv/bin/activate"
