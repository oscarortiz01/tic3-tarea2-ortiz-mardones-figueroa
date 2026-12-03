#!/bin/sh
set -eu
INFER_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$INFER_DIR/.." && pwd)
if [ -x "$REPO_ROOT/.venv/bin/python" ]; then
    CAPTURE_PYTHON="$REPO_ROOT/.venv/bin/python"
elif [ -x "$INFER_DIR/.venv/bin/python" ]; then
    CAPTURE_PYTHON="$INFER_DIR/.venv/bin/python"
else
    CAPTURE_PYTHON=python3
fi
exec "$CAPTURE_PYTHON" "$INFER_DIR/raspberry_pi/gui_captura.py" "$@"
