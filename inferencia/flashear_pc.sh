#!/bin/bash
set -euo pipefail
INFER_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
CAPTURE_PORT=${1:-/dev/ttyACM0}
if [[ ! -c "$CAPTURE_PORT" ]]; then
    echo "No existe el puerto serie $CAPTURE_PORT. Conecta el ESP32 con un cable de datos; BOOT + RESET si hace falta."
    exit 2
fi
if [[ -z "${IDF_PATH:-}" ]]; then
    if [[ -f "$HOME/.espressif/v6.1/esp-idf/export.sh" ]]; then
        source "$HOME/.espressif/v6.1/esp-idf/export.sh"
    elif [[ -f "$HOME/esp/esp-idf/export.sh" ]]; then
        source "$HOME/esp/esp-idf/export.sh"
    fi
fi
idf.py -C "$INFER_DIR/esp32_firmware" -p "$CAPTURE_PORT" flash
