#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${TANGRAG_PYTHON:-python}"
exec "$PYTHON" -m scripts.project setup "$@"
