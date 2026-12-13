#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${TANGRAG_PYTHON:-python}"
"$PYTHON" download.py
"$PYTHON" -m tangrag ingest
"$PYTHON" -m tangrag index
