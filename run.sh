#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec "${TANGRAG_PYTHON:-python}" -m tangrag "$@"
