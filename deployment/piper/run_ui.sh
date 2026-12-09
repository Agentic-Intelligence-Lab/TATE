#!/usr/bin/env bash
set -euo pipefail
PIPER_DEPLOY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
exec /usr/bin/python3 "${PIPER_DEPLOY_ROOT}/server.py" "$@"
