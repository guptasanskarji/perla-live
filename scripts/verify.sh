#!/usr/bin/env bash
# Perla regression guard: runs all unit, config-contract, and Swift UI tests.
# Usage:
#   ./scripts/verify.sh          # Fast full suite (unit + contracts + compiled UI smoke, ~5s)
#   ./scripts/verify.sh --ui     # Only UI contracts & compiled Swift HUD binary smoke tests
#   ./scripts/verify.sh --live   # Full suite PLUS real spoken-audio MLX Whisper wake E2E (~15s)

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTEST="${ROOT_DIR}/.venv/bin/pytest"
RUFF="${ROOT_DIR}/.venv/bin/ruff"

cd "${ROOT_DIR}"

if [[ ! -x "${PYTEST}" ]]; then
    echo "ERROR: pytest not found at ${PYTEST}" >&2
    exit 1
fi

MODE="${1:-fast}"

case "${MODE}" in
    --ui)
        echo "==> Running Perla UI contract & compiled HUD smoke tests..."
        "${PYTEST}" -q -m ui
        ;;
    --live)
        echo "==> Running full Perla suite + live MLX Whisper spoken-audio wake E2E..."
        "${PYTEST}" -q -m ""
        ;;
    *)
        echo "==> Running Perla regression guard (unit + config contracts + Swift UI)..."
        "${PYTEST}" -q
        ;;
esac

if [[ -x "${RUFF}" ]]; then
    echo "==> Checking lint (ruff)..."
    "${RUFF}" check --ignore E501 perla tests
fi

echo "==> All Perla regression checks passed!"
