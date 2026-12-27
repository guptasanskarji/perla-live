#!/usr/bin/env bash
# Perla one-command global installer for macOS (Apple Silicon) and Linux.
#
# Usage:
#   ./install.sh              # Install venv, Swift helpers (macOS), global PATH commands, and run setup wizard
#   ./install.sh --no-wizard  # Non-interactive install (skips interactive setup wizard)

set -euo pipefail

NO_WIZARD=0
for arg in "$@"; do
    case "${arg}" in
        --no-wizard)
            NO_WIZARD=1
            ;;
        -h|--help)
            cat <<'EOF'
Usage: ./install.sh [--no-wizard]

Installs Perla into a local Python 3.10-3.13 .venv, compiles optional macOS
native Swift helpers (when swiftc is available), registers global CLI commands
(perla, perla-live, perla-setup, perla-doctor, perla-bridge, perla-dashboard)
in ~/.local/bin + your shell PATH, and runs the 60-second onboarding wizard.

Options:
  --no-wizard   Skip the interactive perla-setup onboarding wizard at the end.
  -h, --help    Show this help message.
EOF
            exit 0
            ;;
        *)
            echo "Unknown option: ${arg}" >&2
            echo "Run './install.sh --help' for usage." >&2
            exit 2
            ;;
    esac
done

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_DIR}"

find_python() {
    local cand
    for cand in python3.12 python3.13 python3.11 python3.10 python3; do
        if command -v "${cand}" >/dev/null 2>&1; then
            if "${cand}" -c 'import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] < (3, 14) else 1)' >/dev/null 2>&1; then
                command -v "${cand}"
                return 0
            fi
        fi
    done
    return 1
}

echo "==> Perla Global Installer (macOS / Linux)"

if ! PYTHON_BIN="$(find_python)"; then
    echo "ERROR: Python 3.10-3.13 is required, but no compatible interpreter was found." >&2
    echo "Install Python 3.12 (e.g., 'brew install python@3.12' or 'uv python install 3.12') and re-run ./install.sh." >&2
    exit 1
fi

PY_VER="$("${PYTHON_BIN}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")')"
echo "==> Using Python ${PY_VER} (${PYTHON_BIN})"

if [[ ! -x "${REPO_DIR}/.venv/bin/python" ]]; then
    echo "==> Creating virtual environment (.venv)..."
    "${PYTHON_BIN}" -m venv "${REPO_DIR}/.venv"
elif "${REPO_DIR}/.venv/bin/python" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] < (3, 14) else 1)' >/dev/null 2>&1; then
    echo "==> Reusing existing virtual environment (.venv)"
else
    echo "==> Existing .venv Python is incompatible or broken (requires Python 3.10-3.13); recreating .venv with ${PYTHON_BIN}..."
    rm -rf "${REPO_DIR}/.venv"
    "${PYTHON_BIN}" -m venv "${REPO_DIR}/.venv"
fi

echo "==> Installing Perla dependencies into .venv..."
"${REPO_DIR}/.venv/bin/python" -m pip install --upgrade pip
"${REPO_DIR}/.venv/bin/python" -m pip install -e .

compile_swift_helper() {
    local label="$1"
    local src="$2"
    local out="$3"
    shift 3
    if [[ ! -f "${src}" ]]; then
        return 0
    fi
    if swiftc "$@" "${src}" -o "${out}" >/dev/null 2>&1; then
        echo "  [OK]   Compiled ${label} -> ${out}"
    else
        echo "  [SKIP] Optional ${label} skipped (requires newer macOS/Xcode SDK)"
    fi
}

if [[ "$(uname -s)" == "Darwin" ]] && command -v swiftc >/dev/null 2>&1; then
    echo "==> Compiling native macOS Swift helpers..."
    compile_swift_helper "Floating HUD" "ui/PerlaHUD.swift" "ui/perla-hud" \
        -O -framework Cocoa -framework Carbon -framework QuartzCore
    compile_swift_helper "Visual Pointer" "ui/PerlaPointer.swift" "ui/perla-pointer" \
        -O -framework AppKit -framework QuartzCore -framework Foundation
    compile_swift_helper "Hardware AEC" "ui/PerlaAEC.swift" "ui/perla-aec" \
        -O -framework AudioToolbox -framework CoreAudio -framework Foundation
    compile_swift_helper "SpeechAnalyzer STT" "ui/PerlaSTT.swift" "ui/perla-stt" \
        -parse-as-library -O -framework Speech -framework AVFAudio -framework Foundation
    compile_swift_helper "Apple FoundationModels" "ui/PerlaAppleLLM.swift" "ui/perla-apple-llm" \
        -parse-as-library -O -framework FoundationModels -framework Foundation
    compile_swift_helper "Meeting System Audio" "ui/PerlaMeetingAudio.swift" "ui/perla-meeting-audio" \
        -parse-as-library -O -framework ScreenCaptureKit -framework AVFoundation -framework AudioToolbox -framework CoreMedia -framework CoreGraphics -framework Foundation
fi

echo "==> Registering global CLI commands (perla-live, perla, perla-setup, perla-doctor, perla-bridge, perla-dashboard)..."
"${REPO_DIR}/.venv/bin/perla-setup" --install-global

export PATH="${HOME}/.local/bin:${PATH}"

if [[ "${NO_WIZARD}" -eq 0 ]]; then
    echo "==> Launching 60-second Perla setup wizard..."
    "${REPO_DIR}/.venv/bin/perla-setup" --no-global
else
    echo "==> Skipped setup wizard (--no-wizard). Run 'perla-setup' anytime to configure Perla."
fi

echo ""
echo "==> Done! Open a new terminal (or run 'source ~/.zshrc' / 'source ~/.bashrc') and run:"
echo "    perla-live"
echo "    (works globally from ANY folder!)"
