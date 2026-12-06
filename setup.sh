#!/usr/bin/env bash
# ============================================================================
# OmniStress-VLM — one-click setup & launch (macOS / Linux)
#
#   ./setup.sh              # create venv, install pinned deps, launch
#   ./setup.sh --seed       # additionally pre-bake the 25-task demo cache
#   ./setup.sh --no-run     # setup only, don't launch Streamlit
#
# ============================================================================
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
VENV=".venv"

echo "==> OmniStress-VLM setup"

# ---- 1 · Python ------------------------------------------------------------
if ! command -v "$PY" >/dev/null 2>&1; then
    echo "ERROR: $PY not found. Install Python 3.11+ first." >&2
    exit 1
fi
"$PY" - <<'EOF'
import sys
assert sys.version_info >= (3, 10), f"Python 3.10+ required, got {sys.version}"
print(f"    python {sys.version.split()[0]} ✓")
EOF

# ---- 2 · virtualenv --------------------------------------------------------
if [ ! -d "$VENV" ]; then
    echo "==> creating virtualenv ($VENV)"
    "$PY" -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip >/dev/null
echo "==> installing pinned dependencies"
pip install -r requirements.txt

# ---- 3 · .env check --------------------------------------------------------
if [ ! -f .env ]; then
    cp .env.example .env
    echo "==> created .env from .env.example (API keys optional — demo mode"
    echo "    runs fully offline without them)"
else
    echo "==> .env found ✓"
fi

# ---- 4 · optional: pre-bake demo cache -------------------------------------
if [ "${1:-}" = "--seed" ]; then
    echo "==> seeding 25 verified benchmark tasks + cached responses"
    python scripts/seed_demo_data.py
fi

# ---- 5 · launch ------------------------------------------------------------
if [ "${1:-}" = "--no-run" ] || [ "${2:-}" = "--no-run" ]; then
    echo "==> setup complete (not launching). Run: source $VENV/bin/activate && streamlit run app.py"
    exit 0
fi

echo "==> launching Streamlit on http://localhost:8501"
exec streamlit run app.py
