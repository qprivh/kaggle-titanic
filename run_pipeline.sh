#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

VENV_DIR="${VENV_DIR:-.venv}"

echo "Project directory: $PROJECT_DIR"

find_python() {
  if [ -n "${PYTHON_BIN:-}" ]; then
    printf '%s\n' "$PYTHON_BIN"
    return 0
  fi

  local candidates=(
    "python3"
    "python"
    "py"
    "/c/Users/User/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe"
  )

  for candidate in "${candidates[@]}"; do
    if command -v "$candidate" >/dev/null 2>&1 || [ -x "$candidate" ]; then
      if "$candidate" -c "import sys; print(sys.executable)" >/dev/null 2>&1; then
        printf '%s\n' "$candidate"
        return 0
      fi
    fi
  done

  echo "Could not find a working Python executable." >&2
  echo "Set PYTHON_BIN manually, for example:" >&2
  echo "PYTHON_BIN=/c/Users/User/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe bash run_pipeline.sh" >&2
  return 1
}

PYTHON_BIN="$(find_python)"
echo "Using Python: $PYTHON_BIN"

has_venv_activate() {
  [ -f "$VENV_DIR/bin/activate" ] || [ -f "$VENV_DIR/Scripts/activate" ]
}

venv_python() {
  if [ -x "$VENV_DIR/bin/python" ]; then
    printf '%s\n' "$VENV_DIR/bin/python"
  elif [ -x "$VENV_DIR/Scripts/python.exe" ]; then
    printf '%s\n' "$VENV_DIR/Scripts/python.exe"
  else
    return 1
  fi
}

has_working_venv_python() {
  local candidate
  candidate="$(venv_python)" || return 1
  "$candidate" -c "import sys; print(sys.executable)" >/dev/null 2>&1
}

if [ -d "$VENV_DIR" ] && { ! has_venv_activate || ! has_working_venv_python; }; then
  BROKEN_VENV="${VENV_DIR}.broken.$(date +%Y%m%d%H%M%S)"
  echo "Existing $VENV_DIR does not look complete. Moving it to $BROKEN_VENV"
  mv "$VENV_DIR" "$BROKEN_VENV"
fi

if [ ! -d "$VENV_DIR" ]; then
  echo "Creating virtual environment: $VENV_DIR"
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

if [ -f "$VENV_DIR/bin/activate" ]; then
  # Linux, macOS, WSL
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
elif [ -f "$VENV_DIR/Scripts/activate" ]; then
  # Git Bash on Windows
  # shellcheck disable=SC1091
  source "$VENV_DIR/Scripts/activate"
else
  echo "Could not find venv activation script in $VENV_DIR" >&2
  exit 1
fi

python -m pip install -r requirements.txt

echo "Running Titanic pipeline..."
python train_titanic.py

echo
echo "Done."
echo "Submission: submissions/submission.csv"
