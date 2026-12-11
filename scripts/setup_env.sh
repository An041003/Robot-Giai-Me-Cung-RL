#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NO_DEPS=0
WITH_DQN=0
WITH_YOLO=0
for opt in "$@"; do
  case "$opt" in
    --no-deps) NO_DEPS=1 ;;
    --with-dqn) WITH_DQN=1 ;;
    --with-yolo) WITH_YOLO=1 ;;
    *) echo 'Usage: bash scripts/setup_env.sh [--no-deps] [--with-dqn] [--with-yolo]' >&2; exit 2 ;;
  esac
done
if [[ "$NO_DEPS" -eq 1 && ( "$WITH_DQN" -eq 1 || "$WITH_YOLO" -eq 1 ) ]]; then
  echo 'Cannot use --no-deps with optional packages.' >&2; exit 2
fi
PYTHON_BIN="${MAZE_PYTHON:-python3}"
"$PYTHON_BIN" -c 'import sys; assert sys.version_info >= (3, 11), "Python 3.11+ required"'
"$PYTHON_BIN" -m venv "$ROOT/.venv"
PY="$ROOT/.venv/bin/python"
if [[ "$NO_DEPS" -eq 0 ]]; then
  "$PY" -m pip install -r "$ROOT/requirements.txt"
  "$PY" -m pip install --no-deps -e "$ROOT"
  if [[ "$WITH_DQN" -eq 1 ]]; then "$PY" -m pip install -e "$ROOT[dqn]"; fi
  if [[ "$WITH_YOLO" -eq 1 ]]; then "$PY" -m pip install -e "$ROOT[yolo]"; fi
  PYTHONPATH="$ROOT/src" "$PY" -m maze_robot doctor
  PYTHONPATH="$ROOT/src" "$PY" -m pytest -q "$ROOT/tests"
else
  echo '[setup] Created virtualenv without external dependencies. Only stdlib demo/tests work.'
  PYTHONPATH="$ROOT/src" "$PY" -m unittest discover -s "$ROOT/tests" -p 'test_maze.py' -v
fi
printf '\nActivate: source .venv/bin/activate\nDashboard: bash scripts/run_dashboard.sh\nDesktop simulator: python -m maze_robot sim --human\n'
