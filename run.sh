#!/bin/sh
# One command: install what is missing, make the sample, open the dashboard.
set -eu
cd "$(dirname "$0")"
say() { printf '\n%s\n' "$1"; }

if [ ! -x .venv/bin/python ]; then
  PY=""
  for p in python3.12 python3.13 python3.11 python3; do
    if command -v "$p" >/dev/null 2>&1 && "$p" -c 'import sys; sys.exit(not (3, 11) <= sys.version_info[:2] <= (3, 13))' 2>/dev/null; then PY=$p; break; fi
  done
  if [ -n "$PY" ]; then "$PY" -m venv .venv
  elif command -v uv >/dev/null 2>&1; then uv venv -q --seed --python 3.12 .venv
  else echo "Python 3.11, 3.12 or 3.13 is needed. Get it from https://www.python.org/downloads/"; exit 1; fi
fi
command -v ffmpeg >/dev/null 2>&1 || { echo "ffmpeg is needed. On a Mac: brew install ffmpeg. On Ubuntu: sudo apt install ffmpeg"; exit 1; }
if ! cmp -s requirements.txt .venv/installed.txt; then
  say "Installing packages (about 1 GB the first time)"
  if command -v uv >/dev/null 2>&1; then uv pip install -q --python .venv/bin/python -r requirements.txt; else .venv/bin/python -m pip install -q --disable-pip-version-check -r requirements.txt; fi
  cp requirements.txt .venv/installed.txt
fi
exec .venv/bin/python -m ramp_replay demo "$@"
