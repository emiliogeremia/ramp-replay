#!/bin/sh
# Sets up the environment the first time, then runs Ramp Replay.
# Anything after the command is passed on, for example: ./run.sh --no-video
set -e
cd "$(dirname "$0")"

command -v ffmpeg >/dev/null || { echo "ffmpeg is missing. On a Mac: brew install ffmpeg"; exit 1; }

if [ ! -f .venv/ready ]; then
  echo "First run: installing Python packages"
  if command -v uv >/dev/null; then
    [ -x .venv/bin/python ] || uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python -r requirements.txt
  else
    [ -x .venv/bin/python ] || python3.12 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
  fi
  touch .venv/ready
fi

exec .venv/bin/python -m ramp_replay "$@"
