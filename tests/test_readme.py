"""Every ./ramp command printed in the README and the scorecard has to work as written."""
import re
import shlex
from pathlib import Path

import pytest

from ramp_replay.cli import parser

ROOT = Path(__file__).resolve().parent.parent
TEXT = "\n".join((ROOT / f).read_text() for f in ("README.md", "SCORECARD.md"))
COMMANDS = sorted({c.strip() for c in re.findall(r"`(\./ramp [^`]+)`", TEXT) + re.findall(r"^ *(\./ramp .+)$", TEXT, re.M)})
RUN = [c for c in COMMANDS if "my-site" not in c and re.match(r"\./ramp (doctor|ask|report|backtest|blind|check|export|user|audit|purge)\b", c)]


@pytest.mark.parametrize("command", COMMANDS)
def test_it_is_a_real_command(command):
    args = shlex.split(command)[1:]
    if args == ["--help"]:
        return
    parser().parse_args(args)


def test_enough_of_them_were_found():
    assert len(COMMANDS) >= 20 and len(RUN) >= 10


@pytest.mark.parametrize("command", RUN)
def test_it_runs(command, ramp, tmp_path):
    args = [str(tmp_path / a) if a.endswith((".csv", ".html", ".zip")) else a for a in shlex.split(command)[1:]]
    said = ramp(*args, code=2 if args[0] == "blind" else 0)         # the small test database holds no video, so it has no map to show
    assert args[0] != "blind" or "No blind-spot map yet" in said
