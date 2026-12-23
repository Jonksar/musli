import subprocess
import sys

import pytest

# The commands lower their own process, so each one runs in a child and reports the priority that
# a program started during the work (whisper-cli in real use) ends up with.
SCRIPT = """
import os, subprocess, sys
from granola_et import cli, granola, jobs, live
os.setpriority(4, 0, 0)  # start at normal priority even if the test runner is in the background
def report(*args, **kwargs):
    ask = "import os; print('background' if os.getpriority(4, 0) else 'normal')"
    return subprocess.run([sys.executable, "-c", ask], capture_output=True, text=True, check=True).stdout.strip()
live.run = jobs.process = jobs.drain = report
granola.login = lambda: None
cli.main(sys.argv[1:])
"""


@pytest.mark.skipif(sys.platform != "darwin", reason="background priority is a macOS feature")
@pytest.mark.parametrize("args", [["live", "x.recording"], ["process", "x"], ["drain"], ["login"]])
def test_transcription_runs_in_the_background(args, tmp_path):
    env = {"HOME": str(tmp_path), "GRANOLA_ET_HOME": str(tmp_path / "data")}
    out = subprocess.run([sys.executable, "-c", SCRIPT, *args], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.splitlines()[-1].strip('"') == "background"
