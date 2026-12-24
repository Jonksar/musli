import subprocess
import sys

import pytest

# Runs one command in a child process and prints the priority it had asked macOS for when the work began.
SCRIPT = """
import os, sys
from granola_et import cli, granola, jobs, live
asked = []
os.setpriority = lambda *args: asked.append(args)
def report(*args, **kwargs):
    return "normal" if not asked else f"changed: {asked}"
live.run = jobs.process = jobs.drain = report
granola.login = lambda: None
cli.main(sys.argv[1:])
"""


@pytest.mark.parametrize("args", [["live", "x.recording"], ["process", "x"], ["drain"], ["login"]])
def test_transcription_keeps_normal_priority(args, tmp_path):
    # At background priority transcription can stall on a busy Mac.
    env = {"HOME": str(tmp_path), "GRANOLA_ET_HOME": str(tmp_path / "data")}
    out = subprocess.run([sys.executable, "-c", SCRIPT, *args], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.splitlines()[-1].strip('"') == "normal"
