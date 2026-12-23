import subprocess
import sys

import pytest

# Runs one command in a child process and prints the priority it had asked macOS for when the work began.
# The request is recorded, not made: on a busy Mac a background process can wait minutes for the CPU.
SCRIPT = """
import os, sys
from granola_et import cli, granola, jobs, live
asked = []
os.setpriority = lambda *args: asked.append(args)
def report(*args, **kwargs):
    # PRIO_DARWIN_PROCESS, this process, PRIO_DARWIN_BG in <sys/resource.h>
    return "background" if asked == [(4, 0, 0x1000)] else "normal"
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
