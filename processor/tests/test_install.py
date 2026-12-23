"""`install.sh enable` against a throwaway home and a stub launchctl; reads back the agents it writes."""

import os
import plistlib
import subprocess
from pathlib import Path

import pytest

INSTALL = Path(__file__).parents[2] / "install.sh"


@pytest.fixture
def agents(tmp_path):
    stubs = tmp_path / "bin"
    stubs.mkdir()
    launchctl = stubs / "launchctl"
    launchctl.write_text('#!/bin/sh\n[ "$1" != print ]\n')  # nothing is ever loaded
    launchctl.chmod(0o755)
    env = {
        **os.environ,
        "HOME": str(tmp_path),
        "GRANOLA_ET_HOME": str(tmp_path / "data"),
        "PATH": f"{stubs}:/usr/bin:/bin",
    }
    subprocess.run(["/bin/zsh", "-f", str(INSTALL), "enable"], env=env, check=True, capture_output=True, timeout=30)
    folder = tmp_path / "Library/LaunchAgents"
    return {p.stem: plistlib.loads(p.read_bytes()) for p in folder.glob("*.plist")}


def test_capture_agent_is_not_throttled(agents):
    # At background priority a busy Mac starves the watcher: it starts late and keeps the microphone open.
    assert agents["com.granola-et.capture"]["ProcessType"] == "Interactive"


def test_drain_agent_is_not_throttled(agents):
    # whisper-cli inherits the agent's priority, and at background priority it can stall on a busy Mac.
    assert agents["com.granola-et.drain"]["ProcessType"] == "Interactive"
