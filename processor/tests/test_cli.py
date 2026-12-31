import json
import shutil
import subprocess
import sys
from contextlib import ExitStack
from select import select

import pytest

from granola_et import jobs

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


BATCH_SCRIPT = """
import fcntl, sys
from pathlib import Path
from granola_et import cli, config, granola, jobs

granola.login = lambda: None
flock = fcntl.flock

def announce_wait(fh, operation):
    if sys.argv[1] == "process" and Path(fh.name) == config.QUEUE / "busy" / ".job.lock":
        print("waiting for busy job", flush=True)
    return flock(fh, operation)

def process(job, force):
    with open(config.QUEUE / ".lock", "a") as lock:
        try:
            flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return "processed"
    raise AssertionError("batch work requires the queue lock")

fcntl.flock = announce_wait
jobs._process = process
raise SystemExit(cli.main(sys.argv[1:]))
"""


@pytest.fixture
def batch_queue(tmp_path):
    queue = tmp_path / "queue"
    (queue / "busy").mkdir(parents=True)
    (queue / "ready").mkdir()
    return queue, {"HOME": str(tmp_path), "GRANOLA_ET_HOME": str(tmp_path)}


@pytest.mark.parametrize("command", ["drain", "login"])
@pytest.mark.parametrize("expired", [False, True])
def test_drain_skips_busy_jobs_even_if_expired(batch_queue, command, expired):
    queue, env = batch_queue
    busy = queue / "busy"
    if expired:
        (busy / "meta.json").write_text('{"started_at": "2000-01-01T00:00:00+00:00"}')

    with jobs.job_lock(busy):
        out = subprocess.run([sys.executable, "-c", BATCH_SCRIPT, command], env=env,
                             capture_output=True, text=True, timeout=5, check=True)
        assert busy.is_dir()
    assert json.loads(out.stdout[out.stdout.index("{"):]) == {"ready": "processed"}


def test_explicit_process_waits_for_live_without_blocking_another_job(batch_queue):
    queue, env = batch_queue
    busy = queue / "busy"
    command = [sys.executable, "-c", BATCH_SCRIPT, "process"]

    with ExitStack() as cleanup:
        with jobs.job_lock(busy):
            waiting = cleanup.enter_context(subprocess.Popen(
                [*command, str(busy)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            ))
            cleanup.callback(waiting.kill)
            assert select([waiting.stdout], [], [], 5)[0], "process never reached the busy job lock"
            assert waiting.stdout.readline().strip() == "waiting for busy job"
            out = subprocess.run([*command, str(queue / "ready")], env=env, capture_output=True,
                                 text=True, timeout=5, check=True)
            assert out.stdout.strip() == "processed"
            assert waiting.poll() is None
            shutil.rmtree(busy)  # Live completes and removes the folder while holding the job lock.

        stdout, stderr = waiting.communicate(timeout=5)
        assert waiting.returncode == 0, stderr
        assert stdout.strip() == "done-live"
