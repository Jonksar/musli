import json
import shutil
import subprocess
import sys
from contextlib import ExitStack
from select import select

import pytest

from granola_et import config, jobs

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
import fcntl, os, sys
from pathlib import Path

import pytest

from granola_et import cli, config, granola, jobs

granola.login = lambda: None
flock = fcntl.flock

def announce_wait(fh, operation):
    if operation == fcntl.LOCK_EX and Path(fh.name) == config.QUEUE / os.environ["WAIT_FOR"]:
        print(os.environ["WAIT_FOR"], file=sys.stderr, flush=True)
    return flock(fh, operation)

def process(job, force):
    for path in (config.QUEUE / ".lock", job / ".job.lock"):
        with path.open("a") as lock, pytest.raises(BlockingIOError):
            flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (job / "processed").touch(exist_ok=False)
    return "processed"

fcntl.flock = announce_wait
jobs._process = process
raise SystemExit(cli.main(sys.argv[1:]))
"""


@pytest.fixture
def batch_cli(tmp_path, monkeypatch):
    queue = tmp_path / "queue"
    monkeypatch.setattr(config, "QUEUE", queue)
    (queue / "busy").mkdir(parents=True)
    (queue / "ready").mkdir()
    env = {"HOME": str(tmp_path), "GRANOLA_ET_HOME": str(tmp_path)}
    with ExitStack() as children:
        def start(*args, wait_for=""):
            child = children.enter_context(subprocess.Popen(
                [sys.executable, "-c", BATCH_SCRIPT, *args], env={**env, "WAIT_FOR": wait_for},
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            ))
            children.callback(child.kill)
            if wait_for:
                assert select([child.stderr], [], [], 5)[0], f"process never reached {wait_for}"
                assert child.stderr.readline().strip() == wait_for
            return child

        yield queue, start


def cli_output(child):
    stdout, stderr = child.communicate(timeout=5)
    assert child.returncode == 0, stderr
    return stdout.strip()


def drain_results(output):
    return json.loads(output[output.index("{"):])


@pytest.mark.parametrize("command", ["drain", "login"], ids=["drain", "login"])
@pytest.mark.parametrize("expired", [False, True], ids=["fresh", "expired"])
def test_drain_skips_busy_jobs_even_if_expired(batch_cli, command, expired):
    queue, start = batch_cli
    busy = queue / "busy"
    if expired:
        (busy / "meta.json").write_text('{"started_at": "2000-01-01T00:00:00+00:00"}')

    with jobs.job_lock(busy):
        output = cli_output(start(command))
        assert busy.is_dir()
    assert drain_results(output) == {"ready": "processed"}


@pytest.mark.parametrize("pending", [False, True], ids=["removed", "pending"])
def test_explicit_process_waits_for_live_without_blocking_another_job(batch_cli, pending):
    queue, start = batch_cli
    busy = queue / "busy"
    with jobs.job_lock(busy):
        waiting = start("process", busy, wait_for="busy/.job.lock")
        assert cli_output(start("process", queue / "ready")) == "processed"
        assert waiting.poll() is None
        if pending:
            jobs.write_json(busy / "state.json", {"status": "pending"})
        else:
            shutil.rmtree(busy)
    assert cli_output(waiting) == ("processed" if pending else "done-live")
    assert (busy / "processed").exists() == pending


@pytest.mark.parametrize("command", ["drain", "login", "process"], ids=["drain", "login", "explicit"])
def test_queue_first_worker_can_finish_both_jobs_during_an_update(batch_cli, command):
    queue, start = batch_cli
    busy, ready = queue / "busy", queue / "ready"
    growing = queue / "recovered.recording"
    growing.mkdir()
    args = [command, ready] if command == "process" else [command]
    with jobs.queue_lock():
        with jobs.job_lock(busy):
            worker = start(*args, wait_for=".lock")
            growing.rename(queue / "recovered")
            shutil.rmtree(busy)
        with jobs.job_lock(ready, blocking=False):
            shutil.rmtree(ready)
    output = cli_output(worker)
    if command == "process":
        assert output == "done-live"
    else:
        assert drain_results(output) == {"recovered": "processed"}
