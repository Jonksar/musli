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
import pytest
from granola_et import cli, config, granola, jobs

granola.login = lambda: None
flock, target = fcntl.flock, os.environ["WAIT_FOR"]
def announce_wait(fh, operation):
    if operation == fcntl.LOCK_EX and target == ("busy" if isinstance(fh, int) else ".lock"):
        print(target, file=sys.stderr, flush=True)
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
    busy, ready = queue / "busy", queue / "ready"
    for folder in (busy, ready):
        folder.mkdir(parents=True)
        (folder / ".job.lock").touch()
    with ExitStack() as children:
        def start(*args, wait_for=""):
            env = {"HOME": str(tmp_path), "GRANOLA_ET_HOME": str(tmp_path), "WAIT_FOR": wait_for}
            child = children.enter_context(subprocess.Popen([sys.executable, "-c", BATCH_SCRIPT, *args],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
            children.callback(child.kill)
            if wait_for:
                assert select([child.stderr], [], [], 5)[0], f"process never reached {wait_for}"
                assert child.stderr.readline().strip() == wait_for
            return child

        yield busy, ready, start


def cli_output(child):
    stdout, stderr = child.communicate(timeout=5)
    assert child.returncode == 0, stderr
    return json.loads(stdout[stdout.index("{"):]) if "{" in stdout else stdout.strip()


@pytest.mark.parametrize("command", ["drain", "login"], ids=["drain", "login"])
@pytest.mark.parametrize("expired", [False, True, "unlinked"], ids=["fresh", "expired", "expired-unlinked"])
def test_drain_skips_busy_jobs_even_if_expired(batch_cli, command, expired):
    busy, ready, start = batch_cli
    if expired:
        (busy / "meta.json").write_text('{"started_at": "2000-01-01T00:00:00+00:00"}')

    with jobs.job_lock(busy):
        if expired == "unlinked":
            (busy / ".job.lock").unlink()
        assert cli_output(start(command)) == {"ready": "processed"}
        assert busy.is_dir()


@pytest.mark.parametrize("outcome", ["removed", "pending", "lock unlinked"])
def test_explicit_process_waits_for_live_without_blocking_another_job(batch_cli, outcome):
    busy, ready, start = batch_cli
    pending, late = outcome == "pending", None
    with jobs.job_lock(busy):
        waiting = start("process", busy, wait_for="busy")
        if outcome == "lock unlinked":
            (busy / ".job.lock").unlink()
            late = start("process", busy, wait_for="busy")
            assert cli_output(start("drain")) == {"ready": "processed"}
            assert not (busy / ".job.lock").exists() and late.poll() is None
        else:
            assert cli_output(start("process", ready)) == "processed"
        assert waiting.poll() is None
        if pending:
            jobs.write_json(busy / "state.json", {"status": "pending"})
        else:
            shutil.rmtree(busy)
    if late:
        assert cli_output(late) == "done-live"
    assert cli_output(waiting) == ("processed" if pending else "done-live")
    assert (busy / "processed").exists() == busy.exists() == pending


@pytest.mark.parametrize("command", ["drain", "login", "process"], ids=["drain", "login", "explicit"])
def test_queue_first_worker_can_finish_both_jobs_during_an_update(batch_cli, command):
    busy, ready, start = batch_cli
    growing = ready.with_name("recovered.recording")
    growing.mkdir()
    (growing / ".job.lock").touch()
    args = [command, ready] if command == "process" else [command]
    with jobs.queue_lock():
        with jobs.job_lock(busy):
            worker = start(*args, wait_for=".lock")
            growing.rename(growing.with_suffix(""))
            shutil.rmtree(busy)
        with jobs.job_lock(ready, blocking=False):
            shutil.rmtree(ready)
    assert cli_output(worker) == ("done-live" if command == "process" else {"recovered": "processed"})
