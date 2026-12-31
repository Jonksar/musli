import contextlib
import fcntl
import html
import json
import os
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest
from mcp import types

from granola_et import asr, cli, config, granola, jobs, live
from granola_et.asr import LanguageVerdict
from granola_et.transcript import MIC, SYSTEM, Segment


@pytest.fixture
def queue(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "QUEUE", tmp_path / "queue")
    monkeypatch.setattr(config, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(jobs, "notify", lambda msg: None)
    config.QUEUE.mkdir()
    return config.QUEUE


def make_job(queue, name="20261210-120000", seconds=3):
    job = queue / name
    job.mkdir()
    rng = np.random.default_rng(0)
    for ch in ("mic", "system"):
        with wave.open(str(job / f"{ch}.wav"), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
            w.writeframes((rng.normal(0, 0.1, 16000 * seconds) * 32767).astype(np.int16).tobytes())
    (job / "meta.json").write_text(json.dumps({
        "id": name, "started_at": "2026-12-10T12:00:00+01:00", "ended_at": "2026-12-10T12:30:00+01:00",
    }))
    return job


class FakeGranola:
    def __init__(self, fail_on_part=None):
        self.calls = []
        self.imported_sources = set()
        self.fail_on_part = fail_on_part

    def import_part(self, args):
        if self.fail_on_part is not None and len(self.calls) == self.fail_on_part:
            self.fail_on_part = None
            raise granola.NotSent("network down")
        self.calls.append(args)
        if "source" in args:
            key = args["source"]["meeting_id"]
            outcome = "already_imported" if key in self.imported_sources else "created"
            self.imported_sources.add(key)
            return {"outcome": outcome, "upload_id": "up_1", "url": "https://notes.granola.ai/d/x"}
        return {"outcome": "appended"}


@pytest.fixture
def estonian(monkeypatch):
    monkeypatch.setattr(asr, "identify", lambda ch: LanguageVerdict("et", [("et", 0.9)], "1/1"))
    monkeypatch.setattr(asr, "transcribe", lambda path, speaker, **kw: [
        Segment(1, 2, "Tere tulemast koosolekule." if speaker == SYSTEM else "Aitäh, alustame.", speaker)
    ] if speaker else [])
    monkeypatch.setattr(granola, "find_title", lambda s, e: "Projekti ülevaade")


@pytest.fixture
def central_european_time(monkeypatch):
    """Job folders are named in local time, so the expected UTC offset depends on the zone."""
    with monkeypatch.context() as m:
        m.setenv("TZ", "Europe/Berlin")
        time.tzset()
        yield
    time.tzset()


def test_estonian_job_imports_once_and_leaves_nothing_behind(queue, estonian, monkeypatch, central_european_time):
    fake = FakeGranola()
    monkeypatch.setattr(granola, "import_part", fake.import_part)
    job = make_job(queue)
    assert jobs.process(job) == "imported"
    assert not job.exists()
    (call,) = fake.calls
    assert call["title"] == "Projekti ülevaade (Estonian transcript)"
    assert call["allow_duplicate"] is True
    assert call["source"] == {"app": config.SOURCE_APP, "meeting_id": "20261210-120000"}
    assert "granola" not in config.SOURCE_APP, "Granola refuses sources named like itself"
    assert call["meeting_started_at"] == "2026-12-10T12:00:00+01:00"
    assert call["transcript"].splitlines() == [
        "Microphone [00:00:01]: Aitäh, alustame.",
        "System audio [00:00:01]: Tere tulemast koosolekule.",
    ]


def test_non_estonian_job_is_skipped_without_import_and_audio_is_deleted(queue, monkeypatch):
    monkeypatch.setattr(asr, "identify", lambda ch: LanguageVerdict("other", [("en", 0.99)], "0/1"))
    monkeypatch.setattr(granola, "import_part", lambda args: pytest.fail("must not import"))
    job = make_job(queue)
    assert jobs.process(job) == "skipped"
    assert not job.exists()


@pytest.mark.parametrize("interrupted", [False, True], ids=["fresh", "interrupted"])
def test_failed_batch_transcription_is_pending_until_retry(queue, estonian, monkeypatch, capsys, interrupted):
    job = make_job(queue)
    if interrupted:
        jobs.write_json(job / "state.json", {"status": "listening"})
    fake = FakeGranola()
    monkeypatch.setattr(granola, "import_part", fake.import_part)

    def fail(*args, **kwargs):
        raise RuntimeError("transcription unavailable")

    with monkeypatch.context() as m:
        m.setattr(asr, "transcribe", fail)
        assert jobs.process(job) == "failed"
    assert cli.main(["status"]) == 0
    assert capsys.readouterr().out.split()[1] == "pending"
    assert jobs.process(job) == "waiting"
    assert jobs.process(job, force=True) == "imported"
    assert len(fake.calls) == 1
    assert not job.exists()


def test_failure_after_transcription_retries_import_without_retranscribing(queue, estonian, monkeypatch):
    fake = FakeGranola(fail_on_part=0)
    monkeypatch.setattr(granola, "import_part", fake.import_part)
    job = make_job(queue)
    assert jobs.process(job) == "failed"
    assert not list(job.glob("*.wav")), "audio is deleted once transcribed"
    assert jobs.process(job) == "waiting", "back-off is respected"
    monkeypatch.setattr(asr, "transcribe", lambda *a, **k: pytest.fail("must not re-transcribe"))
    assert jobs.process(job, force=True) == "imported"
    assert len(fake.calls) == 1


def test_multi_part_import_resumes_after_crash(queue, estonian, monkeypatch):
    lines = [f"Microphone [00:{i // 60:02d}:{i % 60:02d}]: " + "sõna " * 400 for i in range(120)]
    job = make_job(queue)
    (job / "state.json").write_text(json.dumps({"status": "transcribed", "pending": lines}))
    fake = FakeGranola(fail_on_part=2)
    monkeypatch.setattr(granola, "import_part", fake.import_part)
    assert jobs.process(job) == "failed"
    sent_before = len(fake.calls)
    assert jobs.process(job, force=True) == "imported"
    assert "source" in fake.calls[0] and all("source" not in c for c in fake.calls[1:])
    assert all(c["upload_id"] == "up_1" for c in fake.calls[1:])
    assert fake.calls[-1].get("meeting_ended_at") and "more_parts" not in fake.calls[-1]
    assert all(c.get("more_parts") for c in fake.calls[:-1])
    assert "\n".join(c["transcript"] for c in fake.calls).splitlines() == lines
    assert len(fake.calls) > sent_before


def test_missing_sign_in_waits_instead_of_failing(queue, estonian, monkeypatch):
    def needs_login(args):
        raise granola.NeedsLogin("sign in")
    monkeypatch.setattr(granola, "import_part", needs_login)
    job = make_job(queue)
    assert jobs.process(job) == "needs-login"
    state = json.loads((job / "state.json").read_text())
    assert state["status"] == "transcribed" and state.get("attempts") is None


def test_expired_jobs_are_removed(queue):
    job = make_job(queue)
    (job / "meta.json").write_text(json.dumps({"started_at": "2026-11-01T10:00:00+00:00"}))
    assert jobs.expire(job)
    assert not job.exists()


@pytest.mark.parametrize("meta", ['{"id": "20261101-100000", "finalized_reason": "recovered-after-crash"}', "not json"])
def test_a_recovered_recording_expires_by_its_folder_name(queue, meta):
    job = make_job(queue, name="20261101-100000")
    (job / "meta.json").write_text(meta)
    jobs.write_json(job / "state.json", {"status": "pending", "attempts": 9})  # each attempt touches the folder
    assert jobs.expire(job)
    assert not job.exists()


def test_a_recent_recovered_recording_is_kept(queue):
    job = make_job(queue, name=f"{datetime.now() - timedelta(days=6):%Y%m%d-%H%M%S}")
    (job / "meta.json").write_text("{}")
    assert not jobs.expire(job)
    assert job.exists()


def test_a_folder_without_a_time_in_its_name_expires_by_its_age_on_disk(queue):
    job = make_job(queue, name="notes")
    (job / "meta.json").unlink()
    assert not jobs.expire(job)
    old = time.time() - 8 * 86400
    os.utime(job, (old, old))
    assert jobs.expire(job)


def test_drain_checks_expiry_after_waiting_for_the_queue(queue, monkeypatch, clock):
    job = make_job(queue)
    jobs.write_json(job / "meta.json", {"started_at": (jobs._now() - timedelta(days=6, hours=23)).isoformat()})
    queue_lock = jobs.queue_lock

    @contextlib.contextmanager
    def delayed_lock():
        with queue_lock():
            clock(hours=2)
            yield

    monkeypatch.setattr(jobs, "queue_lock", delayed_lock)
    monkeypatch.setattr(jobs, "_process", lambda *a, **k: pytest.fail("expired job reached processing"))
    assert jobs.drain() == {}
    assert not job.exists()


def test_competing_drains_preserve_the_expiry_age_before_lock_creation(queue, monkeypatch):
    job = queue / "notes"
    job.mkdir()
    old = time.time() - 8 * 86400
    os.utime(job, (old, old))
    monkeypatch.setattr(jobs, "_process", lambda *a, **k: pytest.fail("expired job reached _process"))

    competing = Barrier(2, timeout=5)
    flock = fcntl.flock

    def coordinate(fh, operation):
        if fh.name == str(queue / ".lock"):
            competing.wait()
        return flock(fh, operation)

    monkeypatch.setattr(fcntl, "flock", coordinate)
    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(jobs.drain)
        second = workers.submit(jobs.drain)
        assert first.result(timeout=5) == {}
        assert second.result(timeout=5) == {}
    assert not job.exists()


def test_interrupted_drain_cannot_refresh_an_expired_folder(queue, monkeypatch):
    expired = queue / "notes"
    expired.mkdir()
    old = time.time() - 8 * 86400
    os.utime(expired, (old, old))
    ready = queue / "ready"
    ready.mkdir()
    jobs.write_json(ready / "state.json", {"next_attempt": (jobs._now() + timedelta(hours=1)).isoformat()})
    flock = fcntl.flock

    def interrupt(fh, operation):
        if fh.name.endswith("/.job.lock"):
            raise InterruptedError
        return flock(fh, operation)

    with monkeypatch.context() as m:
        m.setattr(fcntl, "flock", interrupt)
        with pytest.raises(InterruptedError):
            jobs.drain()
    assert jobs.drain() == {"ready": "waiting"}
    assert not expired.exists()


def test_process_handles_a_job_removed_before_opening_its_lock(queue, monkeypatch):
    job = queue / "ready"
    job.mkdir()
    job_lock = jobs.job_lock

    def remove_before_lock(path, **kwargs):
        path.rmdir()
        return job_lock(path, **kwargs)

    monkeypatch.setattr(jobs, "job_lock", remove_before_lock)
    assert jobs.process(job) == "done-live"


@pytest.mark.parametrize("error", [BlockingIOError, FileNotFoundError])
def test_drain_propagates_batch_errors(queue, monkeypatch, error):
    (queue / "ready").mkdir()

    def fail(job, force):
        raise error("batch failed")

    monkeypatch.setattr(jobs, "_process", fail)
    with pytest.raises(error, match="batch failed"):
        jobs.drain()


def test_granola_matching_its_own_recording_is_not_success(monkeypatch):
    monkeypatch.setattr(granola, "call", lambda tool, args, interactive=False: '{"outcome": "existing_meeting"}')
    with pytest.raises(RuntimeError, match="existing_meeting"):
        granola.import_part({})


def test_refused_import_keeps_the_job_for_retry(queue, estonian, monkeypatch):
    monkeypatch.setattr(granola, "call", lambda tool, args, interactive=False: '{"outcome": "existing_meeting"}')
    job = make_job(queue)
    assert jobs.process(job) == "failed"
    assert json.loads((job / "state.json").read_text())["pending"], "transcript kept for the retry"


def test_live_parts_hold_back_the_newest_second_and_close_on_final(queue, monkeypatch):
    fake = FakeGranola()
    monkeypatch.setattr(granola, "import_part", fake.import_part)
    monkeypatch.setattr(granola, "find_title", lambda s, e: None)
    job = make_job(queue, name="20261210-120000.recording")
    state = {"status": "live", "pending": ["Microphone [00:00:01]: Üks.", "System audio [00:00:05]: Kaks.",
                                           "Microphone [00:00:05]: Kolm."]}
    jobs.send_lines(job, state, final=False)
    assert [c["transcript"] for c in fake.calls] == ["Microphone [00:00:01]: Üks."]
    assert fake.calls[0]["more_parts"] is True and "meeting_ended_at" not in fake.calls[0]
    assert fake.calls[0]["source"]["meeting_id"] == "20261210-120000"
    assert state["pending"] == ["System audio [00:00:05]: Kaks.", "Microphone [00:00:05]: Kolm."]
    state["pending"].append("System audio [00:00:09]: Neli.")
    jobs.send_lines(job, state, final=True)
    assert fake.calls[1]["upload_id"] == "up_1" and "more_parts" not in fake.calls[1]
    assert fake.calls[1]["transcript"].splitlines()[-1] == "System audio [00:00:09]: Neli."
    assert fake.calls[1]["meeting_ended_at"]
    assert state["status"] == "imported" and state["pending"] == []


class ExpiringGranola:
    """Granola's side of an import, at the MCP call: parts of an upload are refused once it is expired."""

    page = 1000  # characters of a transcript in one answer

    REFUSAL = ("This multi-part import has expired: all parts must be sent within 24 hours of the first part. "
               "Start a new import, without upload_id.")

    def __init__(self):
        self.notes = {}  # upload_id -> lines received
        self.headers = {}  # upload_id -> title and start time
        self.expired = set()
        self.fail_after = None  # drop the connection after this many accepted parts
        self.lose_response_to = None  # accept the first part of this upload, but drop the connection
        self.omit_upload_id_of = None  # accept the first part of this upload, but answer without its id
        self.break_after = None  # accept the first part of this upload, but answer with a server error
        self.offline = None  # raise this while the session is being set up, before any call
        self.refuse_new = None  # answer a first part with this, creating nothing
        self.lookup = None  # answer a search with this, or raise it

    def search(self, args):
        """Every note in range, and Granola's own recording, made in the same second under its own title."""
        since, until = (datetime.fromisoformat(args[k]) for k in ("from_date", "to_date"))
        own = ("Projekti ülevaade", next(iter(self.headers.values()))[1]) if self.headers else None
        notes = [*self.headers.items(), *([("own", own)] if own else [])]
        found = [
            f'<meeting id="{key}" title="{html.escape(title)}" meeting_at="{at}" summary_status="transcript_only" created_at="{at}">\n</meeting>'
            for key, (title, at) in notes if since <= datetime.fromisoformat(at) <= until
        ]
        return (f'<pagination has_more="false" total_count="{len(found)}" completion_status="exhausted" />\n\n'
                f'<meetings_data workspace_name="Test" accessible_meetings="9" count="{len(found)}">\n' + "\n\n".join(found) + "\n</meetings_data>")

    def transcript(self, args):
        (key,) = args["meeting_ids"]
        text = "\n\n".join(line.split(" [")[0] + ": " + line.split("]: ")[1] for line in self.notes[key])
        page = {"meeting_id": key, "total_chars": len(text), "transcript": text[args["offset"] :][: self.page] or None}
        if args["offset"] + self.page < len(text):
            page["next_offset"] = args["offset"] + self.page
        return json.dumps({"meetings": [page]})

    def call(self, tool, args, interactive=False):
        if tool == "search_meetings":
            if isinstance(self.lookup, Exception):
                raise self.lookup
            return self.search(args) if self.lookup is None else self.lookup
        if tool == "get_meeting_transcript":
            return self.transcript(args)
        assert tool == "create_meeting_note_from_transcript"
        if self.fail_after == 0:
            self.fail_after = None
            raise ConnectionError("network down")
        upload = args.get("upload_id")
        if upload in self.expired:
            return self.REFUSAL
        if upload is None:
            if isinstance(self.refuse_new, Exception):
                raise self.refuse_new
            if self.refuse_new is not None:
                return self.refuse_new
            assert args["title"] and args["meeting_started_at"] and args["allow_duplicate"] is True
            upload = f"up_{len(self.notes) + 1}"
            self.notes[upload] = []
            self.headers[upload] = (args["title"], args["meeting_started_at"])
        self.notes[upload] += args["transcript"].splitlines()
        if self.fail_after is not None:
            self.fail_after -= 1
        if self.lose_response_to in (upload, "every upload"):
            raise ConnectionError("connection dropped")
        if self.break_after in (upload, "every upload"):
            return "Internal error"
        if self.omit_upload_id_of in (upload, "every upload"):
            return json.dumps({"outcome": "created"})
        return json.dumps({"outcome": "created", "upload_id": upload, "url": f"https://notes.granola.ai/d/{upload}"})


@pytest.fixture
def expiring(monkeypatch):
    fake = ExpiringGranola()
    monkeypatch.setattr(granola, "call", fake.call)
    monkeypatch.setattr(granola, "find_title", lambda s, e: None)
    return fake


LONG = [f"Microphone [00:{i // 60:02d}:{i % 60:02d}]: " + "sõna " * 400 for i in range(120)]  # three parts


def interrupted_job(queue, fake):
    """A job whose import broke off after the first part, more than 24 hours ago."""
    job = make_job(queue)
    (job / "state.json").write_text(json.dumps({"status": "transcribed", "pending": LONG}))
    fake.fail_after = 1
    assert jobs.process(job) == "failed"
    assert 0 < len(fake.notes["up_1"]) < len(LONG)
    fake.expired.add("up_1")
    return job


def test_expired_import_starts_a_new_note_with_the_whole_transcript(queue, expiring):
    job = interrupted_job(queue, expiring)
    assert jobs.process(job, force=True) == "imported"
    assert expiring.notes["up_2"] == LONG
    assert not job.exists()


def test_expired_import_from_an_older_version_sends_what_is_left(queue, expiring):
    # Older versions did not keep the lines they had sent.
    job = interrupted_job(queue, expiring)
    state = json.loads((job / "state.json").read_text())
    del state["sent"]
    (job / "state.json").write_text(json.dumps(state))
    assert jobs.process(job, force=True) == "imported"
    assert expiring.notes["up_2"] == LONG[len(expiring.notes["up_1"]):]


def test_a_refusal_that_keeps_coming_back_makes_one_new_note_a_day(queue, expiring, monkeypatch):
    job = interrupted_job(queue, expiring)
    expiring.expired.add("up_2")
    for _ in range(3):
        assert jobs.process(job, force=True) == "failed"
    assert set(expiring.notes) == {"up_1", "up_2"}
    tomorrow = datetime.now(timezone.utc) + timedelta(hours=25)
    monkeypatch.setattr(jobs, "_now", lambda: tomorrow)
    assert jobs.process(job, force=True) == "imported"
    assert expiring.notes["up_3"] == LONG


@pytest.mark.parametrize("fault", ["lose_response_to", "omit_upload_id_of"])
def test_an_unconfirmed_new_note_is_not_sent_again_the_same_day(queue, expiring, monkeypatch, fault):
    job = interrupted_job(queue, expiring)
    setattr(expiring, fault, "up_2")
    for _ in range(3):
        assert jobs.process(job, force=True) == "failed"
    assert set(expiring.notes) == {"up_1", "up_2"}
    start = datetime.now(timezone.utc)
    monkeypatch.setattr(jobs, "_now", lambda: start + timedelta(hours=25))
    setattr(expiring, fault, "up_3")
    for _ in range(3):
        assert jobs.process(job, force=True) == "failed"
    assert set(expiring.notes) == {"up_1", "up_2", "up_3"}
    monkeypatch.setattr(jobs, "_now", lambda: start + timedelta(hours=50))
    assert jobs.process(job, force=True) == "imported"
    assert expiring.notes["up_4"] == LONG


NOTHING_CREATED = [granola.NeedsLogin("sign in"), "Too many requests, try again later.", '{"outcome": "existing_meeting"}']


@pytest.mark.parametrize("answer", NOTHING_CREATED)
def test_a_new_note_that_was_not_created_is_tried_again_without_waiting_a_day(queue, expiring, answer):
    job = interrupted_job(queue, expiring)
    expiring.refuse_new = answer
    for _ in range(2):
        assert jobs.process(job, force=True) in ("failed", "needs-login")
    assert set(expiring.notes) == {"up_1"}
    expiring.refuse_new = None
    assert jobs.process(job, force=True) == "imported"
    assert expiring.notes["up_2"] == LONG


@pytest.mark.parametrize("answer", NOTHING_CREATED)
def test_a_refused_retry_of_an_unconfirmed_note_does_not_wait_another_day(queue, expiring, monkeypatch, answer):
    job = interrupted_job(queue, expiring)
    expiring.lose_response_to = "up_2"
    assert jobs.process(job, force=True) == "failed"
    tomorrow = datetime.now(timezone.utc) + timedelta(hours=25)
    monkeypatch.setattr(jobs, "_now", lambda: tomorrow)
    expiring.refuse_new = answer
    assert jobs.process(job, force=True) in ("failed", "needs-login")
    expiring.refuse_new = None
    assert jobs.process(job, force=True) == "imported"
    assert expiring.notes["up_3"] == LONG


@pytest.mark.parametrize("answer", ["", "{}"])
def test_an_answer_that_says_nothing_about_the_new_note_waits_a_day(queue, expiring, answer):
    job = interrupted_job(queue, expiring)
    expiring.refuse_new = answer
    assert jobs.process(job, force=True) == "failed"
    expiring.refuse_new = None
    assert jobs.process(job, force=True) == "failed"
    assert set(expiring.notes) == {"up_1"}


@pytest.fixture
def flagging(monkeypatch):
    """ExpiringGranola behind the MCP session, with every refusal in plain text flagged as a tool error."""
    fake = ExpiringGranola()

    class Session:
        def __init__(self, read, write):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        async def initialize(self):
            if fake.offline:
                raise fake.offline

        async def call_tool(self, tool, args, read_timeout_seconds):
            text = fake.call(tool, args)
            return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=text[:1] not in "{<")

    monkeypatch.setattr(granola, "_provider", lambda interactive: None)
    monkeypatch.setattr(granola, "create_mcp_http_client", lambda auth: contextlib.nullcontext())
    monkeypatch.setattr(granola, "streamable_http_client", lambda url, http_client: contextlib.nullcontext((None, None)))
    monkeypatch.setattr(granola, "ClientSession", Session)
    monkeypatch.setattr(granola, "find_title", lambda s, e: None)
    return fake


def test_an_expiry_flagged_as_a_tool_error_starts_a_new_note(queue, flagging):
    job = interrupted_job(queue, flagging)
    assert jobs.process(job, force=True) == "imported"
    assert flagging.notes["up_2"] == LONG


def test_a_tool_error_after_the_new_note_was_made_does_not_make_another(queue, flagging):
    job = interrupted_job(queue, flagging)
    flagging.break_after = "up_2"
    for _ in range(3):
        assert jobs.process(job, force=True) == "failed"
    assert set(flagging.notes) == {"up_1", "up_2"}


def unconfirmed_yesterday(queue, fake, monkeypatch):
    """A job whose new note never got a confirmed first part, on the day after."""
    job = interrupted_job(queue, fake)
    fake.lose_response_to = "up_2"
    assert jobs.process(job, force=True) == "failed"
    tomorrow = datetime.now(timezone.utc) + timedelta(hours=25)
    monkeypatch.setattr(jobs, "_now", lambda: tomorrow)
    return job


@pytest.mark.parametrize("error, status", [
    (ConnectionError("network down"), "failed"),
    (ExceptionGroup("transport", [ConnectionError("network down")]), "failed"),
    (ExceptionGroup("transport", [granola.NeedsLogin("sign in")]), "needs-login"),
])
def test_a_new_note_that_never_reached_granola_does_not_wait_another_day(queue, flagging, monkeypatch, error, status):
    job = unconfirmed_yesterday(queue, flagging, monkeypatch)
    flagging.offline = error
    assert jobs.process(job, force=True) == status
    if status == "failed":
        assert "network down" in json.loads((job / "state.json").read_text())["last_error"]
    flagging.offline = None
    assert jobs.process(job, force=True) == "imported"
    assert flagging.notes["up_3"] == LONG


def test_a_connection_lost_during_the_call_still_waits_a_day(queue, flagging, monkeypatch):
    job = unconfirmed_yesterday(queue, flagging, monkeypatch)
    flagging.lose_response_to = "up_3"
    for _ in range(3):
        assert jobs.process(job, force=True) == "failed"
    assert set(flagging.notes) == {"up_1", "up_2", "up_3"}


@pytest.fixture
def clock(monkeypatch):
    """Moves the time jobs see: clock(minutes=5) is five minutes later."""
    now = [datetime.now(timezone.utc)]
    monkeypatch.setattr(jobs, "_now", lambda: now[0])

    def forward(**delta):
        now[0] += timedelta(**delta)
    return forward


def fresh_job(queue, lines, title='Plaan & "eelarve" (Estonian transcript)'):
    job = make_job(queue)
    jobs.write_json(job / "state.json", {"status": "transcribed", "title": title, "pending": lines})
    return job


SHORT = LONG[:3]  # one part

UNCONFIRMED = ["lose_response_to", "omit_upload_id_of", "break_after"]


@pytest.mark.parametrize("fault", UNCONFIRMED)
def test_an_unconfirmed_first_part_is_not_sent_again_at_once(queue, flagging, clock, fault):
    job = fresh_job(queue, LONG)
    setattr(flagging, fault, "up_1")
    assert jobs.process(job) == "failed"
    for _ in range(4):
        clock(minutes=1)
        assert jobs.process(job, force=True) == "waiting"
    clock(minutes=5, seconds=59)
    assert jobs.process(job, force=True) == "waiting"
    assert set(flagging.notes) == {"up_1"}
    clock(seconds=1)
    assert jobs.process(job) == "imported", "forced attempts do not put off the lookup"
    assert flagging.notes["up_2"] == LONG


@pytest.mark.parametrize("fault", UNCONFIRMED)
def test_an_import_with_an_unconfirmed_first_part_starts_over_after_ten_minutes(queue, flagging, clock, fault):
    job = fresh_job(queue, LONG)
    setattr(flagging, fault, "up_1")
    assert jobs.process(job) == "failed"
    clock(minutes=11)
    assert jobs.process(job) == "imported"
    assert set(flagging.notes) == {"up_1", "up_2"}
    assert flagging.notes["up_2"] == LONG


def test_a_first_part_that_is_never_confirmed_makes_one_more_note_a_day(queue, expiring, clock):
    job = fresh_job(queue, LONG)
    expiring.lose_response_to = "every upload"
    for hours, notes in [(0, 1), (1, 2), (22, 2), (3, 3), (20, 3), (5, 4)]:
        clock(hours=hours)
        for _ in range(3):
            assert jobs.process(job, force=True) in ("failed", "waiting")
        assert len(expiring.notes) == notes
    expiring.lose_response_to = None
    clock(hours=25)
    assert jobs.process(job, force=True) == "imported"
    assert expiring.notes["up_5"] == LONG


def test_a_process_killed_while_sending_does_not_make_a_second_note_when_it_restarts(queue, expiring, clock, monkeypatch):
    job = fresh_job(queue, LONG)

    def killed(tool, args, interactive=False):
        expiring.call(tool, args)
        raise KeyboardInterrupt
    with monkeypatch.context() as m:
        m.setattr(granola, "call", killed)
        with pytest.raises(KeyboardInterrupt):
            jobs.process(job)
    assert jobs.process(job, force=True) == "waiting"
    assert set(expiring.notes) == {"up_1"}


@pytest.mark.parametrize("fault", ["lose_response_to", "break_after"])
def test_a_whole_transcript_that_arrived_unconfirmed_is_not_imported_twice(queue, flagging, clock, fault):
    job = fresh_job(queue, SHORT)
    setattr(flagging, fault, "up_1")
    assert jobs.process(job) == "failed"
    clock(minutes=11)
    assert jobs.process(job) == "imported"
    assert flagging.notes == {"up_1": SHORT}
    assert not job.exists()


@pytest.mark.parametrize("page", [1000, 23], ids=["one page", "pages that end inside a label"])
@pytest.mark.parametrize("kept", [0, 9])
def test_a_note_without_the_whole_transcript_does_not_count_as_the_import(queue, expiring, clock, kept, page):
    expiring.page = page
    lines = [f"Microphone [00:00:{i:02d}]: Jah." for i in range(10)]
    job = fresh_job(queue, lines)
    expiring.lose_response_to = "up_1"
    assert jobs.process(job) == "failed"
    expiring.notes["up_1"] = lines[:kept]
    clock(minutes=11)
    assert jobs.process(job) == "imported"
    assert expiring.notes["up_2"] == lines


def test_a_note_with_the_same_title_from_another_start_time_is_not_taken_for_the_import(queue, expiring, clock):
    title = "Test (Estonian transcript)"
    job = fresh_job(queue, SHORT, title)
    expiring.headers["other"] = (title, (jobs.job_started(job) - timedelta(seconds=20)).isoformat())
    expiring.notes["other"] = SHORT
    expiring.refuse_new = ConnectionError("connection dropped")
    assert jobs.process(job) == "failed"
    expiring.refuse_new = None
    clock(minutes=11)
    assert jobs.process(job) == "imported"
    assert expiring.notes == {"other": SHORT, "up_2": SHORT}


@pytest.mark.parametrize("recovered", [False, True], ids=["finished", "recovered after a crash"])
def test_a_whole_transcript_is_recognised_after_the_time_zone_changes(
    queue, expiring, clock, monkeypatch, central_european_time, recovered,
):
    job = fresh_job(queue, LONG[:1])
    if recovered:
        jobs.write_json(job / "meta.json", {"id": job.name, "finalized_reason": "recovered-after-crash"})
    expiring.lose_response_to = "up_1"
    assert jobs.process(job) == "failed"
    assert expiring.headers["up_1"][1] == "2026-12-10T12:00:00+01:00"
    with monkeypatch.context() as m:
        m.setenv("TZ", "America/New_York")
        time.tzset()
        clock(minutes=11)
        assert jobs.process(job) == "imported"
    time.tzset()
    assert set(expiring.notes) == {"up_1"}


def test_a_live_first_part_is_recognised_after_the_time_zone_changes(queue, expiring, clock, monkeypatch, central_european_time):
    job = queue / "20261210-120000.recording"
    job.mkdir()
    state = {"status": "live", "title": "Test (Estonian transcript)", "pending": LONG[:]}
    expiring.lose_response_to = "up_1"
    with pytest.raises(ConnectionError):
        jobs.send_lines(job, state, final=False)
    with monkeypatch.context() as m:
        m.setenv("TZ", "America/New_York")
        time.tzset()
        clock(minutes=11)
        jobs.send_lines(job, state, final=False)
    time.tzset()
    assert set(expiring.notes) == {"up_1", "up_2"}
    assert state["restarted_at"], "the second note counts towards the one a day"


def test_a_first_part_lost_on_the_way_is_sent_after_ten_minutes(queue, expiring, clock):
    job = fresh_job(queue, SHORT)
    expiring.refuse_new = ConnectionError("connection dropped")
    assert jobs.process(job) == "failed"
    expiring.refuse_new = None
    assert jobs.process(job, force=True) == "waiting"
    clock(minutes=11)
    assert jobs.process(job, force=True) == "imported"
    assert expiring.notes == {"up_1": SHORT}


def test_a_forced_attempt_during_the_wait_does_not_bring_the_next_one_forward(queue, expiring, clock):
    job = fresh_job(queue, SHORT)
    expiring.refuse_new = ConnectionError("connection dropped")
    assert jobs.process(job) == "failed"
    clock(minutes=10)
    assert jobs.process(job) == "failed", "the second failure backs off for twenty minutes"
    expiring.refuse_new = None
    clock(minutes=1)
    assert jobs.process(job, force=True) == "waiting"
    clock(minutes=18)
    assert jobs.process(job) == "waiting"
    clock(minutes=1)
    assert jobs.process(job) == "imported"
    assert expiring.notes == {"up_1": SHORT}


def test_first_parts_that_granola_does_not_have_are_sent_again_until_one_arrives(queue, expiring, clock):
    job = fresh_job(queue, LONG)
    expiring.refuse_new = ConnectionError("connection dropped")
    for _ in range(4):
        assert jobs.process(job, force=True) == "failed"
        clock(minutes=11)
    expiring.refuse_new = None
    assert jobs.process(job, force=True) == "imported"
    assert expiring.notes == {"up_1": LONG}


def test_a_note_left_by_an_expired_import_is_not_taken_for_the_new_one(queue, expiring, clock):
    lines = [f"Microphone [00:00:{i:02d}]: Jah." for i in range(30)]
    job = make_job(queue)
    state = {"status": "live", "title": "Test (Estonian transcript)", "pending": lines[:]}
    jobs.send_lines(job, state, final=False)
    expiring.expired.add("up_1")
    expiring.refuse_new = ConnectionError("connection dropped")
    with pytest.raises(ConnectionError):
        jobs.send_lines(job, state, final=True)
    expiring.refuse_new = None
    clock(hours=25)
    expiring.lookup = granola.NeedsLogin("sign in")
    jobs.send_lines(job, state, final=True)
    assert expiring.notes == {"up_1": lines[:-1], "up_2": lines}


CUT_SHORT = ('<pagination has_more="true" total_count="40" completion_status="incomplete" />\n'
             '<meetings_data count="0"></meetings_data>')


@pytest.mark.parametrize("answer", [
    ConnectionError("network down"), granola.NotSent("network down"), "Too many requests, try again later.", CUT_SHORT,
    '<pagination has_more="false" /><meetings_data count="1"><note title="in a new format" /></meetings_data>',
    '<pagination has_more="false" total_count="1" completion_status="exhausted" /><meetings_data count="0"></meetings_data>',
    '<pagination has_more="false" total_count="0" completion_status="incomplete" /><meetings_data count="0"></meetings_data>',
])
def test_no_new_note_for_a_day_while_granola_cannot_say_what_it_has(queue, expiring, clock, answer):
    job = fresh_job(queue, SHORT)
    expiring.lose_response_to = "up_1"
    assert jobs.process(job) == "failed"
    expiring.lookup = answer
    for hours in (1, 22):
        clock(hours=hours)
        assert jobs.process(job, force=True) == "failed"
    assert set(expiring.notes) == {"up_1"}
    clock(hours=2)
    assert jobs.process(job, force=True) == "imported"
    assert expiring.notes["up_2"] == SHORT


def test_transcript_pages_that_do_not_advance_are_no_answer(queue, expiring, clock, monkeypatch):
    job = fresh_job(queue, SHORT)
    expiring.lose_response_to = "up_1"
    assert jobs.process(job) == "failed"
    asked = []

    def stuck(args):
        if args["offset"] in asked:
            pytest.fail("asked for the same page twice")
        asked.append(args["offset"])
        return json.dumps({"meetings": [{"transcript": "Microphone: sõna", "next_offset": args["offset"]}]})
    monkeypatch.setattr(expiring, "transcript", stuck)
    clock(minutes=11)
    assert jobs.process(job) == "failed"
    assert set(expiring.notes) == {"up_1"}


def test_a_lookup_without_sign_in_asks_for_sign_in(queue, expiring, clock):
    job = fresh_job(queue, SHORT)
    expiring.lose_response_to = "up_1"
    assert jobs.process(job) == "failed"
    clock(hours=25)
    expiring.lookup = granola.NeedsLogin("sign in")
    assert jobs.process(job, force=True) == "needs-login"
    assert set(expiring.notes) == {"up_1"}


@pytest.mark.parametrize("lines", [SHORT, LONG], ids=["one part", "three parts"])
@pytest.mark.parametrize("answer", NOTHING_CREATED)
def test_a_first_part_that_created_nothing_is_tried_again_at_once(queue, expiring, clock, answer, lines):
    job = fresh_job(queue, lines)
    expiring.refuse_new = answer
    for _ in range(2):
        assert jobs.process(job, force=True) in ("failed", "needs-login")
    expiring.refuse_new = None
    assert jobs.process(job, force=True) == "imported"
    assert expiring.notes == {"up_1": lines}


@pytest.mark.parametrize("answer", NOTHING_CREATED)
def test_a_refused_resend_of_a_part_granola_does_not_have_is_tried_again_at_once(queue, expiring, clock, answer):
    job = fresh_job(queue, SHORT)
    expiring.refuse_new = ConnectionError("connection dropped")
    assert jobs.process(job) == "failed"
    clock(minutes=11)
    expiring.refuse_new = answer
    assert jobs.process(job, force=True) in ("failed", "needs-login")
    expiring.refuse_new = None
    expiring.lookup = ConnectionError("network down")
    assert jobs.process(job, force=True) == "imported"
    assert expiring.notes == {"up_1": SHORT}


def test_a_first_part_that_never_reached_granola_is_tried_again_at_once(queue, flagging, clock):
    job = fresh_job(queue, SHORT)
    flagging.offline = ConnectionError("network down")
    assert jobs.process(job) == "failed"
    flagging.offline = None
    assert jobs.process(job, force=True) == "imported"
    assert flagging.notes == {"up_1": SHORT}


@pytest.mark.parametrize("lookup", [None, ConnectionError("network down")], ids=["lookup works", "lookup fails"])
@pytest.mark.parametrize("answer", NOTHING_CREATED)
def test_a_refused_new_note_after_an_unconfirmed_first_part_is_tried_again_at_once(queue, expiring, clock, answer, lookup):
    job = fresh_job(queue, LONG)
    expiring.lose_response_to = "up_1"
    assert jobs.process(job) == "failed"
    clock(minutes=11)
    expiring.refuse_new = answer
    assert jobs.process(job, force=True) in ("failed", "needs-login")
    expiring.refuse_new = None
    expiring.lookup = lookup
    assert jobs.process(job, force=True) == "imported"
    assert set(expiring.notes) == {"up_1", "up_2"}
    assert expiring.notes["up_2"] == LONG


def live_meeting(queue, clock, monkeypatch, polls=None):
    """Live mode on three transcribed lines and no new sound, in a meeting that ends after `polls` polls."""
    path = make_job(queue, name="20261210-120000.recording")
    meta = (path / "meta.json").read_text()
    (path / "meta.json").unlink()
    jobs.write_json(path / "state.json", {
        "status": "live", "title": "Test (Estonian transcript)", "committed": live.available(path), "pending": SHORT,
    })
    elapsed = [0.0]

    def sleep(seconds):
        elapsed[0] += seconds
        clock(seconds=seconds)
        if polls and elapsed[0] == polls * live.POLL:
            (path / "meta.json").write_text(meta)
            path.rename(queue / "20261210-120000")
    monkeypatch.setattr(live, "time", SimpleNamespace(sleep=sleep, monotonic=lambda: elapsed[0]))
    return path


@pytest.mark.parametrize("fault", UNCONFIRMED)
def test_live_mode_that_never_gets_a_confirmation_makes_one_more_note(queue, flagging, clock, monkeypatch, fault):
    path = live_meeting(queue, clock, monkeypatch)
    setattr(flagging, fault, "every upload")
    assert live.run(path) == "live", "given up after half an hour without new sound"
    assert list(flagging.notes.values()) == [SHORT[:2], SHORT[:2]]


@pytest.mark.parametrize("polls", [12, 90], ids=["ends while waiting", "goes on"])
@pytest.mark.parametrize("fault", UNCONFIRMED)
def test_live_mode_puts_the_whole_transcript_in_the_new_note(queue, flagging, clock, monkeypatch, fault, polls):
    path = live_meeting(queue, clock, monkeypatch, polls)
    setattr(flagging, fault, "up_1")
    assert live.run(path) == "imported"
    assert flagging.notes == {"up_1": SHORT[:2], "up_2": SHORT}


def test_live_mode_logs_a_lost_answer_once_and_not_the_wait_after_it(queue, expiring, clock, monkeypatch, caplog):
    path = live_meeting(queue, clock, monkeypatch, polls=90)
    expiring.lose_response_to = "up_1"
    assert live.run(path) == "imported"
    assert [r.exc_info[0] for r in caplog.records if r.levelname == "ERROR"] == [ConnectionError]


def test_a_folder_renamed_before_the_first_part_is_sent_does_not_delay_it(queue, expiring, clock):
    job = make_job(queue, name="20261210-120000.recording")
    state = {"status": "live", "title": "Test (Estonian transcript)", "pending": SHORT[:]}
    renamed = job.rename(queue / "20261210-120000")
    with pytest.raises(FileNotFoundError):
        jobs.send_lines(job, state, final=True)
    jobs.send_lines(renamed, state, final=True)
    assert expiring.notes == {"up_1": SHORT}


@pytest.mark.parametrize("expired", [False, True], ids=["first note", "new note"])
def test_a_folder_renamed_while_a_first_part_is_refused_does_not_delay_it(queue, expiring, clock, monkeypatch, expired):
    job = make_job(queue, name="20261210-120000.recording")
    renamed = queue / "20261210-120000"
    state = {"status": "live", "title": "Test (Estonian transcript)", "pending": SHORT[:]}
    if expired:
        jobs.send_lines(job, state, final=False)
        expiring.expired.add("up_1")

    def refuse(tool, args, interactive=False):
        if "source" not in args:
            return expiring.call(tool, args)
        job.rename(renamed)
        raise granola.NotSent("network down")
    with monkeypatch.context() as m:
        m.setattr(granola, "call", refuse)
        with pytest.raises(granola.NotSent):
            jobs.send_lines(job, state, final=True)
    jobs.send_lines(renamed, json.loads((renamed / "state.json").read_text()), final=True)
    assert list(expiring.notes.values())[-1] == SHORT


def test_live_mode_goes_on_when_the_folder_is_renamed_while_sign_in_is_missing(queue, expiring, clock, monkeypatch):
    path = live_meeting(queue, clock, monkeypatch)

    def sign_in_missing_once(tool, args, interactive=False):
        if path.exists():
            (path / "meta.json").write_text('{"ended_at": "2026-12-10T12:30:00+01:00"}')
            path.rename(queue / "20261210-120000")
            raise granola.NeedsLogin("sign in")
        return expiring.call(tool, args)
    monkeypatch.setattr(granola, "call", sign_in_missing_once)
    assert live.run(path) == "imported"
    assert expiring.notes == {"up_1": SHORT}
    assert not (queue / "20261210-120000").exists()


def test_a_folder_renamed_during_the_restart_does_not_delay_the_new_note(queue, expiring):
    job = make_job(queue, name="20261210-120000.recording")
    lines = ["Microphone [00:00:01]: Üks.", "Microphone [00:00:05]: Kaks."]
    state = {"status": "live", "pending": list(lines)}
    jobs.send_lines(job, state, final=False)
    expiring.expired.add("up_1")
    renamed = job.rename(queue / "20261210-120000")
    with pytest.raises(FileNotFoundError):
        jobs.send_lines(job, state, final=True)
    jobs.send_lines(renamed, state, final=True)
    assert expiring.notes["up_2"] == lines


def test_a_folder_renamed_once_the_restart_is_saved_does_not_delay_the_new_note(queue, expiring, monkeypatch):
    job = make_job(queue, name="20261210-120000.recording")
    renamed = queue / "20261210-120000"
    state = {"status": "live", "title": "Test (Estonian transcript)", "pending": SHORT[:]}
    jobs.send_lines(job, state, final=False)
    expiring.expired.add("up_1")
    write_json = jobs.write_json

    def rename_after_restart(path, data):
        write_json(path, data)
        if data.get("restarted_at") and job.exists():
            job.rename(renamed)
    monkeypatch.setattr(jobs, "write_json", rename_after_restart)
    with pytest.raises(FileNotFoundError):
        jobs.send_lines(job, state, final=True)
    jobs.send_lines(renamed, state, final=True)
    assert expiring.notes == {"up_1": SHORT[:2], "up_2": SHORT}


def test_live_import_that_expires_mid_meeting_continues_in_a_new_note(queue, expiring):
    job = make_job(queue, name="20261210-120000.recording")
    lines = ["Microphone [00:00:01]: Üks.", "Microphone [00:00:05]: Kaks.", "Microphone [00:00:09]: Kolm."]
    state = {"status": "live", "pending": lines[:2]}
    jobs.send_lines(job, state, final=False)
    expiring.expired.add("up_1")
    state["pending"].append(lines[2])
    jobs.send_lines(job, state, final=False)
    assert expiring.notes["up_2"] == lines[:2]
    jobs.send_lines(job, state, final=True)
    assert expiring.notes["up_2"] == lines
