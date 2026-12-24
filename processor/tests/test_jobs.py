import contextlib
import json
import os
import time
import wave
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from mcp import types

from granola_et import asr, config, granola, jobs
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
            raise ConnectionError("network down")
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

    REFUSAL = ("This multi-part import has expired: all parts must be sent within 24 hours of the first part. "
               "Start a new import, without upload_id.")

    def __init__(self):
        self.notes = {}  # upload_id -> lines received
        self.expired = set()
        self.fail_after = None  # drop the connection after this many accepted parts
        self.lose_response_to = None  # accept the first part of this upload, but drop the connection
        self.omit_upload_id_of = None  # accept the first part of this upload, but answer without its id
        self.break_after = None  # accept the first part of this upload, but answer with a server error
        self.offline = None  # raise this while the session is being set up, before any call
        self.refuse_new = None  # answer a first part with this, creating nothing

    def call(self, tool, args, interactive=False):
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
        self.notes[upload] += args["transcript"].splitlines()
        if self.fail_after is not None:
            self.fail_after -= 1
        if upload == self.lose_response_to:
            raise ConnectionError("connection dropped")
        if upload == self.break_after:
            return "Internal error"
        if upload == self.omit_upload_id_of:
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
    """ExpiringGranola behind the MCP session, with every answer that is not JSON flagged as a tool error."""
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
            return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=not text.startswith("{"))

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
