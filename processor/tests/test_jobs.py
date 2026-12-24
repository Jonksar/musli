import json
import time
import wave

import numpy as np
import pytest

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
