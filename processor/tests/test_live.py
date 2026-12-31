"""Live mode's language decision on a recording that is still growing."""

import wave

import numpy as np
import pytest

from granola_et import asr, audio, granola, jobs, live
from granola_et.transcript import Segment

RATE = audio.RATE


def recording(path, quiet, talk, quiet_after=0):
    """`quiet` seconds of room noise, `talk` seconds of loud half-second bursts, then `quiet_after` of noise."""
    bursts = np.repeat(np.tile([0.1, 0.001], talk), RATE // 2)
    level = np.concatenate([np.full(quiet * RATE, 0.001), bursts, np.full(quiet_after * RATE, 0.001)])
    return write(path, mic=level, system=np.zeros_like(level))


def write(path, **levels):
    """Noise at the given loudness per sample, one WAV per channel."""
    path.mkdir()
    rng = np.random.default_rng(0)
    for channel, level in levels.items():
        pcm = (rng.normal(0, 1, len(level)) * level * 32767).clip(-32767, 32767).astype(np.int16)
        with wave.open(str(path / f"{channel}.wav"), "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
            w.writeframes(pcm.tobytes())
    return path


@pytest.fixture
def decide(monkeypatch):
    monkeypatch.setattr(jobs, "notify", lambda message: None)
    monkeypatch.setattr(asr, "detect_language", lambda clip: ("et", 0.99))

    def run(job, final=False):
        state = {"status": "listening", "committed": 0.0, "pending": []}
        return live._decide_language(job, state, live.available(job), final)

    return run


def test_a_meeting_that_starts_quietly_still_goes_live(tmp_path, decide):
    assert decide(recording(tmp_path / "20261210-120000.recording", quiet=700, talk=200)) == "live"


def test_a_quiet_recording_keeps_listening_until_it_ends(tmp_path, decide):
    job = recording(tmp_path / "20261210-120000.recording", quiet=900, talk=10)
    assert decide(job) == "listening"
    assert decide(job, final=True) == "pending", "the after-the-meeting pass looks at all of it"


def test_speech_older_than_five_minutes_does_not_decide_the_language(tmp_path, decide):
    job = recording(tmp_path / "20261210-120000.recording", quiet=0, talk=200, quiet_after=330)
    assert decide(job) == "listening"


def test_speech_too_thin_to_judge_keeps_listening_until_it_ends(tmp_path, decide):
    second = np.arange(660 * RATE) / RATE
    thin = np.where(second % 4 < 0.6, 0.1, 0.001)
    job = write(tmp_path / "20261210-120000.recording", mic=thin, system=thin)
    assert decide(job) == "listening"
    assert decide(job, final=True) == "pending"


def test_a_start_in_another_language_can_still_go_live(tmp_path, monkeypatch):
    path = recording(tmp_path / "20261210-120000.recording", quiet=0, talk=300)
    growth = {c: (path / f"{c}.wav").read_bytes()[-30 * RATE * 2 :] for c in live.CHANNELS}
    checked = []

    class WentLive(Exception):
        pass

    def identify(channels):
        checked.append((live.available(path), len(channels["mic"]) / RATE))
        return asr.LanguageVerdict("other" if len(checked) == 1 else "et", [], "stub")

    def sleep(seconds):
        if jobs.read_json(path / "state.json")["status"] == "live":
            raise WentLive
        assert live.available(path) < 1200, "never went live"
        for channel, pcm in growth.items():
            with open(path / f"{channel}.wav", "ab") as f:
                f.write(pcm)

    monkeypatch.setattr(jobs, "notify", lambda message: None)
    monkeypatch.setattr(asr, "identify", identify)
    monkeypatch.setattr(asr, "transcribe", lambda clip, speaker, threads: [])
    monkeypatch.setattr(live.time, "sleep", sleep)
    with pytest.raises(WentLive):
        live.run(path)
    assert checked == [(300, 300), (450, 300)], "five-minute probes overlap and skip the intervening polls"


def finalize(path):
    """What the capture app does when the meeting ends."""
    jobs.write_json(path / "meta.json", {"id": jobs.job_id(path)})
    return path.rename(path.with_name(jobs.job_id(path)))


@pytest.fixture
def few_polls(monkeypatch):
    polls = []

    def sleep(seconds):
        polls.append(seconds)
        if len(polls) > 3:
            pytest.fail("live mode kept polling a finished recording")

    monkeypatch.setattr(live.time, "sleep", sleep)


def test_a_rename_during_the_language_check_hands_the_job_over(tmp_path, monkeypatch, few_polls):
    path = recording(tmp_path / "20261210-120000.recording", quiet=0, talk=150)
    jobs.write_json(path / "meta.json", {"id": "20261210-120000"})

    def identify(channels):
        if path.exists():
            finalize(path)
        return asr.LanguageVerdict("other", [], "stub")

    monkeypatch.setattr(asr, "identify", identify)
    assert live.run(path) == "pending"
    assert jobs.read_json(tmp_path / "20261210-120000" / "state.json")["status"] == "pending"


def test_a_rename_between_the_channels_does_not_judge_the_microphone_alone(tmp_path, monkeypatch, few_polls):
    path = recording(tmp_path / "20261210-120000.recording", quiet=0, talk=150)
    read_range = audio.read_range

    def read_then_rename(wav, start, end):
        samples = read_range(wav, start, end)
        if path.exists():
            finalize(path)
        return samples

    monkeypatch.setattr(jobs, "notify", lambda message: None)
    monkeypatch.setattr(audio, "read_range", read_then_rename)
    monkeypatch.setattr(asr, "identify", lambda channels: asr.LanguageVerdict("other" if len(channels) == 2 else "et", [], "stub"))
    monkeypatch.setattr(asr, "transcribe", lambda clip, speaker, threads: [])
    assert live.run(path) == "pending"


def test_a_rename_while_closing_a_silent_recording_still_ends_it(tmp_path, monkeypatch, few_polls):
    path = recording(tmp_path / "20261210-120000.recording", quiet=20, talk=0)
    jobs.write_json(path / "state.json", {"status": "live", "committed": 20.0, "pending": []})
    jobs.write_json(path / "meta.json", {"id": "20261210-120000"})

    def send_lines(job, state, final):
        if path.exists():
            finalize(path)

    monkeypatch.setattr(jobs, "send_lines", send_lines)
    assert live.run(path) == "skipped"
    assert not (tmp_path / "20261210-120000").exists()


def test_a_rename_during_a_piece_keeps_both_sides(tmp_path, monkeypatch, few_polls):
    level = np.concatenate([np.repeat(np.tile([0.1, 0.001], 14), RATE // 2), np.full(26 * RATE, 0.001)])
    path = write(tmp_path / "20261210-120000.recording", mic=level, system=level)
    jobs.write_json(path / "state.json", {"status": "live", "committed": 0.0, "pending": []})
    sent = []

    def transcribe(clip, speaker, threads):
        if path.exists():
            finalize(path)
        text = "Tere hommikust" if speaker == live.CHANNELS["mic"] else "Alustame koosolekut"
        return [Segment(1.0, 2.0, text, speaker)]

    monkeypatch.setattr(jobs, "ensure_title", lambda job, state: state.update(title="Test"))
    monkeypatch.setattr(asr, "transcribe", transcribe)
    monkeypatch.setattr(granola, "import_part", lambda args: sent.append(args["transcript"]) or {"upload_id": "u", "url": "n"})
    assert live.run(path) == "imported"
    note = "\n".join(sent)
    assert note.count("Tere hommikust") == 1
    assert note.count("Alustame koosolekut") == 1


def test_a_rename_just_before_closing_does_not_close_the_note_early(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(granola, "import_part", lambda args: sent.append(args) or {"upload_id": "u"})
    state = {"status": "live", "committed": 20.0, "pending": ["[00:00:01] Tere"], "parts_sent": 1, "upload_id": "u", "title": "Test"}
    with pytest.raises(FileNotFoundError):
        live.finish(tmp_path / "20261210-120000.recording", state)
    assert not sent


def test_a_long_quiet_start_is_caught_up_without_waiting(tmp_path, monkeypatch):
    path = recording(tmp_path / "20261210-120000.recording", quiet=700, talk=200)
    sent = []

    class Polled(Exception):
        pass

    def sleep(seconds):
        raise Polled

    def transcribe(clip, speaker, threads):
        return [Segment(1.0, 2.0, "Tere hommikust", speaker), Segment(9.0, 10.0, "Alustame koosolekut", speaker)]

    monkeypatch.setattr(jobs, "notify", lambda message: None)
    monkeypatch.setattr(jobs, "ensure_title", lambda job, state: state.update(title="Test"))
    monkeypatch.setattr(asr, "detect_language", lambda clip: ("et", 0.99))
    monkeypatch.setattr(asr, "transcribe", transcribe)
    monkeypatch.setattr(granola, "import_part", lambda args: sent.append(args) or {"upload_id": "u", "url": "n"})
    monkeypatch.setattr(live.time, "sleep", sleep)
    with pytest.raises(Polled):
        live.run(path)
    assert sent and "Tere hommikust" in sent[0]["transcript"]
