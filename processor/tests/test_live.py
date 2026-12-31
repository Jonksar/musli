"""Live mode's language decision on a recording that is still growing."""

import wave
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from granola_et import asr, audio, config, granola, jobs, live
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


@pytest.mark.parametrize("speech_per_clip", [0, 5], ids=["quiet", "five-seconds-per-thirty"])
def test_sparse_audio_keeps_listening_then_skips_without_import(tmp_path, monkeypatch, note, speech_per_clip):
    monkeypatch.setattr(config, "QUEUE", tmp_path)
    path = tmp_path / "20261210-120000.recording"
    path.mkdir()
    clip = np.full(30 * RATE, -0.001, dtype=np.float32)
    clip[:speech_per_clip * RATE] = -0.1
    if speech_per_clip:
        clip[RATE] = -0.9
    for channel in ("mic", "system"):
        audio.write_samples(np.tile(clip, 22), path / f"{channel}.wav")

    def close(seconds):
        assert jobs.read_json(path / "state.json")["status"] == "listening"
        finalize(path)

    monkeypatch.setattr(asr, "detect_language", lambda clip: pytest.fail("no clip exceeds 20% speech"))
    monkeypatch.setattr(live.time, "sleep", close)
    assert live.run(path) == "pending"
    job = path.with_name(jobs.job_id(path))
    assert jobs.process(job) == "skipped"
    assert not note and not job.exists()


@pytest.fixture
def note(monkeypatch):
    lines = []
    closed = False

    def detect_language(clip):
        return ("et" if audio.load(clip).min() < -0.05 else "en", 0.99)

    def transcribe(clip, speaker, **kwargs):
        samples = audio.load(clip)
        segments = []
        for i in np.flatnonzero(np.abs(samples) > 0.5):
            text = "Hello" if samples[i] > 0 else "Tere"
            segments.append(Segment(i / RATE, i / RATE + 1, text, speaker))
        return segments

    def import_part(args):
        nonlocal closed
        if closed:
            pytest.fail("a part followed the end of the transcript")
        if lines and args.get("upload_id") != "u":
            pytest.fail("the next part must continue the same note")
        closed = "meeting_ended_at" in args
        if closed:
            if not args["meeting_ended_at"] or "more_parts" in args:
                pytest.fail("the last part must carry only the end time")
        elif args.get("more_parts") is not True:
            pytest.fail("an intermediate part must leave the transcript open")
        lines.extend(args["transcript"].splitlines())
        return {"url": "n"} if closed else {"upload_id": "u", "url": "n"}

    monkeypatch.setattr(jobs, "notify", lambda message: None)
    monkeypatch.setattr(jobs, "ensure_title", lambda job, state: state.update(title="Test"))
    monkeypatch.setattr(asr, "detect_language", detect_language)
    monkeypatch.setattr(asr, "transcribe", transcribe)
    monkeypatch.setattr(granola, "import_part", import_part)
    yield lines
    assert not lines or closed


@pytest.mark.parametrize(("opening", "second", "timestamp"), [(120, 270, "00:02:10"), (300, 450, "00:05:10")],
                         ids=["early-verdict", "full-window"])
def test_live_note_keeps_both_languages_at_their_original_times(tmp_path, monkeypatch, note, opening, second, timestamp):
    path = tmp_path / "20261210-120000.recording"
    path.mkdir()
    bursts = np.repeat(np.tile([0.1, 0.001], 150), RATE // 2)
    mic = np.zeros(opening * RATE)
    mic[:120 * RATE] = bursts[:120 * RATE]
    mic[int(10.25 * RATE)] = 0.9
    audio.write_samples(mic, path / "mic.wav")
    audio.write_samples(np.zeros_like(mic), path / "system.wav")
    system = (-bursts * 32767).astype(np.int16)
    system[int(10.25 * RATE)] = -30000
    growth = iter(np.split(system, 5))
    checked = []
    identify_language = asr.identify

    def identify(channels):
        verdict = identify_language(channels)
        lengths = {len(samples) / RATE for samples in channels.values()}
        checked.append((live.available(path), lengths, verdict.language))
        return verdict

    def sleep(seconds):
        chunk = next(growth, None)
        if chunk is None:
            assert note == ["Microphone [00:00:10]: Hello"]
            finalize(path)
            return
        with (path / "system.wav").open("ab") as f:
            f.write(chunk.tobytes())
        with (path / "mic.wav").open("ab") as f:
            f.write(bytes(chunk.nbytes))

    monkeypatch.setattr(asr, "identify", identify)
    monkeypatch.setattr(live.time, "sleep", sleep)
    assert live.run(path) == "imported"
    assert checked == [(opening, {opening}, "other"), (second, {min(second, 300)}, "et")]
    assert note == ["Microphone [00:00:10]: Hello", f"System audio [{timestamp}]: Tere"]


def finalize(path):
    """What the capture app does when the meeting ends."""
    jobs.write_json(path / "meta.json", {"id": jobs.job_id(path)})
    return path.rename(path.with_name(jobs.job_id(path)))


@pytest.mark.parametrize("talk", [600, 150], ids=["negative-close", "quiet-close"])
def test_completed_live_scan_leaves_only_the_whole_recording_vote(tmp_path, monkeypatch, few_polls, talk):
    monkeypatch.setattr(config, "QUEUE", tmp_path)
    path = finalize(recording(tmp_path / "20261210-120000.recording", quiet=0, talk=talk, quiet_after=600 - talk))
    clips = []

    def detect_language(clip):
        clips.append(audio.available_seconds(clip))
        return "en", 0.99

    monkeypatch.setattr(asr, "detect_language", detect_language)
    assert live.run(path) == "pending"
    clips.clear()
    assert jobs.process(path) == "skipped"
    assert clips == [30, 30, 30, 30]
    assert not path.exists()


def test_whole_recording_vote_combines_speech_over_five_minutes_apart(tmp_path, monkeypatch, note, few_polls):
    monkeypatch.setattr(config, "QUEUE", tmp_path)
    path = tmp_path / "20261210-120000.recording"
    path.mkdir()
    bursts = np.repeat(np.tile([-0.1, -0.001], 80), RATE // 2)
    mic = np.concatenate([bursts, np.zeros(440 * RATE), bursts])
    mic[int(10.25 * RATE)] = mic[int(530.25 * RATE)] = -0.9
    audio.write_samples(mic, path / "mic.wav")
    job = finalize(path)
    assert live.run(job) == "pending"
    assert jobs.process(job) == "imported"
    assert note == ["Microphone [00:00:10]: Tere", "Microphone [00:08:50]: Tere"]


@pytest.mark.parametrize("handoff", ["growing", "final", "stalled", "pending", "read-error", "asr-error"],
                         ids=["late-poll", "late-close", "batch-recovery", "pending-recovery", "header-read-failure", "asr-retry"])
def test_overdue_window_finds_speech_the_whole_recording_misses(tmp_path, monkeypatch, note, few_polls, handoff):
    monkeypatch.setattr(config, "QUEUE", tmp_path)
    path = tmp_path / "20261210-120000.recording"
    path.mkdir()
    other = np.repeat(np.tile([0.1, 0.1, 0.1, 0.001], 150), RATE // 4)
    et = np.repeat(np.tile([-0.1, -0.001], 150), RATE // 2)
    mic = np.concatenate([other, np.zeros(150 * RATE), et, other, other]).astype(np.float32)
    mic[int(10.25 * RATE)] = 0.9
    mic[int(310.25 * RATE)] = -0.9
    assert asr.identify({"mic": mic}).language == "other"
    audio.write_samples(mic[:300 * RATE], path / "mic.wav")

    def sleep(seconds):
        if live.available(path) == 300:
            audio.write_samples(mic, path / "mic.wav")
            if handoff == "growing":
                return
        if handoff == "growing":
            assert note == ["Microphone [00:00:10]: Hello"]
        finalize(path)

    if handoff == "read-error":
        audio.write_samples(mic, path / "mic.wav")
        read_range = audio.read_range

        def fail_open(*args):
            raise OSError("temporary WAV read failure")

        def fail_once(wav, start, end):
            if (start, end) == (150, 450):
                monkeypatch.setattr(audio, "read_range", read_range)
                with monkeypatch.context() as patch:
                    patch.setattr(audio, "open", fail_open, raising=False)
                    return read_range(wav, start, end)
            return read_range(wav, start, end)

        monkeypatch.setattr(audio, "read_range", fail_once)
        assert live.run(finalize(path)) == "imported"
    elif handoff in ("pending", "asr-error"):
        jobs.write_json(path / "state.json", {"status": "pending"})
        audio.write_samples(mic, path / "mic.wav")
        job = finalize(path)
        if handoff == "asr-error":
            def unavailable(*args, **kwargs):
                raise RuntimeError("transcription unavailable")

            with monkeypatch.context() as patch:
                patch.setattr(asr, "transcribe", unavailable)
                assert jobs.process(job) == "failed"
            assert jobs.read_json(job / "state.json")["language"] == "et"
        assert jobs.process(job, force=handoff == "asr-error") == "imported"
    elif handoff == "stalled":
        now = 0

        def stall(seconds):
            nonlocal now
            now += 1801

        monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: now, sleep=stall))
        assert live.run(path) == "listening"
        audio.write_samples(mic, path / "mic.wav")
        assert jobs.process(finalize(path)) == "imported"
    else:
        monkeypatch.setattr(live.time, "sleep", sleep)
        assert live.run(path) == "imported"
    assert note == ["Microphone [00:00:10]: Hello", "Microphone [00:05:10]: Tere"]


def test_early_quiet_poll_preserves_the_first_full_language_window(tmp_path, monkeypatch, note):
    path = tmp_path / "20261210-120000.recording"
    path.mkdir()
    mic = np.zeros(750 * RATE, dtype=np.float32)
    mic[:106 * RATE] = np.repeat(np.tile([-0.1, -0.001], 106), RATE // 2)
    mic[290 * RATE:300 * RATE] = np.repeat(np.tile([-0.1] * 4 + [-0.001], 10), RATE // 5)
    mic[300 * RATE:] = np.repeat(np.tile([0.1, 0.1, 0.1, 0.001], 450), RATE // 4)
    mic[int(10.25 * RATE)] = -0.9
    mic[int(310.25 * RATE)] = 0.9
    assert asr.identify({"mic": mic[:290 * RATE]}).language is None
    assert asr.identify({"mic": mic}).language == "other"
    audio.write_samples(mic[:290 * RATE], path / "mic.wav")

    def sleep(seconds):
        if live.available(path) == 290:
            audio.write_samples(mic, path / "mic.wav")
        else:
            assert note == ["Microphone [00:00:10]: Tere"]
            finalize(path)

    monkeypatch.setattr(live.time, "sleep", sleep)
    assert live.run(path) == "imported"
    assert note == ["Microphone [00:00:10]: Tere", "Microphone [00:05:10]: Hello"]


@pytest.mark.parametrize("silent", ["mic", "system"], ids=["silent-mic", "silent-system"])
@pytest.mark.parametrize("process", [live.run, jobs.process], ids=["live", "batch"])
def test_silent_partial_channel_does_not_outvote_two_of_four_clips(tmp_path, monkeypatch, note, few_polls, silent, process):
    monkeypatch.setattr(config, "QUEUE", tmp_path)
    path = tmp_path / "20261210-120000.recording"
    path.mkdir()
    speech = np.zeros(450 * RATE, dtype=np.float32)
    speech[:120 * RATE] = np.repeat(np.tile([0.1, 0.1, 0.1, 0.001], 120), RATE // 4)
    speech[330 * RATE:] = np.repeat(np.tile([0.1, 0.001], 120), RATE // 2)
    speech[330 * RATE:390 * RATE] *= -1
    speech[int(340.25 * RATE)] = -0.9
    active, speaker = ("system", "System audio") if silent == "mic" else ("mic", "Microphone")
    audio.write_samples(speech, path / f"{active}.wav")
    audio.write_samples(np.zeros(165 * RATE), path / f"{silent}.wav")
    assert process(finalize(path)) == "imported"
    assert note == [f"{speaker} [00:05:40]: Tere"]


@pytest.mark.parametrize("longer", ["mic", "system"], ids=["mic-tail", "system-tail"])
@pytest.mark.parametrize("recover", [False, True], ids=["final-probe", "resume-live"])
def test_final_note_includes_speech_after_the_other_channel_ends(tmp_path, monkeypatch, note, few_polls, longer, recover):
    monkeypatch.setattr(config, "QUEUE", tmp_path)
    path = tmp_path / "20261210-120000.recording"
    path.mkdir()
    short = np.repeat(np.tile([0.1, 0.001], 16), RATE // 2)[:15 * RATE + 1]
    short[int(2.25 * RATE)] = 0.9
    tail = np.repeat(np.tile([-0.1, -0.001], 150), RATE // 2)
    long = np.concatenate([np.zeros(210 * RATE), tail])
    long[int(310.25 * RATE)] = -0.9
    shorter = "system" if longer == "mic" else "mic"
    audio.write_samples(short, path / f"{shorter}.wav")
    audio.write_samples(long, path / f"{longer}.wav")
    assert live.available(path) == len(short) / RATE
    if recover:
        jobs.write_json(path / "state.json", {"status": "live", "committed": 0.0, "pending": []})
        assert jobs.process(finalize(path)) == "imported"
    else:
        assert live.run(finalize(path)) == "imported"
    speakers = {"mic": "Microphone", "system": "System audio"}
    assert note == [f"{speakers[shorter]} [00:00:02]: Hello", f"{speakers[longer]} [00:05:10]: Tere"]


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


@pytest.mark.parametrize("phase", ["language", "transcription"])
def test_rename_between_channels_keeps_both_markers_at_their_original_times(tmp_path, monkeypatch, few_polls, note, phase):
    path = tmp_path / "20261210-120000.recording"
    path.mkdir()
    mic = np.repeat(np.tile([0.1, 0.001], 150), RATE // 2)
    system = -mic
    mic[int(2.25 * RATE)] = 0.9
    system[int(11.25 * RATE)] = -0.9
    audio.write_samples(mic, path / "mic.wav")
    audio.write_samples(system, path / "system.wav")
    identify = asr.identify

    def check_channels(channels):
        if set(channels) != {"mic", "system"}:
            pytest.fail("language detection received a partial recording")
        if channels["mic"][int(2.25 * RATE)] < 0.8 or channels["system"][int(11.25 * RATE)] > -0.8:
            pytest.fail("language detection received the wrong channel audio")
        return identify(channels)

    module, name = (audio, "read_range") if phase == "language" else (asr, "transcribe")
    original = getattr(module, name)

    def rename_after_first_channel(*args, **kwargs):
        result = original(*args, **kwargs)
        if path.exists():
            finalize(path)
        return result

    monkeypatch.setattr(module, name, rename_after_first_channel)
    monkeypatch.setattr(asr, "identify", check_channels)
    assert live.run(path) == "imported"
    assert note == ["Microphone [00:00:02]: Hello", "System audio [00:00:11]: Tere"]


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


def test_a_rename_just_before_closing_does_not_close_the_note_early(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(granola, "import_part", lambda args: sent.append(args) or {"upload_id": "u"})
    state = {"status": "live", "committed": 20.0, "pending": ["[00:00:01] Tere"], "parts_sent": 1, "upload_id": "u", "title": "Test"}
    with pytest.raises(FileNotFoundError):
        live.finish(tmp_path / "20261210-120000.recording", state)
    assert not sent


@pytest.mark.parametrize(("final", "success"), [(False, False), (True, False), (False, True)])
def test_stalled_audio_releases_the_lock_after_slow_asr(tmp_path, monkeypatch, final, success):
    path = recording(tmp_path / "20261210-120000.recording", quiet=0, talk=120)
    job = finalize(path) if final else path
    jobs.write_json(job / "state.json", {"status": "live"})
    elapsed = 0

    def transcribe(clip, speaker, **kwargs):
        nonlocal elapsed
        if elapsed:
            pytest.fail("retried transcription after 31 minutes without growth")
        elapsed += 1860
        if success:
            return [Segment(1, 2, "Tere", speaker)]
        raise RuntimeError("transcription failed")

    monkeypatch.setattr(asr, "transcribe", transcribe)
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=lambda seconds: None))
    assert live.run(job) == "live"
    with jobs.job_lock(job, blocking=False):
        assert elapsed == 1860
        if success:
            assert jobs.read_json(job / "state.json")["pending"] == ["Microphone [00:00:01]: Tere"]


@pytest.mark.parametrize("status", ["listening", "live"])
def test_unreadable_audio_releases_the_job_for_expiry(tmp_path, monkeypatch, status):
    monkeypatch.setattr(config, "QUEUE", tmp_path)
    job = finalize(recording(tmp_path / "20261210-120000.recording", quiet=1, talk=0))
    jobs.write_json(job / "state.json", {"status": status})
    monkeypatch.setattr(jobs, "_now", lambda: jobs.job_started(job) + timedelta(days=8))
    elapsed = 0

    def unreadable(*args):
        raise OSError("WAV unavailable")

    def sleep(seconds):
        nonlocal elapsed
        assert elapsed <= 1800, "an unreadable WAV kept the job locked past the stall deadline"
        assert jobs.drain() == {} and job.exists()
        elapsed += 901

    monkeypatch.setattr(audio, "open", unreadable, raising=False)
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=sleep))
    assert live.run(job) == status
    assert elapsed > 1800
    assert jobs.drain() == {}
    assert not job.exists()


@pytest.mark.parametrize("failure", [None, ConnectionError, granola.NeedsLogin, granola.NotSent],
                         ids=["confirmed", "lost-response", "needs-login", "not-sent"])
def test_a_long_quiet_start_is_caught_up_without_waiting(tmp_path, monkeypatch, note, failure):
    path = tmp_path / "20261210-120000.recording"
    path.mkdir()
    bursts = np.repeat(np.tile([-0.1, -0.001], 240), RATE // 2)
    mic = np.concatenate([np.zeros(700 * RATE), bursts])
    for second in (710, 810, 861, 920):
        mic[int((second + 0.25) * RATE)] = -0.9
    expected = [f"Microphone [{stamp}]: Tere" for stamp in ("00:11:50", "00:13:30", "00:14:21")]
    started = jobs._now()
    elapsed = 300
    monkeypatch.setattr(jobs, "_now", lambda: started + timedelta(seconds=elapsed))
    import_part = granola.import_part

    def fail_upload(args):
        grow(940)
        monkeypatch.setattr(granola, "import_part", import_part)
        raise failure("first upload failed")

    def find_imports(title, started):
        if elapsed < 880 + 600:
            pytest.fail("looked up the first part before ten minutes elapsed")
        return []

    if failure:
        expected.append("Microphone [00:15:20]: Tere")
        monkeypatch.setattr(granola, "import_part", fail_upload)
        monkeypatch.setattr(granola, "find_imports", find_imports)

    def grow(end):
        audio.write_samples(mic[:end * RATE], path / "mic.wav")
        audio.write_samples(np.zeros(end * RATE), path / "system.wav")

    grow(elapsed)
    growth = iter([600, 700, 880])

    def sleep(seconds):
        nonlocal elapsed
        end = next(growth, None)
        if end:
            elapsed = end
            grow(end)
            return
        state = jobs.read_json(path / "state.json")
        assert live.available(path) - state["committed"] < 25
        if failure:
            assert not note
            assert bool(state.get("unconfirmed")) == (failure is ConnectionError)
            assert state["pending"] == expected
            elapsed += 600
        else:
            assert note == expected[:-1]
        finalize(path)

    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=sleep))
    assert live.run(path) == "imported"
    assert note == expected


@pytest.mark.parametrize("failure", ["lookup", "first", "later", "login"])
def test_delivery_recovers_while_audio_keeps_growing(tmp_path, monkeypatch, note, failure):
    path = tmp_path / "20261210-120000.recording"
    path.mkdir()
    block = np.repeat(np.tile([-0.1, -0.001], 60), RATE // 2)
    block[int(5.25 * RATE)] = block[int(35.25 * RATE)] = -0.9
    audio.write_samples(np.tile(block, 2), path / "mic.wav")
    jobs.write_json(path / "state.json", {"status": "live", "committed": 0.0, "pending": []})
    started = jobs._now()
    elapsed = 0
    transcribe = asr.transcribe
    import_part = granola.import_part
    uploads, lookups, notifications = [], [], []

    def transcribe_while_growing(*args, **kwargs):
        nonlocal elapsed
        if path.exists() and elapsed < 840:
            elapsed += 60
            with (path / "mic.wav").open("ab") as wav:
                wav.write((block * 32767).astype("<i2").tobytes())
        return transcribe(*args, **kwargs)

    def upload(args):
        uploads.append(elapsed)
        if len(uploads) == 1:
            if failure == "lookup":
                raise ConnectionError("lost first response")
            if failure == "login":
                raise granola.NeedsLogin("sign in")
            if failure == "first":
                raise granola.NotSent("offline")
        if failure == "later" and len(uploads) == 2:
            raise ConnectionError("later part failed")
        if len(uploads) == (3 if failure == "later" else 2):
            if not path.exists() or live.available(path) - jobs.read_json(path / "state.json")["committed"] < 25:
                pytest.fail("delivery waited for catch-up to finish")
        return import_part(args)

    def find_imports(title, started):
        lookups.append(elapsed)
        if len(lookups) == 1:
            raise ConnectionError("lookup failed")
        return []

    def sleep(seconds):
        assert elapsed == 840 and note
        finalize(path)

    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: elapsed, sleep=sleep))
    monkeypatch.setattr(jobs, "_now", lambda: started + timedelta(seconds=elapsed))
    monkeypatch.setattr(jobs, "notify", lambda message: notifications.append(elapsed))
    monkeypatch.setattr(asr, "transcribe", transcribe_while_growing)
    monkeypatch.setattr(granola, "import_part", upload)
    monkeypatch.setattr(granola, "find_imports", find_imports)
    assert live.run(path) == "imported"
    assert lookups == ([660, 720] if failure == "lookup" else [])
    assert notifications == ([60] if failure == "login" else [])
    assert note == [f"Microphone [00:{minute:02d}:{second}]: Tere" for minute in range(16) for second in ("05", "35")]


def marked_audio(tmp_path, duration, markers):
    path = tmp_path / "20261210-120000.recording"
    path.mkdir()
    mic = np.repeat(np.tile([-0.1, -0.001], duration), RATE // 2)
    for second in markers:
        mic[int((second + 0.25) * RATE)] = -0.9
    audio.write_samples(mic, path / "mic.wav")
    return path


@pytest.mark.parametrize("mode", ["growing", "final", "recovered"])
def test_slow_catch_up_confirms_at_ten_minutes_and_closes_only_the_last_part(tmp_path, monkeypatch, note, mode):
    monkeypatch.setattr(config, "QUEUE", tmp_path)
    duration = 240 if mode == "growing" else 960
    markers = [10, 20, 150, 220] if mode == "growing" else [10, 20, 150, 220, 640, 940]
    path = marked_audio(tmp_path, duration, markers)
    jobs.write_json(path / "state.json", {"status": "live", "committed": 0.0, "pending": []})
    job = path if mode == "growing" else finalize(path)
    now = jobs._now()
    transcribe = asr.transcribe
    import_part = granola.import_part
    attempts = []
    lookups = []

    def slow_transcription(*args, **kwargs):
        nonlocal now
        now += timedelta(minutes=5)
        return transcribe(*args, **kwargs)

    def upload(args):
        attempts.append((now, args))
        if len(attempts) == 1:
            raise ConnectionError("lost first response")
        return import_part(args)

    def find_imports(title, started):
        lookups.append(now - attempts[0][0])
        if jobs.read_json(job / "state.json")["committed"] >= duration - 25:
            pytest.fail("confirmation waited for the backlog to finish")
        return []

    def sleep(seconds):
        if mode != "growing" or not path.exists():
            pytest.fail("caught-up audio should finish without another poll")
        finalize(path)

    monkeypatch.setattr(jobs, "_now", lambda: now)
    monkeypatch.setattr(asr, "transcribe", slow_transcription)
    monkeypatch.setattr(granola, "import_part", upload)
    monkeypatch.setattr(granola, "find_imports", find_imports)
    monkeypatch.setattr(live.time, "sleep", sleep)
    process = jobs.process if mode == "recovered" else live.run
    assert process(job) == "imported"
    assert lookups == [timedelta(minutes=10)]
    assert len(attempts) >= 3
    assert all(args["more_parts"] for _, args in attempts[:-1])
    assert attempts[-1][1]["meeting_ended_at"]
    assert note == [f"Microphone [00:{s // 60:02d}:{s % 60:02d}]: Tere" for s in markers]


@pytest.mark.parametrize("drain", [False, True], ids=["process", "drain"])
@pytest.mark.parametrize("failure", ["first", "later", "login", "lookup", "lost-response"])
def test_batch_catch_up_commits_remaining_audio_before_backoff(tmp_path, monkeypatch, note, drain, failure):
    monkeypatch.setattr(config, "QUEUE", tmp_path)
    job = finalize(marked_audio(tmp_path, 650, [10, 20, 310, 640]))
    started = jobs.job_started(job)
    elapsed = 600
    state = {"status": "live", "committed": 0.0, "pending": [], "title": "Test"}
    if failure == "lookup":
        state["unconfirmed"] = {"sent_at": started.isoformat(), "meeting_started_at": started.isoformat(), "whole": False}
    if failure == "lost-response":
        state["attempts"] = 1
    jobs.write_json(job / "state.json", state)
    transcribe = asr.transcribe
    import_part = granola.import_part
    failed = []

    def slow_transcription(*args, **kwargs):
        nonlocal elapsed
        elapsed += 300 if failure == "lost-response" else 60
        return transcribe(*args, **kwargs)

    def fail_once(*args):
        failed.append(elapsed)
        if failure == "login":
            raise granola.NeedsLogin("sign in")
        if failure == "lost-response":
            raise ConnectionError("lost first response")
        raise granola.NotSent("offline")

    def upload(args):
        if failure == "later" and not note:
            return import_part(args)
        return fail_once(args)

    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: elapsed))
    monkeypatch.setattr(jobs, "_now", lambda: started + timedelta(seconds=elapsed))
    monkeypatch.setattr(asr, "transcribe", slow_transcription)
    monkeypatch.setattr(granola, "find_imports", lambda *args: [])
    with monkeypatch.context() as patch:
        if failure == "lookup":
            patch.setattr(granola, "find_imports", fail_once)
        else:
            patch.setattr(granola, "import_part", upload)
        status = jobs.drain()[job.name] if drain else jobs.process(job)
    assert status == ("needs-login" if failure == "login" else "failed")
    assert len(failed) == 1
    saved = jobs.read_json(job / "state.json")
    assert saved["committed"] == 650
    expected = [f"Microphone [{stamp}]: Tere" for stamp in ("00:00:10", "00:00:20", "00:05:10", "00:10:40")]
    assert note + saved["pending"] == expected
    if failure == "lost-response":
        assert elapsed == failed[0] + 600
        assert saved["attempts"] == 2 and saved["unconfirmed"]
        assert saved["last_error"] == "ConnectionError: lost first response"
        elapsed = failed[0] + 1200 - 1
    else:
        elapsed += (1800 if failure == "login" else 600) - 1
    assert jobs.process(job) == "waiting"
    elapsed += 1
    assert jobs.process(job) == "imported"
    assert note == expected


@pytest.mark.parametrize("process", [live.run, jobs.process], ids=["live-close", "batch-recovery"])
def test_final_audio_is_committed_while_first_part_awaits_confirmation(tmp_path, monkeypatch, note, process):
    monkeypatch.setattr(config, "QUEUE", tmp_path)
    job = finalize(marked_audio(tmp_path, 650, [640]))
    now = jobs._now()
    monkeypatch.setattr(jobs, "_now", lambda: now)
    first = "Microphone [00:00:01]: Tere"
    jobs.write_json(job / "state.json", {
        "status": "live", "committed": 10, "pending": [first], "title": "Test",
        "unconfirmed": {"sent_at": now.isoformat(), "meeting_started_at": now.isoformat(), "whole": False},
    })
    expected = [first, "Microphone [00:10:40]: Tere"]

    def resume(seconds):
        nonlocal now
        state = jobs.read_json(job / "state.json")
        assert state["committed"] == 650
        assert state["pending"] == expected
        assert not note
        now += timedelta(minutes=10)

    def find_imports(title, started):
        if now - started < timedelta(minutes=10):
            pytest.fail("looked up the first part too soon")
        return []

    monkeypatch.setattr(granola, "find_imports", find_imports)
    monkeypatch.setattr(live.time, "sleep", resume)
    if process is jobs.process:
        assert process(job) == "waiting"
        resume(0)
    assert process(job) == "imported"
    assert note == expected
