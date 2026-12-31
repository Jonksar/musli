"""Language detection and delivery with synthetic audio and a simulated clock."""

from datetime import timedelta
from itertools import chain, repeat
from types import SimpleNamespace
from unittest.mock import DEFAULT, Mock

import numpy as np
import pytest

from granola_et import asr, audio, config, granola, jobs, live
from granola_et.transcript import Segment

MIC, SYSTEM = "Microphone", "System audio"
RATE = audio.RATE


@pytest.fixture
def path(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "QUEUE", tmp_path)
    folder = tmp_path / "20261210-120000.recording"
    folder.mkdir()
    return folder


@pytest.fixture(autouse=True)
def clock(path, monkeypatch):
    start = jobs.job_started(path)
    timer = SimpleNamespace(seconds=0, step=0, clips=[], sleep=Mock(side_effect=[None] * 3), notifications=[])
    timer.monotonic = lambda: timer.seconds
    monkeypatch.setattr(live, "time", timer)
    monkeypatch.setattr(jobs, "_now", lambda: start + timedelta(seconds=timer.seconds))
    return timer


def speech(seconds, *markers, english=False, duty=2):
    """Loud bursts separated by quiet gaps, with one signed impulse per utterance."""
    cycle = np.repeat([0.1] * (duty - 1) + [0.001], RATE // duty)
    samples = np.tile(cycle, seconds).astype(np.float32)
    for marker in markers:
        samples[int((marker + 0.25) * RATE)] = 0.9
    return samples if english else -samples


def recording(path, mic, system=None, *, swap=False):
    for name, samples in zip(("mic", "system"), (system, mic) if swap else (mic, system)):
        if samples is not None:
            audio.write_samples(samples, path / f"{name}.wav")
    return path


def finalize(path):
    jobs.write_json(path / "meta.json", {"id": jobs.job_id(path)})
    return path.rename(path.with_suffix(""))


def checkpoint(path, **values):
    jobs.write_json(path / "state.json", {"status": "live", "committed": 0, "pending": [], "title": "Test"} | values)


def saved(job):
    return jobs.read_json(job / "state.json")


def lines(*seconds, speaker=MIC):
    return [f"{speaker} [00:{s // 60:02d}:{s % 60:02d}]: Tere" for s in seconds]


@pytest.fixture
def note(monkeypatch, clock):
    parts, received = [], []

    def transcribe(clip, speaker, **kwargs):
        clock.seconds += clock.step
        samples = audio.load(clip)
        return [Segment(i / RATE, i / RATE + 1, "Hello" if samples[i] > 0 else "Tere", speaker)
                for i in np.flatnonzero(np.abs(samples) > 0.5)]

    def upload(args):
        parts.append(args)
        received.extend(args["transcript"].splitlines())
        return {"url": "n"} if "meeting_ended_at" in args else {"upload_id": "u", "url": "n"}

    def detect(clip):
        samples = audio.load(clip)
        clock.clips.append(len(samples) / RATE)
        return ("et" if samples.min() < -0.05 else "en", 0.99)

    monkeypatch.setattr(jobs, "notify", Mock(side_effect=lambda message: clock.notifications.append(clock.seconds)))
    monkeypatch.setattr(granola, "find_title", lambda *args: "Test")
    monkeypatch.setattr(asr, "detect_language", detect)
    monkeypatch.setattr(asr, "transcribe", Mock(wraps=transcribe))
    monkeypatch.setattr(granola, "import_part", Mock(wraps=upload))
    monkeypatch.setattr(granola, "find_imports", Mock(return_value=[]))
    monkeypatch.setattr(granola, "read_transcript", Mock(return_value="Microphone: Tere"))
    yield received
    for part in parts[:-1]:
        assert part["more_parts"] is True and "meeting_ended_at" not in part
    assert all(part["upload_id"] == "u" for part in parts[1:])
    if parts:
        assert parts[-1]["meeting_ended_at"] and "more_parts" not in parts[-1]


@pytest.mark.parametrize("speech_per_clip", [0, 5])
def test_sparse_audio_keeps_listening_then_skips_without_import(path, clock, note, speech_per_clip):
    clip = np.full(30 * RATE, -0.001, dtype=np.float32)
    clip[:speech_per_clip * RATE] = -0.1
    if speech_per_clip:
        clip[RATE] = -0.9
    channel = np.tile(clip, 22)
    recording(path, channel, channel)

    def close(seconds):
        assert saved(path)["status"] == "listening"
        finalize(path)

    clock.sleep = close
    assert live.run(path) == "pending"
    job = path.with_suffix("")
    assert jobs.process(job) == "skipped"
    assert not clock.clips and not note and not job.exists()


@pytest.mark.parametrize(("opening", "second"), [(120, 270), (300, 450)])
def test_live_note_keeps_both_languages_at_their_original_times(path, monkeypatch, clock, note, opening, second):
    mic = np.pad(speech(120, 10, english=True), (0, (opening - 120) * RATE))
    recording(path, mic, np.zeros_like(mic))
    growth = iter(np.split((speech(150, 10) * 32767).astype("<i2"), 5))
    checked, identify = [], asr.identify

    def check(channels, **kwargs):
        verdict = identify(channels, **kwargs)
        checked.append((live.available(path), {len(s) / RATE for s in channels.values()}, verdict.language))
        return verdict

    def grow(seconds):
        chunk = next(growth, None)
        if chunk is None:
            assert note == ["Microphone [00:00:10]: Hello"]
            return finalize(path)
        for name, data in (("system", chunk.tobytes()), ("mic", bytes(chunk.nbytes))):
            with (path / f"{name}.wav").open("ab") as f:
                f.write(data)

    monkeypatch.setattr(asr, "identify", check)
    clock.sleep = grow
    assert live.run(path) == "imported"
    assert checked == [(opening, {opening}, "other"), (second, {min(second, 300)}, "et")]
    assert note == ["Microphone [00:00:10]: Hello", *lines(opening + 10, speaker=SYSTEM)]


@pytest.mark.parametrize(("talk", "padding"), [(600, (0, 0)), (150, (0, 450)), (120, (150, 180))])
def test_completed_windows_leave_only_the_whole_recording_vote(path, clock, note, talk, padding):
    mic = np.pad(speech(talk, english=True), np.multiply(padding, RATE))
    if talk == 120:
        verdict = asr.identify_recording({"mic": mic})
        assert verdict.language == "other" and len(verdict.votes) == len(clock.clips) == 4
    job = finalize(recording(path, mic, np.zeros_like(mic)))
    assert live.run(job) == "pending"
    if talk == 120:
        assert len(clock.clips) == 8
    clock.clips.clear()
    assert jobs.process(job) == "skipped"
    assert clock.clips == [30, 30, 30, 30] and not job.exists()


def test_whole_recording_vote_combines_speech_over_five_minutes_apart(path, note):
    mic = np.concatenate([speech(80, 10), np.zeros(440 * RATE), speech(80, 10)])
    job = finalize(recording(path, mic))
    assert live.run(job) == "pending"
    assert jobs.process(job) == "imported"
    assert note == lines(10, 530)


@pytest.mark.parametrize("handoff", ["growing", "early", "final", "stalled", "pending", "read-error", "asr-error"])
def test_overdue_window_finds_speech_the_whole_recording_misses(path, monkeypatch, clock, note, handoff):
    opening = 290 if handoff == "early" else 300
    if handoff == "early":
        mic = np.concatenate([speech(106, 10), np.zeros(184 * RATE), speech(10, duty=5),
                              speech(450, 10, english=True, duty=4)])
        assert asr.identify({"mic": mic[:opening * RATE]}).language is None
        expected = [*lines(10), "Microphone [00:05:10]: Hello"]
    else:
        mic = np.concatenate([speech(150, 10, english=True, duty=4), np.zeros(150 * RATE),
                              speech(150, 10), speech(300, english=True, duty=4)])
        expected = ["Microphone [00:00:10]: Hello", *lines(310)]
    assert asr.identify({"mic": mic}).language == "other"
    recording(path, mic[:opening * RATE])

    if handoff in ("growing", "early", "final"):
        def grow(seconds):
            if handoff == "final":
                return finalize(recording(path, mic))
            if live.available(path) == opening:
                return recording(path, mic)
            assert note == expected[:1]
            return finalize(path)

        clock.sleep = grow
        assert live.run(path) == "imported"
    elif handoff == "read-error":
        read = audio.read_range

        def fail_once(wav, start, end):
            if (start, end) == (150, 450):
                monkeypatch.setattr(audio, "read_range", read)
                with monkeypatch.context() as patch:
                    patch.setattr(audio, "open", Mock(side_effect=OSError), raising=False)
                    return read(wav, start, end)
            return read(wav, start, end)

        monkeypatch.setattr(audio, "read_range", fail_once)
        assert live.run(finalize(recording(path, mic))) == "imported"
        clock.sleep.assert_called_once()
    else:
        if handoff == "stalled":
            clock.sleep = lambda seconds: setattr(clock, "seconds", 1801)
            assert live.run(path) == "listening"
        else:
            jobs.write_json(path / "state.json", {"status": "pending"})
        job = finalize(recording(path, mic))
        if handoff == "asr-error":
            asr.transcribe.side_effect = RuntimeError("transcription unavailable")
            assert jobs.process(job) == "failed"
            assert saved(job)["language"] == "et"
            asr.transcribe.side_effect = None
        assert jobs.process(job, force=handoff == "asr-error") == "imported"
    assert note == expected


@pytest.mark.parametrize("active", ["mic", "system"])
@pytest.mark.parametrize("process", [live.run, jobs.process])
def test_silent_partial_channel_does_not_outvote_two_of_four_clips(path, note, active, process):
    samples = np.concatenate([speech(120, english=True, duty=4), np.zeros(210 * RATE),
                              speech(60, 10), speech(60, english=True)])
    recording(path, samples, np.zeros(165 * RATE), swap=active == "system")
    assert process(finalize(path)) == "imported"
    assert note == lines(340, speaker=MIC if active == "mic" else SYSTEM)


@pytest.mark.parametrize("longer", ["mic", "system"])
@pytest.mark.parametrize("process", [live.run, jobs.process])
def test_final_note_includes_speech_after_the_other_channel_ends(path, note, longer, process):
    short = speech(16, 2, english=True)[:15 * RATE + 1]
    long = np.pad(speech(150, 100), (210 * RATE, 0))
    recording(path, long, short, swap=longer == "system")
    assert live.available(path) == len(short) / RATE
    if process is jobs.process:
        checkpoint(path)
    assert process(finalize(path)) == "imported"
    first, last = (SYSTEM, MIC) if longer == "mic" else (MIC, SYSTEM)
    assert note == [f"{first} [00:00:02]: Hello", *lines(310, speaker=last)]


@pytest.mark.parametrize("silent", [False, True])
def test_rename_during_negative_language_check_or_silent_close(path, monkeypatch, silent):
    mic = np.zeros(20 * RATE) if silent else speech(150, english=True)
    recording(path, mic, np.zeros_like(mic))
    jobs.write_json(path / "meta.json", {"id": jobs.job_id(path)})
    if silent:
        checkpoint(path, committed=20)

    def rename(*args, **kwargs):
        if path.exists():
            finalize(path)
        return asr.LanguageVerdict("other", [], "synthetic")

    monkeypatch.setattr(jobs if silent else asr, "send_lines" if silent else "identify", rename)
    assert live.run(path) == ("skipped" if silent else "pending")
    job = path.with_suffix("")
    assert not job.exists() if silent else saved(job)["status"] == "pending"


@pytest.mark.parametrize("phase", ["language", "transcription"])
def test_rename_between_channels_keeps_both_markers_at_their_original_times(path, monkeypatch, note, phase):
    recording(path, speech(150, 2, english=True), speech(150, 11))
    module, name = (audio, "read_range") if phase == "language" else (asr, "transcribe")
    original = getattr(module, name)

    def rename_after_first_channel(*args, **kwargs):
        result = original(*args, **kwargs)
        if path.exists():
            finalize(path)
        return result

    checked = Mock(wraps=asr.identify)
    monkeypatch.setattr(module, name, rename_after_first_channel)
    monkeypatch.setattr(asr, "identify", checked)
    assert live.run(path) == "imported"
    for call in checked.call_args_list:
        channels = call.args[0]
        assert set(channels) == {"mic", "system"}
        assert channels["mic"][int(2.25 * RATE)] >= 0.8 and channels["system"][int(11.25 * RATE)] <= -0.8
    assert note == ["Microphone [00:00:02]: Hello", *lines(11, speaker=SYSTEM)]


def test_a_rename_just_before_closing_does_not_close_the_note_early(path, note):
    state = {"status": "live", "committed": 20, "pending": lines(1), "parts_sent": 1, "upload_id": "u", "title": "Test"}
    finalize(path)
    with pytest.raises(FileNotFoundError):
        live.finish(path, state)
    granola.import_part.assert_not_called()


@pytest.mark.parametrize("step", ["probe", "transcribe", "error", "final-error"])
def test_stalled_audio_releases_the_lock_after_slow_asr(path, monkeypatch, clock, step):
    recording(path, speech(600 if step == "probe" else 120))
    job = finalize(path) if step == "final-error" else path
    status = "listening" if step == "probe" else "live"
    jobs.write_json(job / "state.json", {"status": status})

    def slow_step(*args, **kwargs):
        clock.seconds += 1860
        if step == "probe":
            return asr.LanguageVerdict("other", [], "synthetic")
        if step == "transcribe":
            return [Segment(1, 2, "Tere", args[1])]
        raise RuntimeError("transcription failed")

    monkeypatch.setattr(asr, "identify" if step == "probe" else "transcribe", slow_step)
    assert live.run(job) == status
    with jobs.job_lock(job, blocking=False):
        assert clock.seconds == 1860
        if step == "transcribe":
            assert saved(job)["pending"] == lines(1)


@pytest.mark.parametrize("status", ["listening", "live"])
def test_unreadable_audio_releases_the_job_for_expiry(path, monkeypatch, clock, status):
    job = finalize(recording(path, np.zeros(RATE), np.zeros(RATE)))
    jobs.write_json(job / "state.json", {"status": status})
    monkeypatch.setattr(jobs, "_now", lambda: jobs.job_started(job) + timedelta(days=8))

    def sleep(seconds):
        assert clock.seconds <= 1800, "unreadable WAV held the job past the deadline"
        assert jobs.drain() == {} and job.exists()
        clock.seconds += 901

    monkeypatch.setattr(audio, "open", Mock(side_effect=OSError), raising=False)
    clock.sleep = sleep
    assert live.run(job) == status
    assert clock.seconds > 1800
    assert jobs.drain() == {} and not job.exists()


@pytest.mark.parametrize("failure", [None, ConnectionError, granola.NeedsLogin, granola.NotSent])
def test_a_long_quiet_start_is_caught_up_without_waiting(path, clock, note, failure):
    mic = np.pad(speech(240, 10, 110, 161, 220), (700 * RATE, 0))
    expected = lines(710, 810, 861, 920) if failure else lines(710, 810, 861)
    growth = iter([300, 600, 700, 880])

    def fail_upload(args):
        recording(path, mic, np.zeros_like(mic))
        granola.import_part.side_effect = None
        raise failure("first upload failed")

    def grow(seconds):
        end = next(growth, None)
        if end:
            clock.seconds = end
            return recording(path, mic[:end * RATE], np.zeros(end * RATE))
        state = saved(path)
        assert live.available(path) - state["committed"] < 25
        if failure:
            assert not note and state["pending"] == expected
            assert bool(state.get("unconfirmed")) == (failure is ConnectionError)
            granola.find_imports.assert_not_called()
            clock.seconds += 600
        else:
            assert note == expected[:-1]
        finalize(path)

    granola.import_part.side_effect = fail_upload if failure else None
    clock.sleep = grow
    grow(0)
    assert live.run(path) == "imported"
    assert note == expected


@pytest.mark.parametrize("failure", ["lookup", "first", "later", "login"])
def test_delivery_recovers_while_audio_keeps_growing(path, clock, note, failure):
    block = speech(60, 5, 35)
    recording(path, np.tile(block, 2))
    checkpoint(path)
    lookups = []
    clock.step = 60

    def grow(*args, **kwargs):
        if path.exists() and clock.seconds < 840:
            with (path / "mic.wav").open("ab") as wav:
                wav.write((block * 32767).astype("<i2").tobytes())
        else:
            clock.step = 0
        return DEFAULT

    def upload(args):
        attempt = granola.import_part.call_count
        failed = 2 if failure == "later" else 1
        if attempt == failed:
            error = {"login": granola.NeedsLogin, "first": granola.NotSent}.get(failure, ConnectionError)
            raise error("upload failed")
        if attempt == failed + 1 and (not path.exists() or live.available(path) - saved(path)["committed"] < 25):
            pytest.fail("delivery waited for catch-up to finish")
        return DEFAULT

    def lookup(*args):
        lookups.append(clock.seconds)
        if len(lookups) == 1:
            raise ConnectionError("lookup failed")
        return []

    def close(seconds):
        assert clock.seconds == 840 and note
        finalize(path)

    clock.sleep = close
    asr.transcribe.side_effect = grow
    granola.import_part.side_effect = upload
    granola.find_imports.side_effect = lookup
    assert live.run(path) == "imported"
    assert lookups == ([660, 720] if failure == "lookup" else [])
    assert clock.notifications == ([60] if failure == "login" else [])
    assert note == lines(*range(5, 960, 30))


@pytest.mark.parametrize("mode", ["growing", "final", "recovered"])
def test_slow_catch_up_confirms_at_ten_minutes_and_closes_only_the_last_part(path, clock, note, mode):
    growing = mode == "growing"
    duration = 240 if growing else 960
    markers = [10, 20, 150, 220] if growing else [10, 20, 150, 220, 640, 940]
    recording(path, speech(duration, *markers))
    checkpoint(path)
    job = path if growing else finalize(path)
    clock.step = 300
    lookups = []
    granola.find_imports.side_effect = lambda *a: lookups.append((clock.seconds, saved(job)["committed"])) or []
    clock.sleep.side_effect = lambda seconds: finalize(path)
    granola.import_part.side_effect = chain([ConnectionError("lost first response")], repeat(DEFAULT))
    process = jobs.process if mode == "recovered" else live.run
    assert process(job) == "imported"
    assert clock.sleep.call_count == int(growing)
    (when, committed), = lookups
    assert when == 300 + 600 and committed < duration - 25
    attempts = [call.args[0] for call in granola.import_part.call_args_list]
    assert len(attempts) >= 3 and all(args["more_parts"] for args in attempts[:-1])
    assert attempts[-1]["meeting_ended_at"] and note == lines(*markers)


def unconfirmed(whole=False):
    now = jobs._now().isoformat()
    return {"sent_at": now, "meeting_started_at": now, "whole": whole}


def drain(job):
    return jobs.drain()[job.name]


@pytest.mark.parametrize("process", [jobs.process, drain])
@pytest.mark.parametrize("failure", ["first", "later", "login", "lookup", "lost-response", "interrupt",
                                     "asr-error", "checkpoint-write", "notification-error", "login-interrupt"])
def test_batch_catch_up_commits_remaining_audio_before_backoff(path, monkeypatch, clock, note, process, failure):
    markers = [10, 20, 310, 640]
    job = finalize(recording(path, speech(650, *markers)))
    checkpoint(job, unconfirmed=unconfirmed() if failure == "lookup" else None, attempts=int(failure == "lost-response"))
    clock.seconds, clock.step = 600, 300 if failure == "lost-response" else 60
    failed = []
    interrupted = failure.endswith("interrupt") or failure == "asr-error"
    needs_login = failure.startswith("login") or failure == "notification-error"

    jobs.notify.side_effect = OSError("notification unavailable") if failure == "notification-error" else None

    def fail_once(*args):
        if failure == "later" and not note:
            return DEFAULT
        failed.append(clock.seconds)
        if interrupted:
            asr.transcribe.side_effect = KeyboardInterrupt if failure.endswith("interrupt") else RuntimeError("ASR unavailable")
        if needs_login:
            raise granola.NeedsLogin("sign in")
        if failure == "checkpoint-write":
            writes = chain([OSError("checkpoint unavailable")], repeat(DEFAULT))
            monkeypatch.setattr(jobs, "write_json", Mock(wraps=jobs.write_json, side_effect=writes))
        if failure in ("lost-response", "asr-error", "checkpoint-write"):
            raise ConnectionError("lost first response")
        raise granola.NotSent("offline")

    call = granola.find_imports if failure == "lookup" else granola.import_part
    call.side_effect = fail_once
    if failure.endswith("interrupt") or failure == "notification-error":
        with pytest.raises(OSError if failure == "notification-error" else KeyboardInterrupt):
            process(job)
        assert process(job) == "waiting"
    else:
        assert process(job) == ("needs-login" if needs_login else "failed")
    call.side_effect = asr.transcribe.side_effect = None
    failed_at, = failed
    state, expected = saved(job), lines(*markers)
    if interrupted or failure == "checkpoint-write":
        assert state["attempts"] == int(not needs_login) and state["pending"] == expected[:2]
    else:
        assert state["committed"] == 650 and note + state["pending"] == expected
    if needs_login:
        jobs.notify.assert_called_once()
        assert bool(state.get("notified_login")) == (failure != "notification-error")
        assert state["status_detail"] == "needs-login" and state["attempts"] == 0
    if failure in ("lost-response", "checkpoint-write"):
        assert state["unconfirmed"] and state["last_error"] == "ConnectionError: lost first response"
    if failure == "lost-response":
        assert clock.seconds == failed_at + 600 and state["attempts"] == 2
    backoff = 1800 if needs_login else 1200 if failure == "lost-response" else 600
    clock.seconds = failed_at + backoff - 1
    assert jobs.process(job) == "waiting"
    clock.seconds += 1
    assert jobs.process(job) == "imported"
    assert note == expected


@pytest.mark.parametrize("process", [live.run, jobs.process, drain])
@pytest.mark.parametrize("tail", [None, MIC, SYSTEM], ids=["partial", "whole-mic", "whole-system"])
def test_final_audio_is_committed_before_confirming_a_whole_note(path, clock, note, process, tail):
    first = lines(1)
    if tail:
        long = np.pad(speech(60, 20), (720 * RATE, 0))
        recording(path, long, np.zeros(120 * RATE), swap=tail == SYSTEM)
        granola.find_imports.return_value = ["closed"]
    else:
        recording(path, speech(650, 640))
    checkpoint(path, committed=120 if tail else 10, pending=first, unconfirmed=unconfirmed(whole=bool(tail)))
    expected = first + (lines(740, speaker=tail) if tail else lines(640))
    clock.seconds = 600 if tail else 0
    job = finalize(path)

    def resume(seconds):
        assert saved(job)["committed"] == 650 and saved(job)["pending"] == expected
        assert not note
        granola.find_imports.assert_not_called()
        clock.seconds += 600

    clock.sleep = resume
    if not tail and process is not live.run:
        assert process(job) == "waiting"
        resume(0)
    assert process(job) == "imported"
    assert note == expected and not job.exists()
    if tail:
        granola.read_transcript.assert_called_once_with("closed")
