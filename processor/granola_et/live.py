"""Live mode: transcribe a recording while it is still being made and stream it into Granola.

The capture app starts `granola-et live <queue>/<id>.recording` when Granola starts recording.
Once about a minute of speech is in, the language is checked. Full five-minute windows end at
300 seconds and every 150 seconds thereafter. If Estonian,
the growing WAVs are transcribed in 15-60 s pieces cut at pauses, and each piece is sent as a part
of one Granola note.
When the capture app finalizes the session (writes meta.json and renames the folder), the rest is
transcribed and the last part closes the note. If this process stops early, `granola-et process`
finishes the job from the saved state.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

from . import asr, audio, granola, jobs, transcript
from .jobs import read_json, write_json
from .transcript import Segment

POLL = float(os.environ.get("GRANOLA_ET_LIVE_POLL", "10"))
MIN_CHUNK, MAX_CHUNK = 15.0, 60.0
WAIT_FOR = 25.0  # seconds of new audio before cutting a live chunk
STALL = 1800.0  # files stopped growing for 30 minutes without a finalize: the capture app died
THREADS = 4  # leave room for Granola and the call app

CHANNELS = {"mic": transcript.MIC, "system": transcript.SYSTEM}

log = logging.getLogger("granola-et")


def resolve(path: Path) -> Path | None:
    if path.exists():
        return path
    final = path.with_name(jobs.job_id(path))
    return final if final.exists() else None


def available(job: Path, *, final: bool = False) -> float:
    """Common duration while growing, full duration once closed."""
    lengths = [audio.available_seconds(job / f"{c}.wav") for c in CHANNELS if (job / f"{c}.wav").exists()]
    if not job.exists():
        raise FileNotFoundError(job)
    return (max if final else min)(lengths, default=0.0)


def run(path: Path) -> str:
    path = path.resolve()
    try:
        with jobs.job_lock(path):
            return _run(path)
    except FileNotFoundError:
        return "gone"


def _run(path: Path) -> str:
    state = read_json(path / "state.json")
    if state.get("status", "listening") not in ("listening", "live"):
        return state["status"]
    state.setdefault("status", "listening")
    state.setdefault("committed", 0.0)
    state.setdefault("pending", [])
    write_json(path / "state.json", state)
    log.info("%s: live mode started", path.name)
    last_growth, last_len = time.monotonic(), -1.0

    def stalled(length: float) -> bool:
        nonlocal last_growth, last_len
        now = time.monotonic()
        if length != last_len:
            last_growth, last_len = now, length
        return now - last_growth > STALL

    next_check = asr.LANGUAGE_PROBE
    defer_until = 0.0
    while True:
        job = resolve(path)
        if job is None:
            return "gone"
        meta = read_json(job / "meta.json")
        final = bool(meta)
        try:
            try:
                length = available(job, final=final)
            except OSError:
                if time.monotonic() - last_growth > STALL:
                    break
                raise
            if stalled(length):
                break
            if state["status"] == "listening":
                for end in asr.probe_ends(length, next_check):
                    if not final and end < min(defer_until, next_check):
                        break
                    decided = _decide_language(job, state, end, final and end == length)
                    if decided == "pending":
                        return decided
                    if decided == "live":
                        break
                    defer_until = end + asr.PROBE_STEP if decided == "other" else 0.0
                    if end == next_check:
                        next_check += asr.PROBE_STEP
            if state["status"] == "live" and final:
                if meta.get("ended_at"):
                    state["ended_at"] = jobs.local_iso(meta["ended_at"])
                finish(job, state, poll=True)
                shutil.rmtree(job, ignore_errors=True)
                log.info("%s: live transcript complete (%s), job removed", job.name, state["status"])
                return state["status"]
            if state["status"] == "live" and not advance(job, state, poll=True, stalled=stalled):
                break
        except FileNotFoundError:
            if path.exists():  # a real missing file (whisper-cli, a model), not the rename below
                log.exception("%s: live step failed; retrying", path.name)
            else:  # the capture app renamed <id>.recording to <id> mid-step; state is still in memory
                log.info("%s: folder renamed during a step; continuing", path.name)
        except granola.NeedsLogin:
            _notify_login(job, state)
        except jobs.TooSoonToAsk:
            pass
        except Exception:
            log.exception("%s: live step failed; retrying", job.name)
        time.sleep(POLL)
    log.warning("%s: recording stopped growing; leaving it for batch processing", job.name)
    return state["status"]


def _notify_login(job: Path, state: dict) -> None:
    if not state.get("notified_login"):
        jobs.notify("Estonian transcript is being written. Run `granola-et login` so it can reach Granola.")
        state["notified_login"] = True
        jobs.save_after_failed_call(job, state)


def _decide_language(job: Path, state: dict, length: float, final: bool) -> str:
    start = max(0.0, length - asr.LANGUAGE_PROBE)
    channels = {c: audio.read_range(job / f"{c}.wav", start, length) for c in CHANNELS if (job / f"{c}.wav").exists()}
    if not job.exists():
        raise FileNotFoundError(job)
    if sum(audio.voiced_seconds(s) for s in channels.values()) < 60 and not final:
        return "listening"  # not enough speech yet
    verdict = asr.identify(channels)
    log.info("%s: live language check after %.0fs: %s (%s)", job.name, length, verdict.language, verdict.reason)
    if verdict.language == "et":
        state.update(status="live", language="et", language_reason=verdict.reason)
        write_json(job / "state.json", state)
        jobs.notify("Estonian meeting detected: a live Estonian transcript is being added to Granola.")
        return "live"
    if not final:
        return verdict.language or "listening"
    # not Estonian, or unsure: the after-the-meeting pass looks at the whole recording instead
    pending = {**state, "status": "pending", "language": verdict.language, "language_reason": verdict.reason}
    write_json(job / "state.json", pending)
    state.update(pending)
    return "pending"


def advance(job: Path, state: dict, *, poll: bool, stalled: Callable[[float], bool] | None = None) -> bool:
    """Keep transcribing ready audio while the first part awaits confirmation."""
    final = stalled is None
    end = available(job, final=final)
    send_error = None
    deferred = False

    def ready() -> bool:
        start = state["committed"]
        return start < end - 0.01 if final else end - start >= WAIT_FOR

    while True:
        if ready():
            start = state["committed"]
            if final:
                cut = end if end - start <= MAX_CHUNK * 5 else _cut(job, start, end, MAX_CHUNK * 5)
            else:
                cut = _cut(job, start, end - 0.5, MAX_CHUNK)
            lines = transcribe_window(job, state, start, cut)
            state["pending"].extend(lines)
            state["committed"] = cut
            write_json(job / "state.json", state)
        if deferred and jobs.retry_due(state):
            deferred = False
        if not deferred and (send_error is None or (poll and time.monotonic() >= next_poll)):
            previous_attempt = state.get("unconfirmed")
            try:
                jobs.send_lines(job, state, final=final and not ready())
            except Exception as exc:
                send_error = exc
                if poll:
                    next_poll = time.monotonic() + POLL
                elif state.get("unconfirmed") and state["unconfirmed"] is not previous_attempt:
                    jobs.record_failure(job, state, exc)
                    deferred = True
                    send_error = None
            else:
                send_error = None
        if stalled is not None and job.exists():
            end = available(job)
            if stalled(end):
                return False
        if not ready():
            if send_error is not None:
                raise send_error
            return not deferred
        if poll and isinstance(send_error, granola.NeedsLogin):
            _notify_login(job, state)
        elif isinstance(send_error, jobs.TooSoonToAsk):
            send_error = None
        elif poll and send_error is not None and state.get("unconfirmed") and state["unconfirmed"] is not previous_attempt:
            log.error("%s: first part not confirmed", job.name, exc_info=send_error)
            send_error = None


def finish(job: Path, state: dict, *, poll: bool = False) -> bool:
    """Recording is over: transcribe whatever is left and close the note."""
    if not advance(job, state, poll=poll):
        return False
    if state.get("parts_sent", 0) == 0:
        write_json(job / "state.json", {**state, "status": "skipped"})  # nothing was said
        state["status"] = "skipped"
    return True


def _cut(job: Path, start: float, end: float, max_len: float) -> float:
    lo, hi = start + MIN_CHUNK, min(end, start + max_len)
    if hi <= lo:
        return end
    chans = [audio.read_range(job / f"{c}.wav", lo, hi) for c in CHANNELS if (job / f"{c}.wav").exists()]
    return audio.quietest_point(chans, lo)


def transcribe_window(job: Path, state: dict, start: float, end: float) -> list[str]:
    found: dict[str, list[Segment]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for c, speaker in CHANNELS.items():
            path = job / f"{c}.wav"
            if not path.exists():
                continue
            samples = audio.read_range(path, start, end)
            if audio.voiced_seconds(samples) < 0.5:
                found[c] = []
                continue
            clip = Path(tmp) / f"{c}.wav"
            audio.write_samples(samples, clip)
            segs = asr.transcribe(clip, speaker, threads=THREADS)
            found[c] = [Segment(s.start + start, s.end + start, s.text, s.speaker) for s in segs]
    if not job.exists():
        raise FileNotFoundError(job)
    system = found.get("system", [])
    recent = [Segment(**d) for d in state.get("recent_system", [])]  # echo can straddle the cut
    lines = transcript.format_lines(transcript.merge(found.get("mic", []), system, context=recent))
    state["recent_system"] = [dataclasses.asdict(s) for s in system if s.end > end - 10]
    log.info("%s: live piece %.0f-%.0fs -> %d lines", job.name, start, end, len(lines))
    return lines
