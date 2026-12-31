"""Queue jobs written by the capture tool: identify language, transcribe, import, clean up.

A job is <queue>/<id>/ with mic.wav, system.wav, meta.json. Progress lives in state.json so a
restart resumes where it stopped.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import shutil
import subprocess
from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import asr, audio, config, granola, transcript

log = logging.getLogger("granola-et")

# How long after an unconfirmed first part to ask Granola for its note. The call itself can last five minutes, and
# the first retry after a meeting comes after ten in any case.
CONFIRM_AFTER = timedelta(minutes=10)
CREATED_NOTHING = (granola.NeedsLogin, granola.NotSent, granola.ImportRefused)


class TooSoonToAsk(RuntimeError):
    """An unconfirmed first part is younger than CONFIRM_AFTER, so nothing was tried."""


def setup_logging() -> None:
    config.LOGS.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=config.LOGS / "processor.log", level=logging.INFO,
        format="%(asctime)s %(process)d %(levelname)s %(message)s",
    )


def _now() -> datetime:
    return datetime.now(timezone.utc)


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def write_json(path: Path, data: dict) -> None:
    """Atomic, and owner-only from the moment it exists: state holds transcript text."""
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(data, indent=2, ensure_ascii=False))
    tmp.replace(path)


def job_id(path: Path) -> str:
    """The session id: the folder name without the `.recording` suffix it has while recording."""
    return path.name.removesuffix(".recording")


def save_after_failed_call(job: Path, state: dict) -> None:
    """Save the state in the job's folder, also when the capture app renamed it during the call."""
    try:
        write_json(job / "state.json", state)
    except FileNotFoundError:
        write_json(job.with_name(job_id(job)) / "state.json", state)


def local_iso(value: str | None = None) -> str:
    """An ISO time (or now) in local time, to the second, as Granola expects."""
    dt = datetime.fromisoformat(value) if value else _now()
    return dt.astimezone().isoformat(timespec="seconds")


@contextmanager
def queue_lock():
    """One processor at a time: transcription uses most of the machine."""
    config.QUEUE.mkdir(parents=True, exist_ok=True)
    with open(config.QUEUE / ".lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        yield


def notify(message: str) -> None:
    subprocess.run(
        ["osascript", "-e", f"display notification {json.dumps(message)} with title \"Granola Estonian transcripts\""],
        check=False, capture_output=True,
    )


def _delete_audio(job: Path) -> None:
    for wav in job.glob("*.wav"):
        wav.unlink(missing_ok=True)


def transcribe_job(job: Path, state: dict) -> None:
    channels = {}
    for name in ("mic", "system"):
        path = job / f"{name}.wav"
        if audio.ensure_readable(path):
            channels[name] = audio.load(path)
    if state.get("language") != "et":
        verdict = (asr.identify(channels) if "language" in state
                   else asr.identify_recording(channels, early=state.get("probe_after", 0.0)))
        log.info("%s: language %s (%s)", job.name, verdict.language, verdict.reason)
        state.update(language=verdict.language, language_reason=verdict.reason)
        if verdict.language != "et":
            state["status"] = "skipped"
            return
    mic = asr.transcribe(job / "mic.wav", transcript.MIC) if "mic" in channels else []
    system = asr.transcribe(job / "system.wav", transcript.SYSTEM) if "system" in channels else []
    lines = transcript.format_lines(transcript.merge(mic, system))
    state["pending"] = lines
    state["status"] = "transcribed" if lines else "skipped"
    log.info("%s: transcribed %d lines", job.name, len(lines))


def ensure_title(job: Path, state: dict) -> None:
    if "title" in state:
        return
    started = job_started(job)
    try:
        found = granola.find_title(started, started + timedelta(hours=4))
    except granola.NeedsLogin:
        raise
    except Exception as exc:  # a missing title must not block the import
        log.warning("%s: title lookup failed: %s", job.name, type(exc).__name__)
        found = None
    state["title"] = f"{found} (Estonian transcript)" if found else f"Estonian meeting {started:%Y-%m-%d %H:%M}"
    write_json(job / "state.json", state)


def job_started(job: Path) -> datetime:
    return datetime.strptime(job_id(job), "%Y%m%d-%H%M%S").astimezone()


def send_lines(job: Path, state: dict, final: bool) -> None:
    """Send state["pending"] to Granola as parts of one note.

    Not final (live): lines sharing the newest timestamp are held back, because Granola refuses a part
    that starts at the same second the previous part ended. Final: everything goes, and the last part
    carries meeting_ended_at. Progress is saved after every part, and Granola ignores a resent later
    part. A resent first part makes another note, so one that was never confirmed is sent again only when
    Granola does not have it. An import that expired starts over as a new note, at most once in 24 hours: an
    earlier refusal is something else, and a new note whose first part was never confirmed may exist all the
    same. A first part that certainly created nothing does not count.
    """
    if not final and (state.get("unconfirmed") or {}).get("whole"):
        return
    try:
        if state.get("restarted_at") and state["parts_sent"] == 0:
            raise granola.ImportExpired("the first part of the new note was not confirmed")
        if state.get("unconfirmed") and _arrived_whole(job, state):
            return
        _send_parts(job, state, final)
    except granola.ImportExpired:
        restarted = state.get("restarted_at")
        if restarted and _now() - datetime.fromisoformat(restarted) < timedelta(hours=24):
            raise
        before = dict(state)
        _restart_import(job, state)
        try:
            _send_parts(job, state, final)
        except CREATED_NOTHING:
            if state["parts_sent"] == 0:
                state.clear()
                state.update(before)
                save_after_failed_call(job, state)
            raise


def _arrived_whole(job: Path, state: dict) -> bool:
    """Ask Granola about a first part it never confirmed, and close the import if that was the whole transcript.

    False means Granola does not have it. ImportExpired means the import cannot go on: its note is there but the
    upload_id is lost, or Granola has not been able to tell for a day.
    """
    first = state["unconfirmed"]
    upload_lost = granola.ImportExpired("the first part arrived, but its upload_id is lost")
    if first.get("partial"):
        raise upload_lost
    waited = _now() - datetime.fromisoformat(first["sent_at"])
    if waited < CONFIRM_AFTER:
        raise TooSoonToAsk("the first part was not confirmed; too soon to ask Granola for its note")
    try:
        notes = granola.find_imports(state["title"], datetime.fromisoformat(first["meeting_started_at"]))
        said = transcript.letters("\n".join(state["pending"]))
        whole = next((n for n in notes if first["whole"] and transcript.letters(granola.read_transcript(n)) >= said), None)
    except granola.NeedsLogin:
        raise
    except Exception as exc:
        if waited < timedelta(hours=24):
            raise
        raise granola.ImportExpired("no answer for a day about an unconfirmed first part") from exc
    if not notes:
        log.info("%s: the unconfirmed first part did not reach Granola; sending it again", job.name)
        state["unconfirmed"] = None
        return False
    if not whole:
        first["partial"] = True
        raise upload_lost
    state.update(
        status="imported", outcome="found", note_url=f"https://notes.granola.ai/d/{whole}",
        parts_sent=1, sent=state["pending"], pending=[], unconfirmed=None,
    )
    write_json(job / "state.json", state)
    log.info("%s: the whole transcript had arrived unconfirmed %s", job.name, state["note_url"])
    return True


def _restart_import(job: Path, state: dict) -> None:
    """Queue the whole transcript for a new note. The unfinished one stays: Granola has no call to delete it."""
    log.warning("%s: the import broke off after %d confirmed part(s); starting a new note", job.name, state.get("parts_sent", 0))
    restarted = {
        **state, "pending": state.get("sent", []) + state["pending"], "sent": [],
        "parts_sent": 0, "upload_id": None, "restarted_at": _now().isoformat(),
    }
    write_json(job / "state.json", restarted)
    state.update(restarted)


def _send_parts(job: Path, state: dict, final: bool) -> None:
    pending: list[str] = state.get("pending", [])
    keep = 0
    if not final and pending:
        last = transcript.line_time(pending[-1])
        while keep < len(pending) and transcript.line_time(pending[-1 - keep]) == last:
            keep += 1
    to_send = pending[: len(pending) - keep]
    if not to_send:
        return
    ensure_title(job, state)
    parts = transcript.chunk(to_send)
    for idx, part in enumerate(parts):
        last_part = final and idx == len(parts) - 1
        first = state.get("parts_sent", 0) == 0
        if first:
            args = {
                "title": state["title"],
                "meeting_started_at": job_started(job).isoformat(timespec="seconds"),
                "source": {"app": config.SOURCE_APP, "meeting_id": job_id(job)},
                "transcript_type": "meeting",
                # Granola's own recording of the same meeting always matches; a second note is the point.
                "allow_duplicate": True,
            }
        else:
            args = {"upload_id": state["upload_id"]}
        args["transcript"] = part
        if last_part:
            args["meeting_ended_at"] = state.get("ended_at") or local_iso()
        else:
            args["more_parts"] = True
        marked = first and not state.get("restarted_at")
        if marked:
            earlier = state.get("unconfirmed")
            sending = {**state, "unconfirmed": {
                "sent_at": _now().isoformat(), "whole": last_part, "meeting_started_at": args["meeting_started_at"],
            }}
            write_json(job / "state.json", sending)  # before the call, which this process may not survive
            state.update(sending)
        try:
            result = granola.import_part(args)
        except CREATED_NOTHING:
            if marked:
                state["unconfirmed"] = earlier
                save_after_failed_call(job, state)
            raise
        if first:
            if not last_part and not result.get("upload_id"):
                raise RuntimeError("Granola returned no upload_id for a multi-part import")
            state["unconfirmed"] = None
            state["upload_id"] = result.get("upload_id")
            state["note_url"] = result.get("url")
            if state.get("status") == "live":
                log.info("%s: live note started %s", job.name, state["note_url"])
        state["outcome"] = result.get("outcome", state.get("outcome"))
        state["parts_sent"] = state.get("parts_sent", 0) + 1
        count = len(part.split("\n"))
        state["sent"] = state.get("sent", []) + state["pending"][:count]
        state["pending"] = state["pending"][count:]
        write_json(job / "state.json", state)
    if final:
        state["status"] = "imported"
        log.info("%s: imported (%s) in %d part(s) %s", job.name, state.get("outcome"), state["parts_sent"], state.get("note_url"))


@contextmanager
def job_lock(job: Path, *, blocking: bool = True, batch: bool = False):
    with ExitStack() as files, ExitStack() as held:
        descriptors = {}
        while True:
            if batch and blocking:
                held.enter_context(queue_lock())
            for path in (job, job / ".job.lock"):
                if path not in descriptors:
                    if batch and path != job and not path.exists():
                        continue
                    flags = os.O_DIRECTORY if path == job else 0 if batch else os.O_CREAT
                    descriptors[path] = os.open(path, os.O_RDONLY | flags, 0o600)
                    files.callback(os.close, descriptors[path])
                fd = descriptors[path]
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    if not blocking:
                        raise
                    held.close()
                    fcntl.flock(fd, fcntl.LOCK_EX)
                    fcntl.flock(fd, fcntl.LOCK_UN)
                    break
                held.callback(fcntl.flock, fd, fcntl.LOCK_UN)
                if not os.path.samefile(fd, path):
                    raise FileNotFoundError(path)
            else:
                yield
                return


def process(job: Path, force: bool = False, *, draining: bool = False) -> str | None:
    """Advance one finished job as far as it can go. A drain skips missing, busy and expired jobs."""
    with ExitStack() as locks:
        try:
            locks.enter_context(job_lock(job, blocking=not draining, batch=True))
        except (FileNotFoundError, BlockingIOError):
            return None if draining else "done-live"
        return None if draining and expire(job) else _process(job, force)


def retry_due(state: dict) -> bool:
    return not state.get("next_attempt") or datetime.fromisoformat(state["next_attempt"]) <= _now()


def _process(job: Path, force: bool) -> str:
    from . import live

    state = read_json(job / "state.json")
    meta = read_json(job / "meta.json")
    state.setdefault("status", "pending")
    if state["status"] == "listening":  # live processor stopped before deciding the language
        state["status"] = "pending"
    if meta.get("ended_at"):
        state["ended_at"] = local_iso(meta["ended_at"])
    if not force and not retry_due(state):
        return "waiting"
    failure = notification_error = None

    def save_failure(exc: Exception) -> None:
        nonlocal failure, notification_error
        failure = failure or record_failure(job, state, exc)
        write_json(job / "state.json", state)
        if failure == "needs-login" and notification_error is None:
            try:
                live.notify_login(job, state)
            except Exception as error:
                notification_error = error

    def send(final: bool) -> bool:
        nonlocal failure
        if failure and not retry_due(state):
            return False
        failure = None
        try:
            send_lines(job, state, final)
        except TooSoonToAsk:
            if final:
                raise
        except Exception as exc:
            save_failure(exc)
        return failure is None

    try:
        if state["status"] == "pending":
            transcribe_job(job, state)
            write_json(job / "state.json", state)
            _delete_audio(job)  # audio is not needed once transcribed or skipped
        if state["status"] == "live":  # live processor stopped early: finish the remainder now
            live.finish(job, state, batch_send=send)
        if state["status"] == "transcribed":
            send(True)
    except TooSoonToAsk:
        return "waiting"
    except Exception as exc:
        save_failure(exc)
    if failure == "needs-login" and notification_error:
        raise notification_error
    if failure:
        return failure
    if state["status"] in ("imported", "skipped"):
        shutil.rmtree(job, ignore_errors=True)
        log.info("%s: %s, job removed", job.name, state["status"])
    return state["status"]


def record_failure(job: Path, state: dict, exc: Exception) -> str:
    if isinstance(exc, granola.NeedsLogin):
        state["status_detail"] = "needs-login"
        state["next_attempt"] = (_now() + timedelta(minutes=30)).isoformat()
        return "needs-login"
    else:
        attempts = state.get("attempts", 0) + 1
        state["attempts"] = attempts
        state["last_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        state["next_attempt"] = (_now() + min(timedelta(minutes=5 * 2**attempts), timedelta(hours=6))).isoformat()
        log.exception("%s: attempt %d failed", job.name, attempts)
        return "failed"


def jobs() -> list[Path]:
    if not config.QUEUE.exists():
        return []
    return sorted(p for p in config.QUEUE.iterdir() if p.is_dir() and not p.name.endswith(".recording"))


def _recorded_at(job: Path) -> datetime:
    """When the recording started. One recovered after a crash has no started_at, only its folder name."""
    try:
        return datetime.fromisoformat(read_json(job / "meta.json")["started_at"])
    except (KeyError, ValueError):
        pass
    try:
        return job_started(job)
    except ValueError:  # last resort: every attempt rewrites state.json, which makes the folder look new
        return datetime.fromtimestamp(job.stat().st_mtime, timezone.utc)


def expire(job: Path) -> bool:
    age = _now() - _recorded_at(job)
    if age > timedelta(days=config.JOB_TTL_DAYS):
        shutil.rmtree(job, ignore_errors=True)
        log.warning("%s: expired after %d days without import, removed", job.name, age.days)
        return True
    return False


def drain() -> dict[str, str]:
    with queue_lock():
        return {job.name: status for job in jobs() if (status := process(job, draining=True)) is not None}
