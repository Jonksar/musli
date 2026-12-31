"""whisper.cpp wrappers: language identification and Estonian transcription."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import audio, config
from .transcript import Segment

LANGUAGE_PROBE = 300.0
PROBE_STEP = LANGUAGE_PROBE / 2
DetectionCache = dict[tuple[str, int, int], tuple[str, float]]


def probe_ends(length: float, first: float = LANGUAGE_PROBE, *, early: float = 0.0) -> Iterator[float]:
    if 0 < early < min(first, length):
        yield early
    while first < length:
        yield first
        first += PROBE_STEP
    yield length


@dataclass(frozen=True)
class LanguageVerdict:
    language: str | None  # "et", "other", or None when there is too little speech
    votes: list[tuple[str, float]]
    reason: str


def detect_language(path: Path) -> tuple[str, float]:
    result = subprocess.run(
        [config.WHISPER, "-m", str(config.LID_MODEL), "-l", "auto", "-dl", "-t", "4", "-f", str(path)],
        capture_output=True, text=True, timeout=600,
    )
    m = re.search(r"auto-detected language: (\w+) \(p = ([\d.]+)\)", result.stdout + result.stderr)
    if not m:
        raise RuntimeError(f"language detection failed (exit {result.returncode})")
    return m.group(1), float(m.group(2))


def decide(votes: list[tuple[str, float]], min_share: float = 0.5) -> str:
    """Estonian when at least `min_share` of the probed windows are confidently Estonian."""
    et = sum(1 for lang, p in votes if lang == "et" and p >= 0.5)
    return "et" if votes and et / len(votes) >= min_share else "other"


def identify(channels: dict[str, np.ndarray], min_voiced: float = 60.0, *,
             cache: DetectionCache | None = None, offset: int = 0) -> LanguageVerdict:
    voiced = sum(audio.voiced_seconds(s) for s in channels.values())
    if voiced < min_voiced:
        return LanguageVerdict(None, [], f"only {voiced:.0f}s of speech")
    cache = {} if cache is None else cache
    votes: list[tuple[str, float]] = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, samples in channels.items():
            for start in audio.probe_windows(samples, count=4):
                begin = start * audio.RATE
                window = samples[begin : begin + 30 * audio.RATE]
                key = name, offset + begin, len(window)
                if key not in cache:
                    clip = Path(tmp) / f"{name}-{start}.wav"
                    audio.write_samples(window, clip)
                    cache[key] = detect_language(clip)
                votes.append(cache[key])
    if not votes:
        return LanguageVerdict(None, [], "no speech windows")
    lang = decide(votes)
    return LanguageVerdict(lang, votes, f"{sum(1 for v in votes if v[0] == 'et')}/{len(votes)} windows Estonian")


def identify_recording(channels: dict[str, np.ndarray], *, early: float = 0.0) -> LanguageVerdict:
    length = max((len(s) for s in channels.values()), default=0) / audio.RATE
    if length <= LANGUAGE_PROBE and not 0 < early < length:
        return identify(channels)
    cache: DetectionCache = {}
    for end in probe_ends(length, early=early):
        stop = round(end * audio.RATE)
        start = max(0, stop - int(LANGUAGE_PROBE * audio.RATE))
        window = {name: samples[start:stop] for name, samples in channels.items()}
        verdict = identify(window, cache=cache, offset=start)
        if verdict.language == "et" or end == length <= LANGUAGE_PROBE:
            return verdict
    return identify(channels, cache=cache)


def transcribe(path: Path, speaker: str, model: Path | None = None, language: str = "et", threads: int = 6) -> list[Segment]:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out"
        cmd = [
            config.WHISPER, "-m", str(model or config.ET_MODEL), "-l", language, "-t", str(threads),
            "--vad", "-vm", str(config.VAD_MODEL), "-oj", "-of", str(out), "-np", "-f", str(path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=6 * 3600)
        if result.returncode != 0:
            raise RuntimeError(f"whisper-cli failed (exit {result.returncode}): {result.stderr[-500:]}")
        data = json.loads(Path(f"{out}.json").read_text(encoding="utf-8", errors="replace"))
    segments = []
    for item in data.get("transcription", []):
        text = item.get("text", "").strip()
        if text and not _is_noise(text):
            segments.append(Segment(item["offsets"]["from"] / 1000, item["offsets"]["to"] / 1000, text, speaker))
    return segments


def _is_noise(text: str) -> bool:
    # whisper's markers for non-speech, e.g. "[Muusika]" or "(naer)"
    return bool(re.fullmatch(r"[\[\(].*[\]\)]|\W*", text))
