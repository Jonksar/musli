"""Audio helpers: repairing interrupted WAVs, measuring speech, reading WAVs that are still growing."""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np

RATE = 16_000
FRAME = 480  # 30 ms
MIN_VOICE_DBFS = -65.0


def ensure_readable(path: Path) -> bool:
    """A crash leaves a WAV header with the wrong length. Rewrite it through ffmpeg if so."""
    if not path.exists() or path.stat().st_size <= 44:
        return False
    try:
        with wave.open(str(path)) as w:
            expected = w.getnframes() * w.getsampwidth() * w.getnchannels() + 44
        if abs(expected - path.stat().st_size) < 4096:
            return True
    except (wave.Error, EOFError):
        pass
    fixed = path.with_suffix(".fixed.wav")
    result = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-i", str(path), "-ar", str(RATE), "-ac", "1", "-c:a", "pcm_s16le", str(fixed)],
        capture_output=True,
    )
    if result.returncode != 0 or not fixed.exists():
        fixed.unlink(missing_ok=True)
        return False
    fixed.replace(path)
    return True


def load(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        data = w.readframes(w.getnframes())
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0


def frame_dbfs(samples: np.ndarray) -> np.ndarray:
    n = len(samples) // FRAME
    if n == 0:
        return np.zeros(0)
    frames = samples[: n * FRAME].reshape(n, FRAME)
    rms = np.sqrt(np.mean(frames**2, axis=1)) + 1e-9
    return 20 * np.log10(rms)


def voiced(db: np.ndarray) -> np.ndarray:
    """Frames louder than the noise floor + 15 dB. Digital silence (pause padding) is not noise."""
    real = db[db > -100]
    if len(real) == 0:
        return np.zeros(len(db), dtype=bool)
    threshold = max(float(np.percentile(real, 10)) + 15, MIN_VOICE_DBFS)
    return db > threshold


def voiced_seconds(samples: np.ndarray) -> float:
    return float(voiced(frame_dbfs(samples)).sum() * FRAME / RATE)


def probe_windows(samples: np.ndarray, count: int = 6, seconds: int = 30) -> list[int]:
    """Start offsets (in seconds) of the most voiced, non-overlapping windows, in time order."""
    db = frame_dbfs(samples)
    per_window = seconds * RATE // FRAME
    n = len(db) // per_window
    if n == 0:
        return [0] if voiced(db).any() else []
    share = voiced(db)[: n * per_window].reshape(n, per_window).mean(axis=1)
    ranked = [i for i in np.argsort(-share) if share[i] > 0.2][:count]
    return sorted(int(i) * seconds for i in ranked)


# --- reading a WAV that the capture app is still writing -------------------------------------

def data_offset(path: Path) -> int | None:
    """Byte offset of the sample data. The size fields are not final while recording, so ignore them."""
    try:
        with open(path, "rb") as f:
            head = f.read(65536)
    except OSError:
        return None
    if head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        return None
    pos = 12
    while pos + 8 <= len(head):
        cid, size = head[pos : pos + 4], int.from_bytes(head[pos + 4 : pos + 8], "little")
        if cid == b"data":
            return pos + 8
        pos += 8 + size + (size & 1)
    return None


def available_seconds(path: Path) -> float:
    off = data_offset(path)
    if off is None:
        return 0.0
    return max(0, path.stat().st_size - off) // 2 / RATE


def read_range(path: Path, start: float, end: float) -> np.ndarray:
    off = data_offset(path)
    if off is None or end <= start:
        return np.zeros(0, dtype=np.float32)
    n0, n1 = int(start * RATE), int(end * RATE)
    with open(path, "rb") as f:
        f.seek(off + 2 * n0)
        raw = f.read(2 * (n1 - n0))
    raw = raw[: len(raw) // 2 * 2]
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def write_samples(samples: np.ndarray, out: Path) -> None:
    pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def quietest_point(channels: list[np.ndarray], start: float) -> float:
    """Time (s, offset by `start`) of the latest 300 ms stretch that is about as quiet as the quietest
    one across all channels: a pause, where a chunk can be cut without splitting a word."""
    n = max(map(len, channels), default=0)
    if n < FRAME:
        return start
    levels = [frame_dbfs(c if len(c) == n else np.pad(c, (0, n - len(c)))) for c in channels]
    level = np.max(np.stack(levels), axis=0)
    smooth = np.convolve(level, np.ones(10) / 10, mode="same")
    best = int(np.flatnonzero(smooth <= smooth.min() + 3)[-1])
    return start + best * FRAME / RATE
