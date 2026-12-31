"""Exercise rate changes and teardown with synthetic Core Audio callbacks."""

import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from granola_et import audio


@pytest.fixture(scope="module")
def rate_harness(tmp_path_factory):
    executable = tmp_path_factory.mktemp("capture") / "rate_recovery"
    subprocess.run([
        "xcrun", "--sdk", "macosx", "clang", "-fobjc-arc", "-O2", "-Wall", "-mmacosx-version-min=14.4",
        "-framework", "Foundation", "-framework", "CoreAudio", "-framework", "AVFoundation",
        Path(__file__).with_name("rate_recovery.m"), "-o", executable,
    ], check=True)
    return executable


def record(rate_harness, tmp_path, scenario):
    wav = tmp_path / "tone.wav"
    subprocess.run([rate_harness, scenario, wav], check=True, timeout=15)
    return audio.load(wav)


@pytest.mark.parametrize(("direction", "pair_samples"), [("down", 1280), ("up", 320)], ids=["48-to-24", "24-to-48"])
@pytest.mark.parametrize("event", [
    "listener", "timer", "registration-timer", "failed-listener", "failed-timer", "misleading", "queued-tail",
])
def test_nominal_rate_preserves_pitch_and_timing(rate_harness, tmp_path, direction, pair_samples, event):
    samples = record(rate_harness, tmp_path, f"{direction}-{event}")
    transient = event.startswith("failed-")
    next_second = 16320 if transient else 16000
    end = next_second + (32000 if transient else 16000)
    for start in (0, 8000, *range(next_second, end, 8000)):
        pulse = samples[start:start + 8000]
        assert np.flatnonzero(np.abs(pulse) > 0.15)[0] == pytest.approx(1600, abs=80)
        assert peak_frequency(pulse[2400:4000]) == pytest.approx(6500, abs=10)
    if transient:
        assert peak_frequency(samples[16080:16240]) == pytest.approx(6500, abs=100)
    tail = samples[end:]
    tail_samples = {"misleading": pair_samples + 9920, "queued-tail": 320}.get(event, 0)
    assert len(samples) == pytest.approx(end + tail_samples, abs=80)
    if tail_samples:
        assert peak_frequency(tail[-128:]) == pytest.approx(6500, abs=100)
    if event == "misleading":
        for end in (pair_samples // 2, pair_samples):
            assert peak_frequency(tail[end - 128:end]) == pytest.approx(6500, abs=100)
        assert peak_frequency(tail[pair_samples + 80:pair_samples + 9520]) == pytest.approx(5500, abs=10)


@pytest.mark.parametrize(("event", "duration"), [
    ("recover-listener", 0.10), ("recover-timer", 0.10), ("recover-final", 0.10),
    ("fallback-time", 0.10), ("fallback-size", 1_048_576 / 44_100), ("fallback-stop", 0.10),
    *((f"{direction}-{event}", 1.10) for direction in ("down", "up")
      for event in ("recover-final", "recover-unchanged", "fallback-time", "fallback-stop")),
    ("down-fallback-size", 1 + 1_048_576 / 48_000), ("up-fallback-size", 1 + 1_048_576 / 24_000),
])
def test_unknown_audio_keeps_pitch_and_length(rate_harness, tmp_path, event, duration):
    samples = record(rate_harness, tmp_path, event)
    assert len(samples) / 16000 == pytest.approx(duration, abs=0.004)
    start = 16000 if event.startswith(("down-", "up-")) else 0
    for marker in (samples[start + 80:start + 240], samples[-240:-80]):
        assert peak_frequency(marker) == pytest.approx(6500, abs=100)


@pytest.mark.parametrize("scenario", [
    "pause", "pause-timestamped", "pause-recover", "pause-delayed", "pause-recover-delayed",
])
def test_pause_and_finalize_preserve_both_channels(rate_harness, tmp_path, scenario):
    run = subprocess.run([rate_harness, scenario, tmp_path], check=True, timeout=5, capture_output=True)
    folder, = tmp_path.iterdir()
    elapsed, stop = map(float, run.stderr.splitlines()[-1].split())
    expected_duration = elapsed + (0.04 if scenario.endswith("delayed") else 0)
    meta = json.loads((folder / "meta.json").read_text())
    assert folder.suffix != ".recording" and -0.05 < stop - datetime.fromisoformat(meta["ended_at"]).timestamp() < 1
    for channel, head in {"mic": [6500], "system": [6500, 5500]}.items():
        tail = [3500, 6500, 5500]
        if scenario == "pause":
            tail = [4500] if channel == "mic" else [6500, 5500]
        samples = audio.load(folder / f"{channel}.wav")
        assert len(samples) / 16000 == pytest.approx(expected_duration, abs=0.01)
        first, last = len(head) * 320, len(tail) * 320
        assert np.max(np.abs(samples[first + 80:-last - 80])) < 0.01
        markers = np.concatenate((samples[:first], samples[-last:])).reshape(-1, 320)
        assert [peak_frequency(pulse) for pulse in markers] == pytest.approx(head + tail, abs=100)


def peak_frequency(samples):
    return np.abs(np.fft.rfft(samples)).argmax() * 16000 / len(samples)
