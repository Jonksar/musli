"""Exercise rate changes and teardown with synthetic Core Audio callbacks."""

import subprocess
from pathlib import Path

import numpy as np
import pytest

from granola_et import audio


@pytest.fixture(scope="module")
def rate_harness(tmp_path_factory):
    executable = tmp_path_factory.mktemp("capture") / "rate_recovery"
    sdk = subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip()
    subprocess.run([
        "clang", "-fobjc-arc", "-O2", "-Wall", "-isysroot", sdk, "-mmacosx-version-min=14.4",
        "-framework", "Foundation", "-framework", "CoreAudio", "-framework", "AVFoundation",
        Path(__file__).with_name("rate_recovery.m"), "-o", executable,
    ], check=True)
    return executable


@pytest.mark.parametrize(("fault", "seconds"), [
    ("nominal", 3), ("initial", 2), ("down", 3), ("up", 3), ("registration", 3), ("stop", 2),
    ("initial-untimed", 2), ("down-untimed", 3), ("up-untimed", 3), ("stop-untimed", 2),
    ("return", 3), ("registration-return", 3), ("stop-fallback-untimed", 2),
    ("registration-untimed", 3), ("up-registration-untimed", 3),
    ("down-tail-old-timeout", 1), ("down-tail-old-untimed-bytes", 1),
    ("down-recover", 3), ("up-recover", 3), ("down-tail-settle", 1),
    *[(f"{direction}-{event}", 2) for direction in ("down", "up")
      for event in ("boundary", "reset", "listener", "timer", "untimed-listener", "untimed-timer", "untimed-failed-listener")],
    *[(f"{direction}-tail-{event}", 1) for direction in ("down", "up")
      for event in ("before", "after", "queued", "untimed", "old", "old-after")],
])
def test_aggregate_rate_preserves_tone_and_timing(rate_harness, tmp_path, fault, seconds):
    wav = tmp_path / "tone.wav"
    subprocess.run([rate_harness, fault, wav], check=True, timeout=15)
    samples = audio.load(wav)
    tail = "-tail-" in fault
    extra = 21.86 if fault.endswith("bytes") else 0.02 if tail else 0
    assert len(samples) / 16000 == pytest.approx(seconds + extra, abs=0.008)
    if fault.endswith(("boundary", "reset")):
        assert peak_frequency(samples[15680:16000]) == pytest.approx(6500, abs=100)
    for second in range(seconds):
        onsets = []
        for half in (0, 8000):
            start = second * 16000 + half
            pulse = samples[start:start + 8000]
            onsets.append((start + np.flatnonzero(np.abs(pulse) > 0.15)[0]) / 16000)
            assert peak_frequency(pulse[2400:4000]) == pytest.approx(6500, abs=10)
        assert onsets == pytest.approx([second + 0.1, second + 0.6], abs=0.005)
    if tail:
        assert peak_frequency(samples[seconds * 16000:]) == pytest.approx(6500, abs=100)


def test_pause_and_finalize_preserve_both_channels(rate_harness, tmp_path):
    run = subprocess.run([rate_harness, "pause", tmp_path], check=True, timeout=5, capture_output=True)
    folder, = tmp_path.iterdir()
    assert folder.suffix != ".recording" and (folder / "meta.json").exists()
    for channel in ("mic", "system"):
        samples = audio.load(folder / f"{channel}.wav")
        assert len(samples) / 16000 == pytest.approx(float(run.stderr.splitlines()[-1]), abs=0.01)
        assert np.max(np.abs(samples[800:-800])) < 0.01
        for marker in (samples[:320], samples[-320:]):
            assert peak_frequency(marker) == pytest.approx(6500, abs=100)


def peak_frequency(samples):
    spectrum = np.abs(np.fft.rfft(samples))
    return np.fft.rfftfreq(len(samples), 1 / 16000)[spectrum.argmax()]
