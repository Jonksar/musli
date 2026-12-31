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


@pytest.mark.parametrize(("fault", "duration"), [
    *((name, 3) for name in ("nominal", "down", "up", "registration", "down-untimed", "up-untimed", "return",
                             "registration-return", "registration-untimed", "up-registration-untimed", "down-recover", "up-recover")),
    *((name, 2) for name in ("initial", "stop", "initial-untimed", "stop-untimed", "stop-fallback-untimed")),
    ("down-tail-old-timeout", 1.02), ("down-tail-old-untimed-bytes", 22.86), ("down-tail-settle", 1.02),
    ("down-tail-reset", 1.04), ("up-tail-reset", 1.01), ("down-tail-group", 1.075), ("up-tail-group", 1.06),
    *((f"{direction}-{event}", seconds) for direction in ("down", "up") for seconds, events in [
        (2, "boundary reset listener timer untimed-listener untimed-timer untimed-failed-listener untimed-stale-listener"),
        (1.02, "tail-before tail-after tail-queued tail-untimed tail-old tail-old-after tail-old-sample-after"),
        (1.06, "tail-gap-pair tail-gap-pair-timeout tail-stale-pair-listener tail-stale-pair-timer"),
        (1.06, "tail-stale-pair-continuation-listener tail-stale-pair-continuation-timer"),
        (2.04, "tail-stale-pair-registration-return-timer"), (1.06, "tail-stale-pair-failed-listener tail-stale-pair-failed-timer"),
        (1.08 if direction == "up" else 1.05, "tail-stale-pair-failed-return-listener tail-stale-pair-failed-return-timer"),
        (1.08, "tail-gap-pair-timer tail-gap-pair-listener"), (45.02, "tail-gap-pair-bytes"),
        (1.04, "tail-failed-listener tail-gap tail-stale"), (0.11, "initial-tail-untimed"), (0.2, "initial-tail-reset"),
    ] for event in events.split()),
])
def test_aggregate_rate_preserves_tone_and_timing(rate_harness, tmp_path, fault, duration):
    wav = tmp_path / "tone.wav"
    subprocess.run([rate_harness, fault, wav], check=True, timeout=15)
    samples = audio.load(wav)
    seconds = min(1, int(duration)) if "-tail-" in fault else int(duration)
    assert len(samples) / 16000 == pytest.approx(duration, abs=0.008)
    if seconds and fault.endswith(("boundary", "reset")):
        assert peak_frequency(samples[15680:16000]) == pytest.approx(6500, abs=100)
    for start in range(0, seconds * 16000, 8000):
        pulse = samples[start:start + 8000]
        assert np.flatnonzero(np.abs(pulse) > 0.15)[0] == pytest.approx(1600, abs=80)
        assert peak_frequency(pulse[2400:4000]) == pytest.approx(6500, abs=10)
    if "-tail-" in fault:
        tail = samples[seconds * 16000:]
        if duration == 0.11:
            assert len(tail[1600:]) / 16000 == pytest.approx(0.01, abs=0.002)
        for marker in (tail, tail[:128], tail[-128:], *([tail[352:480], tail[672:800]] if "pair" in fault else [])):
            assert peak_frequency(marker) == pytest.approx(6500, abs=100)


def test_pause_and_finalize_preserve_both_channels(rate_harness, tmp_path):
    run = subprocess.run([rate_harness, "pause", tmp_path], check=True, timeout=5, capture_output=True)
    folder, = tmp_path.iterdir()
    elapsed, stop = map(float, run.stderr.splitlines()[-1].split())
    meta = json.loads((folder / "meta.json").read_text())
    assert folder.suffix != ".recording" and -0.05 < stop - datetime.fromisoformat(meta["ended_at"]).timestamp() < 1
    for channel, tones in {"mic": [6500, 4500], "system": [6500, 5500, 6500, 5500]}.items():
        samples = audio.load(folder / f"{channel}.wav")
        assert len(samples) / 16000 == pytest.approx(elapsed, abs=0.01)
        width = len(tones) // 2 * 320
        assert np.max(np.abs(samples[width + 80:-width - 80])) < 0.01
        markers = np.concatenate((samples[:width], samples[-width:])).reshape(-1, 320)
        assert [peak_frequency(pulse) for pulse in markers] == pytest.approx(tones, abs=100)


def peak_frequency(samples):
    return np.abs(np.fft.rfft(samples)).argmax() * 16000 / len(samples)
