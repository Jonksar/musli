"""Simulate a meeting for live mode: write mic.wav / system.wav as they grow (like the capture app),
run the live processor against them, then finalize (meta.json + rename) like the capture app.

usage: uv run python tools/simulate_live.py mic.wav system.wav out.json [--real-import TITLE] [--speed X]
Without --real-import, Granola calls are recorded, not sent.
"""

from __future__ import annotations

import argparse
import json
import struct
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from granola_et import audio, granola, jobs, live

STEP = 0.5  # seconds of audio written per tick, as the capture app's buffers arrive


def header() -> bytes:
    # sizes left at 0 while recording, as an unfinished file would have
    return b"RIFF" + struct.pack("<I", 0) + b"WAVE" + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16) + b"data" + struct.pack("<I", 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mic", type=Path)
    ap.add_argument("system", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--real-import")
    ap.add_argument("--speed", type=float, default=1.0)
    args = ap.parse_args()

    sources = {"mic": audio.load(args.mic), "system": audio.load(args.system)}
    total = max(len(s) for s in sources.values())
    sources = {k: np.pad(v, (0, total - len(v))) for k, v in sources.items()}

    calls: list[dict] = []
    t0 = time.monotonic()
    if args.real_import:
        real = granola.import_part

        def record(a):
            result = real(a)
            calls.append({"t": round(time.monotonic() - t0, 1), "args": a, "result": result})
            return result
        granola.import_part = record
    else:
        granola.find_title = lambda s, e: None

        def record(a):
            calls.append({"t": round(time.monotonic() - t0, 1), "args": a})
            return {"outcome": "imported" if "source" in a else "appended", "upload_id": "dry", "url": "dry"}
        granola.import_part = record
    live.POLL = 2.0
    jobs.setup_logging()

    with tempfile.TemporaryDirectory() as tmp:
        started = datetime.now().astimezone().replace(microsecond=0)
        sid = started.strftime("%Y%m%d-%H%M%S")
        rec = Path(tmp) / f"{sid}.recording"
        rec.mkdir()
        if args.real_import:
            (rec / "state.json").write_text(json.dumps({"title": args.real_import}))
        files = {k: open(rec / f"{k}.wav", "wb") for k in sources}
        for f in files.values():
            f.write(header())
            f.flush()

        result: dict = {}
        worker = threading.Thread(target=lambda: result.update(status=live.run(rec)))
        worker.start()

        step = int(STEP * audio.RATE)
        for i in range(0, total, step):
            for k, f in files.items():
                f.write((np.clip(sources[k][i : i + step], -1, 1) * 32767).astype("<i2").tobytes())
                f.flush()
            time.sleep(STEP / args.speed)
        for f in files.values():
            f.close()
        audio_end = time.monotonic() - t0
        meta = {"id": sid, "started_at": started.isoformat(), "ended_at": datetime.now().astimezone().isoformat()}
        (rec / "meta.json").write_text(json.dumps(meta))
        rec.rename(rec.with_name(sid))
        worker.join(timeout=900)
        done = time.monotonic() - t0
        left = rec.with_name(sid).exists()

    summary = {
        "status": result.get("status"), "audio_seconds": round(total / audio.RATE, 1),
        "audio_written_by": round(audio_end, 1), "finished_at": round(done, 1),
        "lag_after_end": round(done - audio_end, 1), "job_left_behind": left,
        "parts": [{"t": c["t"], "lines": len(c["args"]["transcript"].splitlines()),
                   "more": bool(c["args"].get("more_parts")), "first": "source" in c["args"],
                   "outcome": c.get("result", {}).get("outcome")} for c in calls],
        "url": next((c["result"].get("url") for c in calls if c.get("result")), None),
        "transcript": "\n".join(c["args"]["transcript"] for c in calls),
    }
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "transcript"}, indent=2))


if __name__ == "__main__":
    main()
