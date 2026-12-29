"""Run the real pipeline (language ID + transcription) on a job folder, but capture the Granola
import instead of sending it. Works on a copy; the source folder is left untouched.

usage: uv run python tools/e2e_dry_run.py <folder with mic.wav/system.wav> <out.json>
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

from granola_et import config, granola, jobs


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    sent: list[dict] = []
    granola.find_title = lambda started, ended: None
    granola.find_imports = lambda title, started: []
    granola.import_part = lambda args: sent.append(args) or {"outcome": "created", "upload_id": "dry"}
    with tempfile.TemporaryDirectory() as tmp:
        config.QUEUE = Path(tmp)
        job = Path(tmp) / "20261210-120000"
        shutil.copytree(src, job)
        (job / "meta.json").write_text(json.dumps({
            "id": job.name, "started_at": "2026-12-10T12:00:00+01:00", "ended_at": "2026-12-10T12:05:00+01:00",
        }))
        jobs.setup_logging()
        status = jobs.process(job)
        left = job.exists()
    out.write_text(json.dumps({"status": status, "job_left_behind": left, "imports": sent}, ensure_ascii=False, indent=2))
    print(status, "imports:", len(sent), "left behind:", left)


if __name__ == "__main__":
    main()
