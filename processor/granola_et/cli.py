"""granola-et: live | process | drain | login | status | selftest."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import config, granola, jobs


def run_in_background() -> None:
    """Give this process and the whisper-cli it starts macOS background priority, so calls stay smooth."""
    if sys.platform == "darwin":
        prio_darwin_process, prio_darwin_bg = 4, 0x1000  # <sys/resource.h>; not in the os module
        os.setpriority(prio_darwin_process, 0, prio_darwin_bg)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="granola-et")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("process", help="process one finished recording")
    p.add_argument("job", type=Path)
    p.add_argument("--force", action="store_true", help="ignore the retry back-off")
    lv = sub.add_parser("live", help="transcribe a recording while it is being made (started by the capture app)")
    lv.add_argument("job", type=Path)
    sub.add_parser("drain", help="process every queued recording that is due")
    sub.add_parser("login", help="sign in to Granola in the browser")
    sub.add_parser("status", help="list queued jobs")
    sub.add_parser("selftest", help="import a labeled test note twice; the second must be a no-op")
    args = parser.parse_args(argv)

    if args.cmd == "selftest":
        from datetime import datetime
        now = datetime.now().astimezone().replace(microsecond=0)
        call = {
            "title": "granola-et TEST - safe to delete",
            "transcript": "Microphone [00:00:01]: See on granola-et testmärge, selle võib kustutada.\n"
                          "System audio [00:00:05]: Jah, test töötab.",
            "meeting_started_at": now.isoformat(),
            "source": {"app": config.SOURCE_APP, "meeting_id": f"selftest-{now:%Y%m%d}"},
            "transcript_type": "meeting",
        }
        for attempt in (1, 2):
            result = granola.import_part(call)
            print(f"import {attempt}: outcome={result.get('outcome')} url={result.get('url')} read_as={result.get('transcript_read_as')}")
        return 0

    jobs.setup_logging()
    if args.cmd == "login":
        granola.login()
        print("Signed in to Granola.")
        run_in_background()
        with jobs.queue_lock():
            print(json.dumps(jobs.drain(), indent=2))
        return 0
    if args.cmd == "status":
        for job in jobs.jobs():
            state = jobs.read_json(job / "state.json")
            print(job.name, state.get("status", "pending"), state.get("status_detail", ""), state.get("last_error", ""))
        return 0
    run_in_background()
    if args.cmd == "live":
        from . import live
        print(live.run(args.job))
        return 0
    with jobs.queue_lock():
        if args.cmd == "process":
            print(jobs.process(args.job.resolve(), force=args.force))
        else:
            print(json.dumps(jobs.drain(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
