"""Word error rate of the Estonian model vs multilingual large-v3-turbo on FLEURS et_ee test clips.

usage: uv run python tools/benchmark.py <fleurs_dir_with_test.tsv_and_test/> [N]
"""

from __future__ import annotations

import csv
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import jiwer

from granola_et import asr, config


def normalize(text: str) -> str:
    text = text.lower().replace("-", " ")
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def main() -> None:
    root = Path(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    by_sentence: dict[str, list[str]] = {}
    for row in csv.reader(open(root / "test.tsv", encoding="utf-8"), delimiter="\t"):
        by_sentence.setdefault(row[0], row)  # FLEURS repeats each sentence; one speaker per sentence
    rows = list(by_sentence.values())[:n]
    models = {"et-turbo-2604 (TalTech)": config.ET_MODEL, "large-v3-turbo (multilingual)": config.LID_MODEL}
    refs: list[str] = []
    hyps: dict[str, list[str]] = {k: [] for k in models}
    elapsed = {k: 0.0 for k in models}
    with tempfile.TemporaryDirectory() as tmp:
        for row in rows:
            src = root / "test" / row[1]
            wav = Path(tmp) / "clip.wav"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-ar", "16000", "-ac", "1", str(wav)], check=True)
            refs.append(normalize(row[2]))
            for name, model in models.items():
                t = time.monotonic()
                segs = asr.transcribe(wav, "x", model=model, language="et")
                elapsed[name] += time.monotonic() - t
                hyps[name].append(normalize(" ".join(s.text for s in segs)))
    print(f"FLEURS et_ee test, {len(refs)} clips")
    for name in models:
        print(f"{name:32s} WER {jiwer.wer(refs, hyps[name]):6.1%}  CER {jiwer.cer(refs, hyps[name]):6.1%}  {elapsed[name]:5.0f}s")
    for name in models:
        worst = sorted(range(len(refs)), key=lambda i: -jiwer.cer(refs[i], hyps[name][i] or "-"))[:3]
        print(f"\n{name} worst clips:")
        for i in worst:
            print(f"  CER {jiwer.cer(refs[i], hyps[name][i] or '-'):.0%}\n    ref: {refs[i]}\n    hyp: {hyps[name][i]}")


if __name__ == "__main__":
    main()
