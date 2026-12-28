"""Pure transcript logic: merging the two channels, formatting, chunking. No I/O."""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

MIC = "Microphone"
SYSTEM = "System audio"
MAX_CHARS = 95_000  # Granola accepts 100k per call; keep headroom for escaping.


@dataclass(frozen=True)
class Segment:
    start: float  # seconds since the recording started
    end: float
    text: str
    speaker: str


def _norm(text: str) -> str:
    return re.sub(r"[^\w]+", " ", text.lower()).strip()


def drop_echo(mic: list[Segment], system: list[Segment], threshold: float = 0.6) -> list[Segment]:
    """Drop microphone segments that are the remote side leaking out of the speakers.

    Without headphones the microphone also hears the call. Those segments overlap a system-audio
    segment in time and say nearly the same words, so the system-audio copy is kept.
    """
    kept = []
    for m in mic:
        mt = _norm(m.text)
        echo = False
        for s in system:
            if s.end < m.start - 1 or s.start > m.end + 1:
                continue
            st = _norm(s.text)
            if mt and st and (mt in st or difflib.SequenceMatcher(None, mt, st).ratio() >= threshold):
                echo = True
                break
        if not echo:
            kept.append(m)
    return kept


def merge(mic: list[Segment], system: list[Segment], context: list[Segment] = ()) -> list[Segment]:
    """Both channels in time order, without mic echo. `context`: system segments just before this
    piece (live mode), used only to spot echo."""
    segments = [s for s in drop_echo(mic, system + list(context)) + system if s.text.strip()]
    return sorted(segments, key=lambda s: (s.start, s.speaker))


def clock(seconds: float) -> str:
    total = max(0, int(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def format_lines(segments: list[Segment]) -> list[str]:
    """One utterance per line as Granola expects: "Speaker [hh:mm:ss]: text"."""
    lines = []
    for seg in segments:
        text = " ".join(seg.text.split())
        if text:
            lines.append(f"{seg.speaker} [{clock(seg.start)}]: {text}")
    return lines


def chunk(lines: list[str], max_chars: int = MAX_CHARS) -> list[str]:
    """Split into parts under max_chars, only between lines whose timestamps differ.

    Granola rejects a part boundary inside a run of lines with the same time.
    """
    parts: list[list[str]] = [[]]
    size = 0
    for line in lines:
        if len(line) + 1 > max_chars:
            line = line[: max_chars - 1]
        cur = parts[-1]
        if cur and size + len(line) + 1 > max_chars:
            # lines sharing the new line's time move with it into the next part
            carry: list[str] = []
            while len(cur) > 1 and line_time(cur[-1]) == line_time(line):
                carry.insert(0, cur.pop())
            parts.append(carry)
            size = sum(len(x) + 1 for x in carry)
        parts[-1].append(line)
        size += len(line) + 1
    return ["\n".join(p) for p in parts if p]


def letters(text: str) -> int:
    """How much was said: letters and digits, without speaker labels and times. Takes our lines and Granola's."""
    said = re.sub(rf"^(?:{MIC}|{SYSTEM})(?: \[[\d:]+\])?: ", "", text, flags=re.MULTILINE)
    return len(re.sub(r"\W", "", said))


def line_time(line: str) -> str:
    m = re.search(r"\[(\d\d:\d\d:\d\d)\]:", line)
    return m.group(1) if m else ""
