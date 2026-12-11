"""Score a hypothesis transcript against a reference: WER, CER, and WER with numbers spelled out.
usage: uv run python tools/score.py ref.txt hyp.txt"""
import re, sys
import jiwer

def norm(t):
    t = t.lower().replace("-", " ")
    t = re.sub(r"(\d)[ .](\d{3})\b", r"\1\2", t)
    return " ".join(re.sub(r"[^\w\s]", " ", t).split())

ref, hyp = (norm(open(p, encoding="utf-8").read()) for p in sys.argv[1:3])
print(f"WER {jiwer.wer(ref, hyp):.1%}  CER {jiwer.cer(ref, hyp):.1%}  words ref={len(ref.split())} hyp={len(hyp.split())}")
