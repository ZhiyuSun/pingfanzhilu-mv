"""turns the user's own LRC file into a styled subtitle track (text is read from the file, never typed here)"""

import re
from painting import ROOT

L = []
for ln in open(ROOT / "input" / "lyrics.lrc", encoding="utf-8-sig"):
    m = re.match(r"\s*\[(\d+):(\d+\.\d+)\](.*)", ln)
    if m:
        L.append((int(m[1]) * 60 + float(m[2]), m[3].strip()))
L = [(t, s) for t, s in L if t < 297]  # after this the file only lists the production credits
C = "\u4e00-\u9fff"
rows = []
for (t, s), (n, _) in zip(L, L[1:] + [(297.5, "")]):
    if not s:
        continue
    s = re.sub(rf"(?<=[{C}])\s+(?=[{C}])", "　", s)
    s = re.sub(r"\s{2,}", "　", s)
    rows.append((t - 0.10, min(n - 0.12, t + 6.4), s))
ts = lambda t: f"{int(t//3600)}:{int(t%3600//60):02d}:{t%60:05.2f}"
open("subs.ass", "w", encoding="utf-8").write("""[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: S,Noto Serif CJK SC,52,&H00E9F4FA,&H00E9F4FA,&H50201812,&H90000000,-1,0,0,0,100,100,3,0,1,3,1,2,80,80,30,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
""" + "".join(f"Dialogue: 0,{ts(a)},{ts(b)},S,,0,0,0,,{{\\fad(220,220)\\blur2.2}}{s}\n" for a, b, s in rows))
print(
    len(rows),
    "lines; shortest",
    round(min(b - a for a, b, _ in rows), 2),
    "s; longest text",
    max(len(s) for *_, s in rows),
    "chars",
)
