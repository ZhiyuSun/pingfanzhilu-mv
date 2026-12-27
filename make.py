#!/usr/bin/env python3
"""从原曲和代码生成整支 MV。

python make.py all              从头到尾：准备 -> 画长卷 -> 渲染 -> 合成
python make.py prepare          编译 C 库，解码歌曲，提取鼓点和能量
python make.py paint            画所有窗外长卷、人物和倒影
python make.py render [-j 2]    渲染画面（可中断，重跑会跳过已完成的片段）
python make.py join             拼接，压字幕，配原曲
python make.py still 88 200     只画第 88、200 拍的画面，看效果用
python make.py covers           生成各平台封面
"""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC, BUILD, OUT, INPUT = ROOT / "src", ROOT / "build", ROOT / "out", ROOT / "input"
sys.path.insert(0, str(SRC))
FRAMES, CHUNK = 9058, 600

# 每组在单独的进程里画，顺序有依赖：core 需要 audio.npz，scrolls_a 需要 scrolls_common
PAINTERS = [
    ("scrolls_common", "sky far sea near poles boat"),
    ("scrolls_a", "dawnsky dusksky nightsky stormsky station landA landB duskland skyline city storm"),
    ("scrolls_a", "nearD oncoming portraits"),
    ("scrolls_b", "tunnel reflbg palesky landG life goldsky gold landJ child"),
]
# (模块, 场景类, 起始帧, 结束帧)
SCENES = [
    ("scenes_a", "S1", 0, 4116),
    ("scenes_b", "TUN", 4116, 5444),
    ("scenes_b", "DAY", 5444, 7459),
    ("scenes_b", "SEA", 7459, 8209),
    ("scenes_b", "END", 8209, FRAMES),
]


def run(*cmd, **kw):
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def song():
    files = sorted(INPUT.glob("*.mp3")) + sorted(INPUT.glob("*.flac")) + sorted(INPUT.glob("*.wav"))
    if not files:
        sys.exit("请先把歌曲放进 input/，见 input/README.md")
    return files[0]


def prepare():
    BUILD.mkdir(exist_ok=True)
    for name in ("comp", "paint"):
        run(
            "gcc",
            "-O3",
            "-march=native",
            "-ffast-math",
            "-shared",
            "-fPIC",
            SRC / "native" / f"{name}.c",
            "-o",
            BUILD / f"lib{name}.so",
            "-lm",
        )
    run(
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-i",
        song(),
        "-map",
        "0:a",
        "-ac",
        "1",
        "-ar",
        "22050",
        "-c:a",
        "pcm_s16le",
        BUILD / "song.wav",
    )
    run(sys.executable, SRC / "audio.py", stdout=subprocess.DEVNULL)


def paint():
    for module, names in PAINTERS:
        code = f"import {module} as m\nfor n in {names.split()!r}: getattr(m, n)()"
        run(sys.executable, "-c", code, env={**os.environ, "PYTHONPATH": str(SRC)})
    run(
        sys.executable,
        "-c",
        "from core import Cabin; Cabin((0, 1, 2))",
        env={**os.environ, "PYTHONPATH": str(SRC)},
    )


def pieces():
    for module, cls, a, b in SCENES:
        for f in range(a, b, CHUNK):
            yield module, cls, f, min(b, f + CHUNK)


def render_piece(module, cls, a, b):
    import importlib

    from core import FPS, H, W

    scene = getattr(importlib.import_module(module), cls)()
    dst = BUILD / "parts" / f"{a:05d}.mp4"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name("tmp_" + dst.name)
    cmd = f"ffmpeg -v error -y -f rawvideo -pix_fmt rgb24 -s {W}x{H} -r {FPS} -i - -c:v libx264 -crf 19 -preset veryfast -pix_fmt yuv420p -g 60 -bf 2"
    enc = subprocess.Popen(cmd.split() + [str(tmp)], stdin=subprocess.PIPE)
    for f in range(a, b):
        enc.stdin.write(scene.frame(f).tobytes())
    enc.stdin.close()
    if enc.wait():
        sys.exit(f"编码失败：{dst}")
    tmp.replace(dst)


def render(jobs):
    (BUILD / "parts").mkdir(exist_ok=True)
    todo = [p for p in pieces() if not (BUILD / "parts" / f"{p[2]:05d}.mp4").exists()]
    t0 = time.time()

    def one(p):
        run(sys.executable, __file__, "_piece", *p)
        print(f"第 {p[2]}-{p[3]} 帧完成，已用 {(time.time() - t0) / 60:.1f} 分钟", flush=True)

    with ThreadPoolExecutor(jobs) as ex:
        list(ex.map(one, todo))


def join():
    OUT.mkdir(exist_ok=True)
    (BUILD / "parts.txt").write_text("".join(f"file 'parts/{p[2]:05d}.mp4'\n" for p in pieces()))
    subs = []
    if (INPUT / "lyrics.lrc").exists():
        run(sys.executable, SRC / "subtitles.py")
        subs = ["-vf", "ass=subs.ass"]
    else:
        print("没有 input/lyrics.lrc，生成不带字幕的版本")
    dst = OUT / "pingfanzhilu_mv.mp4"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "concat",
        "-i",
        "parts.txt",
        "-i",
        song(),
        "-map",
        "0:v",
        "-map",
        "1:a",
        *subs,
    ]
    cmd += "-af afade=t=out:st=299.5:d=2.3 -c:v libx264 -preset veryfast -crf 23 -pix_fmt yuv420p -c:a aac -b:a 192k -movflags +faststart -shortest".split()
    run(*cmd, dst, cwd=BUILD)
    print(dst)


def still(beats):
    import cv2

    import scenes_a
    import scenes_b
    from core import FR

    OUT.mkdir(exist_ok=True)
    made = {}
    for b in beats:
        f = max(0, min(FRAMES - 1, FR(b)))
        module, cls = next((m, c) for m, c, lo, hi in SCENES if lo <= f < hi)
        if cls not in made:
            made[cls] = getattr({"scenes_a": scenes_a, "scenes_b": scenes_b}[module], cls)()
        dst = OUT / f"still_{b:g}.jpg"
        cv2.imwrite(str(dst), made[cls].frame(f)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])
        print(dst)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_piece":
        render_piece(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
        sys.exit()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices="all prepare paint render join still covers".split())
    ap.add_argument("beats", nargs="*", type=float)
    ap.add_argument("-j", "--jobs", type=int, default=max(1, (os.cpu_count() or 2)))
    o = ap.parse_args()
    if o.step in ("all", "prepare"):
        prepare()
    if o.step in ("all", "paint"):
        paint()
    if o.step in ("all", "render"):
        render(o.jobs)
    if o.step in ("all", "join"):
        join()
    if o.step == "still":
        still(o.beats)
    if o.step == "covers":
        run(sys.executable, SRC / "covers.py")
