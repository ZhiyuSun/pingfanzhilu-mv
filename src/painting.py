"""Brush-stroke painter: draw flat shapes with cairo, then rebuild them out of thousands of gouache strokes."""

import cairocffi as C, numpy as np, cv2, ctypes, math, os, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"  # every generated file (painted scrolls, envelopes, libraries) lives here
BUILD.mkdir(exist_ok=True)
os.chdir(BUILD)


def font(weight="Bold"):
    """(file, face index) of Noto Serif CJK SC"""
    p = f"/usr/share/fonts/opentype/noto/NotoSerifCJK-{weight}.ttc"
    if os.path.exists(p):
        return p, 2
    f, i = subprocess.run(
        ["fc-match", "-f", "%{file}|%{index}", f"Noto Serif CJK SC:style={weight}"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("|")
    return f, int(i)


W, H = 1920, 1080
lib = ctypes.CDLL("./libpaint.so")
fp = ctypes.POINTER(ctypes.c_float)
lib.paint.argtypes = [fp, fp, fp, ctypes.c_int, ctypes.c_int] + [ctypes.c_float] * 6 + [ctypes.c_int]


def hx(s):
    s = s.lstrip("#")
    return tuple(int(s[i : i + 2], 16) / 255 for i in (0, 2, 4))


def mix(a, b, t):
    return tuple(x * (1 - t) + y * t for x, y in zip(a, b))


class L:
    def __init__(s, w=W, h=H):
        s.s = C.ImageSurface(C.FORMAT_ARGB32, w, h)
        s.c = C.Context(s.s)
        s.w, s.h = w, h

    def arr(s):
        s.s.flush()
        a = np.frombuffer(s.s.get_data(), np.uint8).reshape(s.h, s.w, 4).astype(np.float32) / 255
        al = a[..., 3:4]
        rgb = np.where(al > 0, a[..., 2::-1] / np.maximum(al, 1e-4), 0)
        return np.dstack([rgb, al]).astype(np.float32)

    def poly(s, p, col, al=1):
        s.c.move_to(*p[0])
        [s.c.line_to(*q) for q in p[1:]]
        s.c.close_path()
        s.c.set_source_rgba(*col, al)
        s.c.fill()

    def curve(s, p, col=None, al=1, close=True, lw=None):
        n = len(p)
        c = s.c
        c.move_to(*p[0])
        g = lambda i: p[i % n] if close else p[max(0, min(n - 1, i))]
        for i in range(n if close else n - 1):
            a, b, d, e = g(i - 1), g(i), g(i + 1), g(i + 2)
            c.curve_to(
                b[0] + (d[0] - a[0]) / 6,
                b[1] + (d[1] - a[1]) / 6,
                d[0] - (e[0] - b[0]) / 6,
                d[1] - (e[1] - b[1]) / 6,
                d[0],
                d[1],
            )
        if col is not None:
            c.set_source_rgba(*col, al)
            if lw:
                c.set_line_width(lw)
                c.set_line_cap(C.LINE_CAP_ROUND)
                c.stroke()
            else:
                c.fill()

    def line(s, p, col, lw, al=1):
        c = s.c
        c.set_line_cap(C.LINE_CAP_ROUND)
        c.set_line_join(C.LINE_JOIN_ROUND)
        c.set_line_width(lw)
        c.set_source_rgba(*col, al)
        c.move_to(*p[0])
        [c.line_to(*q) for q in p[1:]]
        c.stroke()

    def ell(s, x, y, rx, ry, col, al=1, rot=0):
        c = s.c
        c.save()
        c.translate(x, y)
        c.rotate(rot)
        c.scale(rx, ry)
        c.arc(0, 0, 1, 0, 7)
        c.restore()
        c.set_source_rgba(*col, al)
        c.fill()

    def grad(s, stops, y0=0, y1=H, x0=0, x1=None):
        g = C.LinearGradient(0, y0, 0, y1)
        [g.add_color_stop_rgb(t, *col) for t, col in stops]
        s.c.set_source(g)
        s.c.rectangle(x0, y0, (x1 or s.w) - x0, y1 - y0)
        s.c.fill()


def noise1(n, oct, seed, per=1.0, base=3):
    r = np.random.RandomState(seed)
    x = np.arange(n)
    y = np.zeros(n)
    a = 1
    for o in range(oct):
        k = base * 2**o + 3
        pts = r.rand(k) * 2 - 1
        t = x / n * (k - 3) + 1
        i = t.astype(int)
        f = t - i
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[np.minimum(i + 2, k - 1)]
        y += a * (
            p1 + 0.5 * f * (p2 - p0 + f * (2 * p0 - 5 * p1 + 4 * p2 - p3 + f * (3 * (p1 - p2) + p3 - p0)))
        )
        a *= per * 0.5
    return y


def noise2(w, h, seed, scale=6, oct=5, st=1):
    r = np.random.RandomState(seed)
    o = np.zeros((h, w), np.float32)
    a = 1
    for i in range(oct):
        k = scale * 2**i
        g = r.rand(int(k * h / w * st) + 3, k + 3).astype(np.float32)
        o += a * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        a *= 0.5
    return (o - o.min()) / (o.max() - o.min())


def angle(a, horiz=0.6):
    g = cv2.GaussianBlur((a[..., :3].mean(2) * a[..., 3]).astype(np.float32), (0, 0), 3)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    jxx, jyy, jxy = [cv2.GaussianBlur(v, (0, 0), 7) for v in (gx * gx, gy * gy, gx * gy)]
    k = horiz * 1e-3
    return (0.5 * np.arctan2(2 * jxy, jxx - jyy - k) + np.pi / 2).astype(np.float32)


def paint(
    a,
    levels=((46, 13, 9), (24, 7, 5), (11, 3.2, 2.6)),
    jit=0.06,
    thr=0.07,
    seed=1,
    ang=None,
    angj=0.5,
    horiz=0.6,
    spill=3,
):
    a = np.ascontiguousarray(a, np.float32)
    d = np.zeros_like(a)
    an = angle(a, horiz) if ang is None else ang
    for i, (l, w, s) in enumerate(levels):
        lib.paint(
            a.ctypes.data_as(fp),
            d.ctypes.data_as(fp),
            an.ctypes.data_as(fp),
            a.shape[1],
            a.shape[0],
            l,
            w,
            s,
            jit * (1 if i == 0 else 0.6),
            0 if i == 0 else thr,
            angj,
            seed + i,
        )
    if spill is not None:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * spill + 1, 2 * spill + 1))
        d[..., 3] *= cv2.GaussianBlur(cv2.dilate(a[..., 3], k), (0, 0), 1.1)
    return np.clip(d, 0, 1)


def over(base, l, op=1):
    al = l[..., 3:4] * op
    return base * (1 - al) + l[..., :3] * al


def hblur(l, n):
    if n < 2:
        return l
    p = l.copy()
    p[..., :3] *= l[..., 3:4]
    k = np.ones((1, int(n)), np.float32) / int(n)
    p = cv2.filter2D(p, -1, k)
    p[..., :3] /= np.maximum(p[..., 3:4], 1e-4)
    return p


def finish(img, seed=5, grain=0.018):
    n = cv2.GaussianBlur(np.random.RandomState(seed).randn(H, W).astype(np.float32), (0, 0), 0.8)
    tex = noise2(W, H, 9, 40, 4) - 0.5
    img = img * (1 + tex[..., None] * 0.06) + n[..., None] * grain
    y, x = np.mgrid[0:H, 0:W]
    v = 1 - 0.28 * (((x / W - 0.5) * 1.25) ** 2 + ((y / H - 0.5) * 1.2) ** 2) * 2
    return np.clip(img * v[..., None], 0, 1)


# ---- interior
WX0, WY0, WX1, WY1 = 132, 66, 1788, 846


def rr(c, x0, y0, x1, y1, r):
    c.new_sub_path()
    c.arc(x1 - r, y0 + r, r, -math.pi / 2, 0)
    c.arc(x1 - r, y1 - r, r, 0, math.pi / 2)
    c.arc(x0 + r, y1 - r, r, math.pi / 2, math.pi)
    c.arc(x0 + r, y0 + r, r, math.pi, 1.5 * math.pi)
    c.close_path()


def interior(pal, mug=True, extra=None, seed=3):
    l = L()
    c = l.c
    l.grad([(0, pal["wallT"]), (0.75, pal["wallB"]), (1, pal["wallB"])])
    # window frame
    rr(c, WX0 - 44, WY0 - 40, WX1 + 44, WY1 + 36, 84)
    c.set_source_rgb(*pal["frameD"])
    c.fill()
    rr(c, WX0 - 34, WY0 - 32, WX1 + 34, WY1 + 26, 78)
    c.set_source_rgb(*pal["frame"])
    c.fill()
    rr(c, WX0 - 10, WY0 - 10, WX1 + 10, WY1 + 8, 62)
    c.set_source_rgb(*pal["frameD"])
    c.fill()
    # table
    l.poly([(250, 1080), (330, 884), (1590, 884), (1670, 1080)], pal["table"])
    l.poly([(330, 884), (1590, 884), (1593, 893), (327, 893)], pal["tableHi"])
    l.poly([(520, 1080), (560, 893), (980, 893), (1000, 1080)], mix(pal["table"], pal["tableHi"], 0.45))
    if extra:
        extra(l, pal)
    # curtains: soft folds with a tie
    for side in (0, 1):
        sg = 1 if side == 0 else -1
        ex_ = 0 if side == 0 else W

        def edge(y):
            t = min(1, max(0, y / 618))
            return (150 - 62 * t**1.7) if y < 618 else 88 + 34 * ((y - 618) / 462) ** 0.7

        N = 46
        for i in range(N):
            u = i / N
            f = 0.5 + 0.5 * math.sin(u * 2 * math.pi * 4.2 + 0.6)
            col = mix(pal["curtD"], pal["curt"], f**1.4 * 0.95)
            col = mix(col, pal["curtD"], 0.25 * (1 - u))
            ys = list(range(-20, 1101, 28))
            L1 = [(ex_ + sg * edge(y) * u * 1.0, y) for y in ys]
            L2 = [(ex_ + sg * edge(y) * (u + 1.35 / N), y) for y in ys]
            l.poly(L1 + L2[::-1], col)
        l.poly(
            [(ex_, 604), (ex_ + sg * 96, 598), (ex_ + sg * 96, 628), (ex_, 640)],
            mix(pal["curt"], pal["tableHi"], 0.35),
        )
    p = paint(l.arr(), ((44, 11, 7), (18, 5, 3.6), (7, 2, 1.6)), jit=0.035, seed=seed, horiz=1.5, thr=0.035)
    # punch hole
    m = L()
    rr(m.c, WX0, WY0, WX1, WY1, 54)
    m.c.set_source_rgba(1, 1, 1, 1)
    m.c.fill()
    cur = L()
    hole = m.arr()[..., 3]
    return p, hole


def mug(l, x, y, s, pal, b=(0.12, 0.25, 0.5)):
    w = pal["mug"]
    d = mix(w, pal["frameD"], 0.45)
    l.ell(x + 4 * s, y + 3 * s, 78 * s, 13 * s, mix(pal["table"], (0, 0, 0), 0.4), 0.6)
    l.c.set_line_width(13 * s)
    l.c.set_source_rgb(*d)
    l.c.save()
    l.c.translate(x + 58 * s, y - 62 * s)
    l.c.scale(1, 1.25)
    l.c.arc(0, 0, 27 * s, -1.5, 1.6)
    l.c.restore()
    l.c.stroke()
    l.curve(
        [
            (x - 54 * s, y - 120 * s),
            (x + 54 * s, y - 120 * s),
            (x + 52 * s, y - 14 * s),
            (x + 34 * s, y + 2 * s),
            (x - 34 * s, y + 2 * s),
            (x - 52 * s, y - 14 * s),
        ],
        w,
    )
    l.poly(
        [(x + 18 * s, y - 118 * s), (x + 54 * s, y - 118 * s), (x + 51 * s, y - 12 * s), (x + 30 * s, y)],
        d,
        0.8,
    )
    l.ell(x, y - 120 * s, 56 * s, 12 * s, b)
    l.ell(x, y - 120 * s, 50 * s, 9 * s, mix(w, (0.4, 0.25, 0.12), 0.55))
    l.line([(x - 50 * s, y - 12 * s), (x + 50 * s, y - 12 * s)], b, 5 * s, 0.8)


PLV = ((30, 8, 5), (13, 3.6, 2.6), (6, 1.8, 1.5))
