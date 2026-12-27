"""Scrolls shared by several sections: day sky, mountains, sea bands, trackside grass, telegraph poles, the boat."""

from painting import *
import sys, time


def pre(a):
    a = np.clip(a, 0, 1)
    o = np.empty(a.shape, np.uint8)
    o[..., :3] = a[..., :3] * a[..., 3:4] * 255 + 0.5
    o[..., 3] = a[..., 3] * 255 + 0.5
    return o


def periodic(a, ov):
    """a has width per+ov; blend the overlap so it tiles"""
    per = a.shape[1] - ov
    o = a[:, :per].copy()
    t = np.linspace(0, 1, ov, dtype=np.float32)[None, :, None]
    t = t * t * (3 - 2 * t)
    A = a[:, :ov].copy()
    Bb = a[:, per : per + ov]
    pa, pb = A.copy(), Bb.copy()
    pa[..., :3] *= pa[..., 3:4]
    pb[..., :3] *= pb[..., 3:4]
    m = pa * t + pb * (1 - t)
    m[..., :3] /= np.maximum(m[..., 3:4], 1e-4)
    o[:, :ov] = m
    return o


def ridge(l, y, amp, seed, col, base=3, oct=6, per=1.05, peaks=()):
    w = l.w
    n = noise1(w + 1, oct, seed, per, base)
    ys = y - n * amp
    X = np.arange(w + 1)
    for px, ph, pw in peaks:
        ys -= ph * np.maximum(0, 1 - np.abs(X - px) / pw) ** 1.25
    l.poly([(0, l.h)] + [(x, ys[x]) for x in range(0, w + 1, 3)] + [(w, l.h)], col)
    return ys


def save(n, a):
    np.save(f"s_{n}.npy", pre(a))
    print(n, a.shape, round(time.time() - TT, 1), flush=True)


TT = time.time()


def sky():
    w = 2500
    l = L(w, H)
    l.grad([(0, hx("4f93b8")), (0.35, hx("93c4cf")), (0.62, hx("f0dfb8")), (1, hx("f6d9a8"))], 0, 640)
    n = noise2(w, H, 21, 5, 6, 2.6)
    yy = np.mgrid[0:H, 0:w][0] / H
    a = l.arr()
    band = np.clip((n - 0.50) * 5, 0, 1) * np.clip(1.15 - yy * 1.3, 0, 1)
    sh = np.clip((np.roll(n, -26, 0) - n) * 7 + 0.55, 0, 1)
    cl = np.array(hx("fff6e2")) * sh[..., None] + np.array(hx("b9c3cf")) * (1 - sh[..., None])
    a[..., :3] = a[..., :3] * (1 - band[..., None]) + cl * band[..., None]
    save("sky", paint(a, ((64, 18, 12), (30, 9, 6)), seed=2, horiz=6)[:700])


def far():
    w = 2700
    pk = [(560, 150, 240), (1310, 235, 330), (1560, 165, 260), (1900, 120, 240), (2300, 210, 300)]
    l = L(w, 900)
    ys = ridge(l, 520, 46, 5, hx("9dbccb"), 5, peaks=pk)
    rng = np.random.RandomState(3)
    for px, ph, pw in pk:
        s = ph / 235
        t = ys[px]
        j = lambda k: rng.rand() * k
        l.poly(
            [(px, t - 2)]
            + [
                (px + dx * s, t + dy * s)
                for dx, dy in (
                    (-62, 66),
                    (-20, 92),
                    (-66, 140),
                    (-6, 126),
                    (26, 190),
                    (40, 110),
                    (104, 150),
                    (66, 74),
                )
            ],
            hx("fdf4e4"),
        )
        l.poly(
            [(px, t - 2)]
            + [
                (px + dx * s, t + dy * s) for dx, dy in ((66, 74), (104, 150), (40, 110), (26, 190), (12, 90))
            ],
            hx("b9cddb"),
        )
    save("far", paint(l.arr(), seed=4, jit=0.05, horiz=0.1)[:640])
    w = 3500
    l = L(w, 900)
    ridge(
        l,
        600,
        52,
        8,
        hx("7ba6ab"),
        6,
        peaks=[(480, 95, 330), (1480, 120, 380), (2500, 80, 420), (3100, 120, 300)],
    )
    r = np.random.RandomState(2)
    for i in range(260):
        x = r.rand() * w
        y = 560 + r.rand() * 50
        l.ell(x, y, 20 + 30 * r.rand(), 5 + 7 * r.rand(), mix(hx("6a979c"), hx("a7c4a8"), r.rand()), 0.6)
    save("mid0", paint(l.arr(), seed=6, jit=0.05)[:640])


def sea():
    l = L(64, 300)
    l.grad([(0, hx("9fced0")), (0.12, hx("6db4bf")), (0.5, hx("3f93a6")), (1, hx("1f6b86"))], 0, 260)
    g = l.arr()[:, :1]
    np.save("s_seabase.npy", g[..., :3].copy())
    r = np.random.RandomState(7)
    per = 2600
    ov = 260
    y = 604.0
    k = 0
    meta = []
    while y < 862:
        h = 5 + (y - 604) * 0.085
        pad = int(6 + h * 0.6)
        v = 22 + 30 + (y + h / 2 - 604) * 2.88
        for var in (0, 1):
            hh = int(h) + 2 * pad
            l = L(per + ov, hh)
            d = (y - 604) / 220
            for i in range(int(92 - 34 * d)):
                x = r.rand() * (per + ov)
                yy = pad + r.rand() * h
                wd = (10 + 95 * d**0.8) * (0.35 + r.rand())
                q = r.rand()
                c = (
                    hx("fff3cf")
                    if q < 0.36
                    else (mix(hx("2c7f98"), hx("3f93a6"), 0.35) if q < 0.70 else hx("8fcdcd"))
                )
                l.line(
                    [(x, yy), (x + wd * 0.5, yy + (r.rand() - 0.5) * 2), (x + wd, yy)],
                    c,
                    1.3 + 4.6 * d * (0.5 + r.rand() * 0.6),
                    0.9,
                )
            a = paint(
                l.arr(),
                ((18 + 30 * d, 2 + 3.4 * d, 1.8 + 2 * d), (8 + 10 * d, 1.4 + 1.4 * d, 1.5 + d)),
                jit=0.05,
                seed=90 + k * 2 + var,
                ang=np.zeros((hh, per + ov), np.float32),
                angj=0.12,
                thr=0.05,
            )
            np.save(f"s_sea{k}_{var}.npy", pre(periodic(a, ov)))
        meta.append((int(y) - pad, v))
        y += h
        k += 1
    np.save("seameta.npy", np.array(meta))
    print("sea bands", k, round(time.time() - TT, 1), flush=True)


def tree(l, r, x, y, s, dk="2c5a45", lt="6c9a4f"):
    l.ell(x, y - s, s * 0.85, s * 1.2, mix(hx(dk), hx(lt), r.rand()))
    l.ell(x - s * 0.25, y - s * 1.35, s * 0.42, s * 0.6, hx("b6c364"), 0.8)


def poplar(l, r, x, y, s):
    l.line([(x, y), (x, y - 60 * s)], hx("6b5a48"), 6 * s)
    for i in range(50):
        v = r.rand()
        q = math.sin(math.pi * min(1, v * 0.9 + 0.12))
        l.ell(
            x + (r.rand() - 0.5) * 44 * s * q,
            y - (34 + 150 * v) * s,
            9 * s * (0.5 + 0.6 * r.rand()),
            14 * s * (0.5 + 0.6 * r.rand()),
            mix(hx("4d7350"), hx("c9c25c"), r.rand() * (1 - abs(r.rand() - 0.3))),
            0.95,
        )


def house(l, r, x, y, s, roof, wall="fbf0dc"):
    w_, h_ = 56 * s, 30 * s
    wl = hx(wall)
    l.poly([(x, y), (x + w_, y), (x + w_, y - h_), (x, y - h_)], wl)
    l.poly(
        [(x + w_ * 0.66, y), (x + w_, y), (x + w_, y - h_), (x + w_ * 0.66, y - h_)],
        mix(wl, hx("6f7f95"), 0.42),
    )
    l.poly(
        [
            (x - 6 * s, y - h_ + 2),
            (x + w_ + 6 * s, y - h_ + 2),
            (x + w_ - 7 * s, y - h_ - 20 * s),
            (x + 7 * s, y - h_ - 20 * s),
        ],
        hx(roof),
    )
    l.poly(
        [
            (x + w_ * 0.6, y - h_ + 2),
            (x + w_ + 6 * s, y - h_ + 2),
            (x + w_ - 7 * s, y - h_ - 20 * s),
            (x + w_ * 0.6, y - h_ - 20 * s),
        ],
        mix(hx(roof), hx("22304a"), 0.35),
    )
    for u in (0.16, 0.42):
        l.poly(
            [
                (x + w_ * u, y - h_ * 0.72),
                (x + w_ * (u + 0.14), y - h_ * 0.72),
                (x + w_ * (u + 0.14), y - h_ * 0.34),
                (x + w_ * u, y - h_ * 0.34),
            ],
            hx("52707c"),
        )


def person(l, r, x, y, s, up, col):
    c = hx(col)
    dk = mix(c, hx("20283a"), 0.35)
    sk = hx("d9a27c")
    hr = hx("2c2426")
    l.line([(x - 2 * s, y), (x - 1.6 * s, y - 9 * s)], hx("3a4258"), 3.2 * s)
    l.line([(x + 2 * s, y), (x + 1.6 * s, y - 9 * s)], hx("2f3648"), 3.2 * s)
    l.line([(x, y - 10 * s), (x, y - 19 * s)], c, 7.4 * s)
    for sd in (-1, 1):
        if up * sd > 0 or up == 2:
            l.line(
                [(x + sd * 3 * s, y - 20 * s), (x + sd * 7 * s, y - 26 * s), (x + sd * 6 * s, y - 34 * s)],
                dk if sd > 0 else c,
                2.6 * s,
            )
            l.ell(x + sd * 6 * s, y - 35 * s, 1.7 * s, 1.7 * s, sk)
        else:
            l.line(
                [(x + sd * 3 * s, y - 20 * s), (x + sd * 5.4 * s, y - 12 * s)], dk if sd > 0 else c, 2.6 * s
            )
    l.ell(x, y - 27 * s, 3.9 * s, 4.5 * s, sk)
    l.ell(x - 0.3 * s, y - 29 * s, 4.2 * s, 3.6 * s, hr)


def near():
    per = 2857
    ov = 300
    l = L(per + ov, 300)
    n = noise1(per + ov + 1, 5, 31, 1, 6)
    r = np.random.RandomState(9)
    l.poly(
        [(0, 300)] + [(x, 58 - n[x] * 13) for x in range(0, per + ov, 4)] + [(per + ov, 300)], hx("5c8a3f")
    )
    for i in range(3600):
        x = r.rand() * (per + ov)
        y = 40 + r.rand() * 85
        l.line(
            [(x, y), (x + 4 + r.rand() * 10, y - 10 - r.rand() * 28)],
            mix(hx("3f6d35"), hx("e6cf5c"), r.rand()),
            3 + 3 * r.rand(),
        )
    for i in range(70):
        x = r.rand() * (per + ov)
        l.ell(x, 36 + r.rand() * 50, 6, 5, hx("fff1d0") if r.rand() < 0.6 else hx("e8705a"))
    a = paint(l.arr(), seed=15)
    a = hblur(a, 42)
    save("near", periodic(a, ov)[:140])
    # shrubs at an in-between depth
    per = 3400
    l = L(per + 200, 260)
    for cx, s in ((300, 1.0), (520, 0.7), (1500, 1.2), (1720, 0.8), (2500, 0.9), (2640, 1.1), (3050, 0.7)):
        for i in range(26):
            a_ = r.rand() * 6.28
            q = r.rand() ** 0.5
            tree(
                l,
                r,
                cx + math.cos(a_) * 70 * q * s,
                190 + math.sin(a_) * 22 * s * q,
                (16 + 16 * r.rand()) * s,
                "2f5f3c",
                "7ba04a",
            )
    a = paint(l.arr(), ((22, 7, 5), (11, 3.2, 2.6)), seed=19)
    save("shrub", hblur(a, 14)[:, :per])


def poles():
    per = 1857
    y0 = 150
    l = L(per * 3, 640)
    cx = per * 1.5
    for k in range(-1, 4):
        x = per * (k + 0.5)
    for a, b, lw in ((38, 60, 2.6), (38 + 0, 60, 0), (84, 64, 2.4), (92, 70, 2.4)):
        if not lw:
            continue
        for k in range(3):
            xa = per * (k - 0.5 + 0)
            pts = [(xa + per * u, a + b * 4 * u * (1 - u)) for u in np.linspace(0, 1, 40)]
            l.line([(p, q) for p, q in pts], hx("3a4750"), lw, 0.60)
    for k in range(3):
        x = per * (k + 0.5)
        l.poly([(x - 11, 640), (x + 11, 640), (x + 8, 14), (x - 8, 14)], hx("5d4a3d"))
        l.poly([(x - 11, 640), (x - 5, 640), (x - 3, 14), (x - 8, 14)], hx("a98a68"))
        for y in (44, 96):
            l.poly([(x - 78, y), (x + 78, y), (x + 78, y + 11), (x - 78, y + 11)], hx("54443a"))
            [l.ell(x + d, y - 7, 5.5, 10, hx("e9efe9")) for d in (-66, -32, 32, 66)]
    a = hblur(paint(l.arr(), ((14, 4, 3), (7, 2, 1.6)), jit=0.05, seed=16), 21)
    save("poles", a[:, per : 2 * per])


def boat():
    l = L(260, 260)
    l.poly([(118, 196), (118, 30), (210, 186)], hx("fff8e8"))
    l.poly([(150, 90), (118, 30), (210, 186), (160, 190)], hx("d6dbe0"))
    l.poly([(110, 196), (110, 60), (56, 188)], hx("e8705a"))
    l.line([(114, 206), (114, 22)], hx("5b4636"), 5)
    l.curve([(34, 198), (120, 204), (224, 196), (204, 226), (130, 234), (58, 226)], hx("8a4a3a"))
    l.curve([(34, 198), (120, 204), (224, 196), (218, 208), (120, 214), (42, 208)], hx("f4e3c4"))
    r = np.random.RandomState(1)
    person(l, r, 176, 204, 1.5, 2, "3f5484")
    save("boat", paint(l.arr(), ((14, 4, 3), (7, 2.2, 1.7), (4, 1.3, 1.2)), jit=0.05, seed=3, thr=0.05))
