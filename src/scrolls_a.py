"""scrolls for the first half. all land strips are placed on one absolute land axis LX(g)"""

from core import *
import time
from scrolls_common import tree, poplar, house, person

LX = lambda g: RL * Z(g)
XS = 1000.0
CB = lambda g: LX(g) + XS + 27  # where his foot comes down at beat g (screen x 1000)
TT = time.time()


def save(n, a):
    np.save(f"s_{n}.npy", pre(a))
    print(n, a.shape, round(time.time() - TT, 1), flush=True)


def feather(a, l=0, r=0):
    if l:
        a[:, :l, 3] *= np.linspace(0, 1, l, dtype=np.float32)[None]
    if r:
        a[:, -r:, 3] *= np.linspace(1, 0, r, dtype=np.float32)[None]
    return a


def bp(
    l,
    x,
    y,
    h,
    top,
    bot,
    hair="short",
    hc="2c2426",
    d=1,
    a1=(12, 16),
    a2=(-12, 16),
    legs=(5, -5),
    sit=False,
    lean=0,
    skirt=False,
    sk="d9a27c",
    hat=None,
    apron=None,
):
    """a person, h px tall, feet at y. arm angles: 0 down, + forward"""
    T, B_ = hx(top), hx(bot)
    D = mix(T, hx("1c2030"), 0.35)
    up = (math.sin(math.radians(lean)) * d, -math.cos(math.radians(lean)))
    hip = (x, y - (0.46 if not sit else 0.25) * h)
    at = lambda r: (hip[0] + up[0] * r * h, hip[1] + up[1] * r * h)
    v = lambda p, a, r: (
        p[0] + d * math.sin(math.radians(a)) * r * h,
        p[1] + math.cos(math.radians(a)) * r * h,
    )
    S_ = hx(sk)

    def arm(a, c):
        sh = at(0.27)
        e = v(sh, a[0], 0.15)
        q = v(e, a[0] + a[1], 0.14)
        cap(l, sh, e, 0.036 * h, 0.030 * h, c)
        cap(l, e, q, 0.028 * h, 0.020 * h, c)
        l.ell(q[0], q[1], 0.024 * h, 0.024 * h, S_)

    arm(a2, D)
    for i, a in enumerate(legs[::-1]):
        c = B_ if i else mix(B_, hx("10131c"), 0.3)
        if sit:
            k = v(hip, 82 + a * 0.4, 0.22)
            f = v(k, 4 + a * 0.3, 0.23)
        else:
            k = v(hip, a, 0.23)
            f = v(k, a * 0.4 - (4 if a < 0 else 0), 0.23)
        cap(l, hip, k, 0.050 * h, 0.040 * h, c)
        cap(l, k, f, 0.038 * h, 0.028 * h, c)
        cap(l, f, (f[0] + d * 0.05 * h, f[1] + 0.005 * h), 0.022 * h, 0.018 * h, hx("2a2628"))
    if skirt:
        l.poly(
            [
                (hip[0] - 0.07 * h, hip[1] - 0.05 * h),
                (hip[0] + 0.07 * h, hip[1] - 0.05 * h),
                (hip[0] + 0.13 * h, hip[1] + 0.24 * h),
                (hip[0] - 0.13 * h, hip[1] + 0.24 * h),
            ],
            B_,
        )
    cap(l, at(0.0), at(0.26), 0.070 * h, 0.074 * h, T)
    q = at(0.13)
    cap(
        l,
        (q[0] - d * 0.03 * h, q[1] + 0.10 * h),
        (q[0] - d * 0.03 * h, q[1] - 0.10 * h),
        0.036 * h,
        0.040 * h,
        D,
        0.6,
    )
    if apron:
        l.poly(
            [
                (at(0.2)[0] - 0.02 * h, at(0.2)[1]),
                (at(0.2)[0] + d * 0.08 * h, at(0.2)[1]),
                (hip[0] + d * 0.10 * h, hip[1] + 0.14 * h),
                (hip[0] - d * 0.02 * h, hip[1] + 0.14 * h),
            ],
            hx(apron),
        )
    cap(l, at(0.28), at(0.34), 0.028 * h, 0.028 * h, mix(S_, hx("3a2020"), 0.25))
    c = at(0.42)
    l.ell(c[0] + d * 0.008 * h, c[1], 0.062 * h, 0.072 * h, S_)
    H_ = hx(hc)
    if hair != "bald":
        l.curve(
            [
                (c[0] + d * 0.055 * h, c[1] - 0.035 * h),
                (c[0] + d * 0.02 * h, c[1] - 0.085 * h),
                (c[0] - d * 0.05 * h, c[1] - 0.075 * h),
                (c[0] - d * 0.078 * h, c[1] - 0.005 * h),
                (c[0] - d * 0.055 * h, c[1] + (0.045 if hair in ("short", "cap", "bun") else 0.095) * h),
                (c[0] - d * 0.02 * h, c[1] + 0.02 * h),
                (c[0] - d * 0.005 * h, c[1] - 0.03 * h),
            ],
            H_,
        )
    if hair == "bun":
        l.ell(c[0] - d * 0.075 * h, c[1] - 0.05 * h, 0.034 * h, 0.034 * h, H_)
    if hat:
        l.curve(
            [
                (c[0] + d * 0.10 * h, c[1] - 0.035 * h),
                (c[0] + d * 0.055 * h, c[1] - 0.085 * h),
                (c[0] - d * 0.01 * h, c[1] - 0.105 * h),
                (c[0] - d * 0.07 * h, c[1] - 0.06 * h),
                (c[0] - d * 0.065 * h, c[1] - 0.03 * h),
            ],
            hx(hat),
        )
    arm(a1, mix(T, (1, 1, 1), 0.08))
    return at


def dawnsky():
    w = 2600
    l = L(w, H)
    l.grad(
        [
            (0, hx("1f2f57")),
            (0.30, hx("43558a")),
            (0.55, hx("a9839b")),
            (0.74, hx("ee9f7c")),
            (0.92, hx("ffd08e")),
            (1, hx("ffdf9f")),
        ],
        0,
        620,
    )
    n = noise2(w, H, 61, 4, 6, 3.4)
    yy = np.mgrid[0:H, 0:w][0] / H
    a = l.arr()
    band = np.clip((n - 0.52) * 5, 0, 1) * np.clip(1.2 - yy * 1.5, 0, 1)
    sh = np.clip((np.roll(n, -24, 0) - n) * 7 + 0.45, 0, 1)[..., None]
    cl = np.array(hx("f2a184")) * sh + np.array(hx("4d5380")) * (1 - sh)
    a[..., :3] = a[..., :3] * (1 - band[..., None]) + cl * band[..., None]
    r = np.random.RandomState(1)
    b = paint(a, ((64, 18, 12), (30, 9, 6)), seed=2, horiz=6)
    l = L(w, H)
    [
        l.ell(
            r.rand() * w,
            r.rand() ** 1.6 * 300,
            1 + 1.6 * r.rand(),
            1 + 1.6 * r.rand(),
            hx("fff4dc"),
            0.3 + 0.6 * r.rand(),
        )
        for _ in range(70)
    ]
    b[..., :3] = over(b[..., :3], l.arr())
    save("skyA", b[:700])


def dusksky():
    w = 2600
    l = L(w, H)
    l.grad(
        [
            (0, hx("2c3566")),
            (0.32, hx("7a5688")),
            (0.58, hx("e07a63")),
            (0.78, hx("ffab5c")),
            (1, hx("ffd27c")),
        ],
        0,
        620,
    )
    n = noise2(w, H, 71, 4, 6, 3.2)
    yy = np.mgrid[0:H, 0:w][0] / H
    a = l.arr()
    band = np.clip((n - 0.48) * 5, 0, 1) * np.clip(1.25 - yy * 1.45, 0, 1)
    sh = np.clip((np.roll(n, -24, 0) - n) * 7 + 0.45, 0, 1)[..., None]
    cl = np.array(hx("ff9b6a")) * sh + np.array(hx("5a406f")) * (1 - sh)
    a[..., :3] = a[..., :3] * (1 - band[..., None]) + cl * band[..., None]
    save("skyC", paint(a, ((64, 18, 12), (30, 9, 6)), seed=3, horiz=6)[:700])


def nightsky():
    w = 2600
    l = L(w, H)
    l.grad([(0, hx("0c1230")), (0.45, hx("1f2453")), (0.75, hx("4a2f68")), (1, hx("a14a6b"))], 0, 640)
    n = noise2(w, H, 81, 4, 6, 3)
    yy = np.mgrid[0:H, 0:w][0] / H
    a = l.arr()
    band = np.clip((n - 0.5) * 4, 0, 1) * 0.7
    cl = np.array(hx("5a3f72"))[None, None]
    a[..., :3] = a[..., :3] * (1 - band[..., None]) + cl * band[..., None]
    r = np.random.RandomState(1)
    b = paint(a, ((64, 18, 12), (30, 9, 6)), seed=4, horiz=6)
    save("skyD", b[:700])


def stormsky():
    w = 2600
    l = L(w, H)
    l.grad([(0, hx("0d1322")), (0.5, hx("222f45")), (0.85, hx("43566a")), (1, hx("5f7480"))], 0, 640)
    n = noise2(w, H, 91, 4, 7, 2.2)
    a = l.arr()
    sh = np.clip((np.roll(n, -34, 0) - n) * 6 + 0.45, 0, 1)[..., None]
    cl = np.array(hx("66798a")) * sh + np.array(hx("0e1420")) * (1 - sh)
    band = np.clip((n - 0.36) * 3.4, 0, 1)[..., None]
    a[..., :3] = a[..., :3] * (1 - band) + cl * band
    save("skyE", paint(a, ((70, 22, 14), (34, 11, 7)), seed=5, horiz=3)[:760])


def station():
    w = 3600
    l = L(w, H)
    r = np.random.RandomState(3)
    l.poly([(0, H), (0, 742), (3300, 742), (3440, H)], hx("9b8f86"))
    l.poly([(0, 742), (3300, 742), (3306, 754), (0, 754)], hx("efe0c4"))
    [
        l.line(
            [(x, 770 + r.rand() * 60), (x + 60 + r.rand() * 90, 770 + r.rand() * 60)], hx("85796f"), 3, 0.5
        )
        for x in range(0, 3300, 30)
    ]
    l.poly([(0, 760), (3310, 760), (3314, 772), (0, 772)], hx("d9a83c"))
    l.poly([(0, 64), (2900, 64), (2960, 132), (0, 132)], hx("4a5a62"))
    l.poly([(0, 120), (2950, 120), (2960, 140), (0, 140)], hx("2f3a44"))
    [l.line([(x, 66), (x + 16, 130)], hx("5f727a"), 4) for x in range(0, 2900, 46)]
    for x in range(260, 2900, 520):
        l.poly([(x - 15, 742), (x + 15, 742), (x + 12, 136), (x - 12, 136)], hx("6d7a78"))
        l.poly([(x + 3, 742), (x + 15, 742), (x + 12, 136), (x + 3, 136)], hx("47534f"))
        l.poly([(x - 40, 136), (x + 40, 136), (x + 12, 190), (x - 12, 190)], hx("55625f"))
        l.poly([(x - 20, 742), (x + 20, 742), (x + 20, 716), (x - 20, 716)], hx("8a4a3a"))
        if x > 2600:
            continue
        l.line([(x + 230, 136), (x + 230, 186)], hx("2c3438"), 4)
        l.poly([(x + 206, 200), (x + 254, 200), (x + 244, 184), (x + 216, 184)], hx("3a4448"))
        l.ell(x + 230, 203, 17, 8, hx("ffe6a0"))
    # bench, crates, waiting-room wall
    for x in (560, 1750):
        l.poly([(x, 700), (x + 190, 700), (x + 190, 688), (x, 688)], hx("8a5a3c"))
        l.poly([(x, 672), (x + 190, 672), (x + 190, 650), (x, 650)], hx("9c6a46"))
        [l.line([(q, 742), (q, 652)], hx("3a3436"), 6) for q in (x + 14, x + 176)]
    l.poly([(2160, 742), (2300, 742), (2300, 650), (2160, 650)], hx("a97f4f"))
    l.line([(2160, 696), (2300, 696)], hx("7a5a36"), 5)
    l.poly([(2190, 650), (2270, 650), (2270, 590), (2190, 590)], hx("8a6a44"))
    a0 = [None, None]
    for v in (0, 1):
        pass
    base = l.arr()
    for v in (0, 1):
        l2 = L(w, H)
        # those who came to see him off
        bp(
            l2,
            1130,
            748,
            232,
            "6b5a4c",
            "3a3a44",
            "short",
            "8d8a86",
            1,
            (150 if v else 172, -12),
            (-8, 10),
            (4, -4),
            lean=2,
        )
        bp(l2, 1040, 750, 212, "9c4a4a", "3f3a48", "bun", "55504f", 1, (24, 84), (18, 78), (3, -3), lean=4)
        bp(
            l2,
            1900,
            748,
            220,
            "3f5f6a",
            "2c3444",
            "cap",
            "2c2426",
            -1,
            (20, 30),
            (-6, 8),
            (4, -4),
            hat="22344a",
        )
        bp(l2, 2420, 748, 216, "b08a4a", "4a3f3a", "short", "2c2426", 1, (16, 10), (-22, 16), (16, -14))
        bp(l2, 640, 700, 214, "5c6b5a", "3a3f38", "short", "8d8a86", 1, (40, 40), (30, 40), (2, 8), sit=True)
        l2.poly([(2452, 744), (2506, 744), (2506, 690), (2452, 690)], hx("7a3f34"))
        l2.line([(2466, 690), (2466, 676), (2492, 676), (2492, 690)], hx("4a2a24"), 4)
        a = base.copy()
        b = l2.arr()
        al = b[..., 3:]
        o = al + a[..., 3:] * (1 - al)
        a[..., :3] = (b[..., :3] * al + a[..., :3] * a[..., 3:] * (1 - al)) / np.maximum(o, 1e-4)
        a[..., 3:] = o
        save(
            f"station{v}",
            paint(a, ((40, 12, 8), (18, 5, 3.6), (8, 2.4, 2)), seed=12, jit=0.05, thr=0.05)[40:840],
        )


def fieldbase(l, r, x0, x1, gl, cols, edge, ecol, dens=1):
    c = l.c
    pts = [(x0, H)] + [(x, gl(x)) for x in range(int(x0), int(x1) + 6, 6)] + [(x1, H)]
    l.poly(pts, hx(cols[0]))
    c.save()
    c.move_to(*pts[0])
    [c.line_to(*p) for p in pts[1:]]
    c.close_path()
    c.clip()
    n = int(34 * dens * (x1 - x0) / 2100)
    for i in range(n):
        y = 662 + r.rand() ** 1.5 * 190
        x = x0 - 200 + r.rand() * (x1 - x0 + 200)
        wd = 300 + r.rand() * 760
        hh = 5 + (y - 662) * 0.16
        l.poly(
            [(x, y), (x + wd, y - 1), (x + wd + 40, y + hh), (x - 50, y + hh)], hx(cols[r.randint(len(cols))])
        )
    c.restore()
    for i in range(int((x1 - x0) / 5)):
        x = x0 + r.rand() * (x1 - x0)
        y = gl(x) + 2
        l.line(
            [(x, y + 3), (x + 3 + r.rand() * 5, y - 5 - r.rand() * 13)],
            mix(hx(edge), hx(ecol), r.rand()),
            2 + 2 * r.rand(),
        )


def landA():
    x0 = LX(0) + 500
    w = int(LX(76) - x0) + 200
    l = L(w, H)
    r = np.random.RandomState(21)
    n = noise1(w + 10, 6, 31, 1.0, int(w / 200))
    gl = lambda x: 654 - n[int(max(0, min(w, x)))] * 4
    # behind: groves, villages, brick kiln, pagoda
    X = 300
    while X < w - 300:
        k = r.randint(5)
        if k == 0:
            [
                poplar(l, r, X + i * (66 + r.rand() * 30), gl(X) + 6, 0.9 + r.rand() * 0.5)
                for i in range(2 + r.randint(4))
            ]
            X += 420
        elif k == 1:
            for i in range(3 + r.randint(3)):
                house(
                    l,
                    r,
                    X + i * 82 + r.rand() * 16,
                    gl(X) + 4,
                    1.0 + r.rand() * 0.5,
                    ["5b7486", "6d6a68", "8c4b3c"][r.randint(3)],
                )
            [tree(l, r, X - 30 + r.rand() * 420, gl(X) + 8, 9 + r.rand() * 14) for _ in range(16)]
            X += 600
        elif k == 2:
            [tree(l, r, X + r.rand() * 300, gl(X) + 8, 12 + r.rand() * 18) for _ in range(14)]
            X += 400
        elif k == 3:
            l.poly(
                [(X, gl(X) + 6), (X + 34, gl(X) + 6), (X + 27, gl(X) - 190), (X + 7, gl(X) - 190)],
                hx("9c5a44"),
            )
            l.poly(
                [(X + 20, gl(X) + 6), (X + 34, gl(X) + 6), (X + 27, gl(X) - 190), (X + 18, gl(X) - 190)],
                hx("6a3a34"),
            )
            l.poly(
                [(X - 70, gl(X) + 6), (X + 110, gl(X) + 6), (X + 110, gl(X) - 38), (X - 70, gl(X) - 38)],
                hx("b98a6a"),
            )
            X += 380
        else:
            X += 300
    fieldbase(
        l, r, 0, w, gl, ["6f9a4c", "d8cf6e", "8fb356", "c5c25a", "5d8d4a", "e7dc93"], "5d8d3f", "e6d76b"
    )
    for i in range(int(w / 420)):
        x = r.rand() * w
        [
            l.curve(
                [
                    (x + j * 62 - 26, 702),
                    (x + j * 62 - 22, 676),
                    (x + j * 62, 658),
                    (x + j * 62 + 22, 676),
                    (x + j * 62 + 26, 702),
                ],
                hx("e0bb55"),
            )
            for j in range(2)
        ]
    for i in range(10):
        bp(
            l,
            300 + i * (w - 500) / 10 + r.rand() * 200,
            712 + r.rand() * 14,
            58,
            ["4a7f9a", "c96a4a", "7b9a5a"][r.randint(3)],
            "3a3a44",
            ["short", "bun"][i % 2],
            "2c2426",
            [1, -1][i % 2],
            (70 + 30 * (i % 3), 20),
            (50, 20),
            (12, -10),
            lean=16 * (i % 3),
        )
    save("landA", feather(paint(l.arr(), seed=18, jit=0.05), 0, 200)[180:900])
    np.save("landA_x.npy", x0)


PKB = [
    (10.5, 446, 235, 170),
    (11, 408, 215, 250),
    (12, 396, 300, 290),
    (13, 350, 330, 320),
    (14.5, 292, 390, 262),
]
ROOFB = {
    22.5: 572,
    23: 572,
    24: 548,
    25: 566,
    26.5: 530,
    27: 530,
    28: 554,
    29: 536,
    30.5: 562,
    31: 562,
    32: 470,
}


def gB(x):
    """ground under him in section B, land-axis x relative to LX(76)"""
    B = lambda q: CB(76 + q) - LX(76)
    K = [
        (-9999, 652),
        (900, 655),
        (1700, 650),
        (B(6.5) - 190, 642),
        (B(6.5), 590),
        (B(8), 502),
        (B(9) + 40, 500),
        (B(9) + 240, 640),
    ]
    if x < K[0][0]:
        return K[0][1]
    for (a, u), (c, v) in zip(K, K[1:]):
        if x <= c:
            q = (x - a) / (c - a)
            q = q * q * (3 - 2 * q)
            return u + (v - u) * q
    return 690.0


def landB():
    X0 = LX(76)
    B = lambda q: CB(76 + q) - X0
    w = int(LX(114) - X0) + W + 700
    PK = [(B(q), y) for q, y, _, _ in PKB]
    QUAY = B(22.5) - 140
    l = L(w, H)
    c = l.c
    r = np.random.RandomState(12)
    q = np.arange(int(B(9) - 100), int(PK[-1][0] + 330), 6)
    nn = noise1(len(q), 6, 77, 1.0, 7)
    u = (q - q[0]) / (q[-1] - q[0])
    top = (
        598
        - 34 * nn
        - 60 * np.sin(np.pi * u)
        + 330 * np.maximum(0, (u - 0.78) / 0.22) ** 1.5
        + 330 * np.maximum(0, 1 - u / 0.1)
    )
    l.poly([(q[0], H)] + list(zip(q, top)) + [(q[-1], H)], hx("6f979a"))
    for i in range(500):
        j = r.randint(len(q))
        y = top[j] + r.rand() * 150
        l.line(
            [(q[j], y + 6), (q[j] + 10 + 20 * r.rand(), y + 24 + 20 * r.rand())],
            mix(hx("55808a"), hx("b7cdb6"), r.rand()),
            4 + 5 * r.rand(),
            0.6,
        )
    # ---- fields
    n = noise1(3200, 6, 31, 1.0, 16)
    gl = lambda x: gB(x) - (n[int(min(3199, x))] * 3 if x < 1700 else 0)
    # row of poplars / houses standing behind the ridge
    for x, s in ((190, 1.0), (270, 1.25), (700, 0.9), (1290, 1.15), (1370, 1.35), (1455, 1.1), (1960, 0.95)):
        poplar(l, r, x, gl(x) + 6, s)
    for x, s, rf in ((820, 1.15, "b5563c"), (905, 1.45, "5b7486"), (1010, 1.0, "a8623f")):
        house(l, r, x, gl(x) + 4, s, rf)
    for i in range(22):
        tree(l, r, 760 + r.rand() * 380, gl(900) + 8, 9 + r.rand() * 13)
    pts = [(-10, H)] + [(x, gl(x)) for x in range(0, int(B(9) + 240), 6)] + [(B(9) + 250, H)]
    l.poly(pts, hx("6f9a4c"))
    c.save()
    c.move_to(*pts[0])
    [c.line_to(*p) for p in pts[1:]]
    c.close_path()
    c.clip()
    for i in range(34):  # field strips
        y = 662 + (i / 34) ** 1.5 * 190
        x = r.rand() * 2100 - 200
        wd = 300 + r.rand() * 760
        hh = 5 + i * 0.9
        l.poly(
            [(x, y), (x + wd, y - 1), (x + wd + 40, y + hh), (x - 50, y + hh)],
            [hx("d8cf6e"), hx("8fb356"), hx("c5c25a"), hx("5d8d4a"), hx("e7dc93")][r.randint(5)],
        )
    hx0 = B(6.5) - 280
    for i in range(1900):  # hill mass
        x = hx0 + r.rand() * (B(9) + 250 - hx0)
        y0 = gl(min(x, 3190))
        y = y0 + r.rand() ** 1.3 * 330
        s = 9 + 30 * r.rand()
        lit = max(0, min(1, (B(9) - x) / 420 * 0.5 + 0.5))
        if r.rand() > ((x - hx0) / 260):
            continue
        l.ell(
            x,
            y,
            s * 1.5,
            s * 0.5,
            mix(hx("447a4c"), hx("cdd070"), r.rand() ** 1.4 * (0.35 + 0.65 * lit)),
            0.6,
            rot=-0.42 if x < B(8) else (0 if x < B(9) else 0.75),
        )
    for k in range(9):  # tea terraces
        q = [
            (x, gl(x) + 26 + k * 22 + 7 * math.sin(x / 90 + k))
            for x in range(int(B(6.5) - 80 + k * 16), int(B(9) + 60 + k * 12), 18)
        ]
        l.curve(q, hx("37683f"), 0.55, close=False, lw=5 + k * 0.7)
        l.curve([(a, b - 5 - k * 0.4) for a, b in q], hx("dbe08a"), 0.55, close=False, lw=2.6 + k * 0.3)
    c.restore()
    for i in range(420):
        x = r.rand() * 2100
        y = gl(x) + 2
        l.line(
            [(x, y + 3), (x + 3 + r.rand() * 5, y - 5 - r.rand() * 13)],
            mix(hx("5d8d3f"), hx("e6d76b"), r.rand()),
            2 + 2 * r.rand(),
        )
    for x in (B(6.5) - 250, B(6.5) - 205, B(6.5) + 120, B(6.5) + 160, B(8) + 110):
        tree(l, r, x, gl(x) + 4, 13 + r.rand() * 8)
    # haystacks and a farmer
    for x, s in ((520, 1.0), (585, 0.8), (1610, 1.1), (1690, 0.85)):
        l.curve(
            [(x - 26 * s, 702), (x - 22 * s, 676), (x, 662 - 6 * s), (x + 22 * s, 676), (x + 26 * s, 702)],
            hx("e0bb55"),
        )
        l.curve([(x + 2 * s, 702), (x + 6 * s, 672), (x + 22 * s, 676), (x + 26 * s, 702)], hx("a97f35"), 0.8)
    person(l, r, 1160, 706, 1.25, 1, "4a7f9a")
    person(l, r, 1195, 708, 1.05, -1, "c96a4a")

    # ---- mountains
    def peak(px, py, wl, wr, rock, shade, seed, snow):
        q = np.random.RandomState(seed)
        by = 870

        def edge(sg, wd):
            o = []
            N = 16
            for i in range(N + 1):
                t = i / N
                o.append(
                    (
                        px + sg * (wd * t**1.12 + (q.rand() - 0.5) * 20 * (0 < i < N)),
                        py + (by - py) * t**0.92 + (q.rand() - 0.5) * 16 * (0 < i < N),
                    )
                )
            return o

        Lx, Rx = edge(-1, wl), edge(1, wr)
        mid = [(px, py)]
        for i in range(1, 13):
            t = i / 12
            mid.append((px + (16 if i % 2 else -26) * (0.5 + t) + t * 46, py + (by - py) * t))
        l.poly(Lx + Rx[::-1], hx(rock))
        l.poly(mid + Rx[::-1], hx(shade))
        c.save()
        c.move_to(*Lx[0])
        [c.line_to(*p) for p in Lx[1:] + Rx[::-1]]
        c.close_path()
        c.clip()
        for i in range(620):
            t = q.rand() ** 0.8
            sd = -1 if q.rand() < 0.5 else 1
            y = py + (by - py) * t
            x = px + t * 46 + sd * q.rand() * (wl if sd < 0 else wr) * t**1.12
            ln = 16 + 44 * q.rand() * (0.4 + t)
            col = (
                mix(hx(rock), hx("e4d9c6"), q.rand() * 0.7)
                if sd < 0
                else mix(hx(shade), hx("33475f") if q.rand() < 0.6 else hx("93a9ba"), q.rand() * 0.7)
            )
            l.line([(x, y), (x + sd * ln * 0.42, y + ln)], col, 3 + 5 * q.rand(), 0.7)
        # snow
        sl = py + snow
        a = [(px, py - 3)]
        for i in range(1, 7):
            t = i / 6
            a.append((px - wl * (t * snow / (by - py)) ** 1.12 * 1.06 - 4, py + snow * t * 0.92))
        N = 13
        x0 = a[-1][0]
        x1 = px + wr * (snow / (by - py)) ** 1.12 * 1.05 + 5
        for i in range(N + 1):
            u = i / N
            a.append(
                (
                    x0 + (x1 - x0) * u,
                    sl
                    + (62 if i % 2 else -34) * (0.55 + q.rand() * 0.7) * math.sin(math.pi * (u * 0.9 + 0.05)),
                )
            )
        for i in range(6, 0, -1):
            t = i / 6
            a.append((px + wr * (t * snow / (by - py)) ** 1.12 * 1.06 + 4, py + snow * t * 0.92))
        l.poly(a, hx("fdf6e8"))
        c.move_to(*mid[0])
        [c.line_to(*p) for p in mid[1:] + Rx[::-1]]
        c.close_path()
        c.clip()
        l.poly(a, hx("b4cadb"))
        for i in range(60):
            t = q.rand()
            x = px + 20 + q.rand() * wr * (t * snow / (by - py))
            y = py + snow * t
            l.line([(x, y), (x + 14, y + 26)], mix(hx("b4cadb"), hx("8fabc4"), q.rand()), 4, 0.8)
        c.restore()

    for i, (q, y, wl, wr) in enumerate(PKB):
        peak(
            B(q),
            y,
            wl,
            wr,
            ["8fa0a4", "93a3a6", "94a3a6", "97a6a8", "99a6a6"][i],
            ["5f7688", "5d7489", "5c7288", "5b7288", "5a7188"][i],
            5 + i,
            int((690 - y) * 0.42),
        )
    # foothills with pines
    ys = lambda x: 742 - 26 * math.sin((x - x0) / 260 + 1) - 14 * math.sin(x / 90)
    x0, x1 = int(B(9) + 30), int(PK[-1][0] + 250)
    f = [
        (x, ys(x) + max(0, (x - x1 + 240)) ** 1.15 * 0.24 + 230 * max(0, 1 - (x - x0) / 230) ** 1.5)
        for x in range(x0, x1, 10)
    ]
    l.poly([(x0 - 60, H)] + f + [(x1 + 30, H)], hx("3f7257"))
    for i in range(300):
        x = x0 + r.rand() * (x1 - x0 - 60)
        b = ys(x) + max(0, (x - x1 + 240)) ** 1.15 * 0.24
        y = b + r.rand() ** 2 * 80
        s = 13 + 18 * r.rand()
        cc = mix(hx("23503f"), hx("5f8f5c"), r.rand())
        for t in range(3):
            l.poly(
                [
                    (x - s * (0.62 - 0.14 * t), y - s * 0.55 * t),
                    (x + s * (0.62 - 0.14 * t), y - s * 0.55 * t),
                    (x, y - s * (1.1 + 0.55 * t)),
                ],
                mix(cc, hx("b8c77a"), 0.12 * t),
            )
    # shore rocks
    for x, y, s in (
        (x1 - 10, 800, 30),
        (x1 + 34, 786, 22),
        (x1 + 70, 806, 26),
        (x1 + 118, 792, 15),
        (x1 + 160, 808, 20),
        (x1 + 215, 796, 10),
    ):
        l.curve(
            [
                (x - s * 1.3, y + s * 0.6),
                (x - s * 0.8, y - s * 0.5),
                (x, y - s * 0.8),
                (x + s * 0.9, y - s * 0.3),
                (x + s * 1.3, y + s * 0.6),
            ],
            hx("66797f"),
        )
        l.curve(
            [
                (x - s * 1.0, y - s * 0.1),
                (x - s * 0.7, y - s * 0.5),
                (x, y - s * 0.75),
                (x + s * 0.3, y - s * 0.4),
                (x - s * 0.2, y - s * 0.1),
            ],
            hx("ccd2c6"),
        )
        l.line([(x - s * 1.5, y + s * 0.6), (x + s * 1.5, y + s * 0.6)], hx("f2f4e6"), 3.5)
    # ---- town
    q0 = QUAY
    l.poly([(q0 - 70, H), (q0 - 40, 712), (q0, 706), (w, 706), (w, H)], hx("d9c9a6"))
    l.poly([(q0 - 72, H), (q0 - 40, 712), (q0 + 6, 706), (q0 + 6, H)], hx("8d8474"))
    for i in range(500):
        x = q0 + r.rand() * (w - q0)
        y = 712 + r.rand() * 140
        l.line(
            [(x, y), (x + 18 + r.rand() * 30, y)],
            mix(hx("d9c9a6"), hx("b39a74") if r.rand() < 0.6 else hx("f4e8c8"), r.rand()),
            2 + 4 * r.rand(),
            0.7,
        )
    walls = ["f1e6d0", "d9e2d3", "e9cfae", "c9d6da", "efd9c8", "dcd3bf"]
    signs = ["c9473a", "2f7d86", "e0a23c", "4f7d55", "35507f", "b85c72"]

    def bld(xc, top, wd, wl_, dress=0, back=False):
        """county-town walk-up: flat roof, parapet, tanks, washing lines, shop signs"""
        x0, x1 = xc - wd / 2, xc + wd / 2
        base = 724
        wl = hx(wl_)
        wl = mix(wl, hx("a9bcc4"), 0.35) if back else wl
        sh = mix(wl, hx("5d7096"), 0.42)
        l.poly([(x0, base), (x1, base), (x1, top), (x0, top)], wl)
        l.poly([(x0 + wd * 0.76, base), (x1, base), (x1, top), (x0 + wd * 0.76, top)], sh)
        l.poly([(x0 - 5, top + 9), (x1 + 5, top + 9), (x1 + 5, top), (x0 - 5, top)], mix(wl, (1, 1, 1), 0.45))
        l.line([(x0, top + 12), (x1, top + 12)], mix(sh, hx("33415c"), 0.3), 2.6)
        rows = int((base - top - 58) / 31)
        cols = max(2, int(wd / 36))
        for a in range(rows):
            for b in range(cols):
                wx_ = x0 + wd * (b + 0.5) / cols
                wy = top + 20 + a * 31
                lit = r.rand() < 0.22
                l.poly(
                    [(wx_ - 10, wy), (wx_ + 10, wy), (wx_ + 10, wy + 17), (wx_ - 10, wy + 17)],
                    hx("ffd98c") if lit else hx("4f6d7a"),
                )
                l.line([(wx_, wy + 1), (wx_, wy + 16)], mix(wl, (1, 1, 1), 0.3), 2)
                if not back and r.rand() < 0.4:
                    l.poly(
                        [(wx_ + 11, wy + 9), (wx_ + 20, wy + 9), (wx_ + 20, wy + 18), (wx_ + 11, wy + 18)],
                        hx("eef0ea"),
                    )
                    l.line([(wx_ + 12, wy + 18), (wx_ + 20, wy + 18)], hx("6a7a86"), 2)
                elif not back and r.rand() < 0.35:
                    for k in range(3):
                        l.poly(
                            [
                                (wx_ - 10 + k * 7, wy + 15),
                                (wx_ - 5 + k * 7, wy + 15),
                                (wx_ - 5 + k * 7, wy + 25),
                                (wx_ - 10 + k * 7, wy + 25),
                            ],
                            hx(signs[r.randint(6)]),
                        )
        if back:
            return
        n_ = max(2, int(wd / 62))
        for k in range(n_):
            a = x0 + wd * k / n_
            b = a + wd / n_ - 3
            l.poly([(a + 2, base), (b, base), (b, base - 24), (a + 2, base - 24)], hx("3f4d58"))
            l.poly(
                [(a + 6, base), (b - 5, base), (b - 5, base - 20), (a + 6, base - 20)],
                mix(hx("ffcf80"), hx("5a6a70"), r.rand()),
            )
            l.poly(
                [(a, base - 24), (b + 2, base - 24), (b + 2, base - 38), (a, base - 38)],
                hx(signs[r.randint(6)]),
            )
            l.line([(a + 8, base - 31), (b - 8, base - 31)], hx("fff2d6"), 2.6, 0.85)
        if dress == 1:  # washing line
            l.line([(x0 + 16, top), (x0 + 16, top - 34)], hx("5a5148"), 2.6)
            l.line([(x1 - 20, top), (x1 - 20, top - 34)], hx("5a5148"), 2.6)
            l.line([(x0 + 16, top - 32), (xc, top - 28), (x1 - 20, top - 32)], hx("5a5148"), 1.6)
            u = x0 + 22
            while u < x1 - 44:
                q = 14 + r.rand() * 12
                l.poly(
                    [(u, top - 30), (u + q, top - 30), (u + q - 1, top - 8 + r.rand() * 4), (u + 1, top - 9)],
                    [hx("fff8ea"), hx("e8a0a0"), hx("9cc3d0"), hx("f2cf72")][r.randint(4)],
                )
                u += q + 4
        if dress == 2:  # water tank + antenna
            u = x0 + 22
            l.poly([(u, top), (u + 30, top), (u + 30, top - 22), (u, top - 22)], hx("4f8fb0"))
            l.poly([(u + 20, top), (u + 30, top), (u + 30, top - 22), (u + 20, top - 22)], hx("2f5f80"))
            l.line([(x1 - 22, top), (x1 - 22, top - 44)], hx("4a4a52"), 2.6)
            [
                l.line([(x1 - 34, top - 42 + k * 8), (x1 - 10, top - 42 + k * 8)], hx("4a4a52"), 2)
                for k in range(3)
            ]
        if dress == 3:  # stair hut + plants
            u = x1 - 52
            l.poly([(u, top), (u + 36, top), (u + 36, top - 30), (u, top - 30)], wl)
            l.poly([(u + 24, top), (u + 36, top), (u + 36, top - 30), (u + 24, top - 30)], sh)
            l.poly(
                [(u - 4, top - 30), (u + 40, top - 30), (u + 40, top - 35), (u - 4, top - 35)], hx("b5654c")
            )
            for k in range(3):
                tree(l, r, x0 + 14 + k * 13, top + 1, 6 + r.rand() * 3)

    for i in range(19):
        bld(
            q0 + 92 + i * (w - q0) / 18 + r.rand() * 30,
            578 + r.rand() * 46 - 24 * (i % 4 == 0),
            112 + r.rand() * 50,
            walls[r.randint(6)],
            0,
            True,
        )
    for i in range(20):
        tree(l, r, q0 + 50 + r.rand() * (w - q0 - 60), 668 + r.rand() * 26, 17 + r.rand() * 13)
    for k, (u, v) in enumerate(((22.5, 23), (24, 24), (25, 25), (26.5, 27), (28, 28), (29, 29), (30.5, 31))):
        bld((B(u) + B(v)) / 2, ROOFB[u], 168 if u == v else 262, walls[(k * 5) % 6], 0)
    for k, (u, v) in enumerate(((25, 26.5), (29, 30.5))):
        bld((B(u) + B(v)) / 2, 618 + k * 8, 130, walls[(k * 2 + 3) % 6], 0)
    # brick water tower, his launch pad
    x = B(32)
    t = ROOFB[32]
    br = hx("b0623f")
    bd = hx("74392f")
    l.poly([(x - 30, 724), (x + 30, 724), (x + 22, t + 62), (x - 22, t + 62)], br)
    l.poly([(x + 8, 724), (x + 30, 724), (x + 22, t + 62), (x + 6, t + 62)], bd)
    l.poly([(x - 22, t + 66), (x + 22, t + 66), (x + 52, t + 44), (x - 52, t + 44)], mix(br, bd, 0.5))
    l.poly([(x - 54, t + 46), (x + 54, t + 46), (x + 54, t + 8), (x - 54, t + 8)], br)
    l.poly([(x + 16, t + 46), (x + 54, t + 46), (x + 54, t + 8), (x + 16, t + 8)], bd)
    l.poly([(x - 60, t + 10), (x + 60, t + 10), (x + 44, t), (x - 44, t)], hx("dfe3da"))
    for a in range(7):
        l.line(
            [(x - 26 + a * 0.8, t + 90 + a * 24), (x + 26 - a * 0.6, t + 90 + a * 24)],
            mix(br, hx("ffdcae"), 0.35),
            2,
            0.6,
        )
    for a in range(4):
        l.poly(
            [
                (x - 6, t + 100 + a * 36),
                (x + 4, t + 100 + a * 36),
                (x + 4, t + 114 + a * 36),
                (x - 6, t + 114 + a * 36),
            ],
            hx("3f3a44"),
        )
    for i, x in enumerate(np.arange(B(32) + 176, w + 100, 178)):
        bld(x, [560, 588, 546, 574, 562][i % 5], 166, walls[(i * 2 + 1) % 6], [1, 2, 3, 1, 3][i % 5])
    base = l.arr()
    p = paint(base, ((46, 13, 9), (24, 7, 5), (11, 3.2, 2.6), (6, 1.8, 1.6)), seed=8, jit=0.05, thr=0.06)
    p = feather(p, 160, 0)
    save("landB", p[180:900])
    # crowd: two alternating drawings
    cols = ["c9574a", "4f8f94", "e0a23c", "7b9a5a", "3f5484", "a8566f", "f0e4cc", "5b6470"]
    seedl = [
        (q0 + 40 + r.rand() * (w - q0 - 50), 734 + r.rand() ** 0.8 * 74, r.randint(8), r.rand(), r.rand())
        for i in range(330)
    ]
    seedl.sort(key=lambda v: v[1])
    for v in (0, 1):
        l = L(w, H)
        for x, y, ci, a, b in seedl:
            s = 1.0 + (y - 734) / 74 * 0.75
            up = (
                0 if a < 0.35 else (1 if (a < 0.67) == (v == 0) else -1) if a < 0.85 else (2 if v == 0 else 0)
            )
            person(l, r, x, y - (3 * s if (b < 0.5) == (v == 0) and a > 0.35 else 0), s, up, cols[ci])
        save(
            f"crowdB{v}",
            paint(l.arr(), ((7, 2.2, 1.7), (4.4, 1.4, 1.2)), jit=0.05, seed=33, thr=0.05)[660:840],
        )


def duskland():
    """after the town: river plain at sundown, lit windows"""
    x0 = LX(76) + int(LX(114) - LX(76)) + W + 700 - 260
    w = int(LX(131) + W - x0) + 400
    l = L(w, H)
    r = np.random.RandomState(44)
    n = noise1(w + 10, 6, 33, 1.0, int(w / 200))
    gl = lambda x: 662 - n[int(max(0, min(w, x)))] * 5
    X = 260
    while X < w - 200:
        k = r.randint(4)
        if k == 0:
            [
                poplar(l, r, X + i * (60 + r.rand() * 30), gl(X) + 6, 1.0 + r.rand() * 0.6)
                for i in range(3 + r.randint(3))
            ]
            X += 420
        elif k == 1:
            [
                house(l, r, X + i * 96, gl(X) + 4, 1.2 + r.rand() * 0.5, ["5b7486", "6d6a68"][r.randint(2)])
                for i in range(3)
            ]
            X += 420
        else:
            [tree(l, r, X + r.rand() * 240, gl(X) + 8, 12 + r.rand() * 20) for _ in range(12)]
            X += 320
    fieldbase(
        l, r, 0, w, gl, ["7a8a45", "c9a852", "8f9a4a", "b5903f", "5f7a42", "e0b868"], "5d6d35", "e6b75b"
    )
    for x, wd in ((900, 900),):
        l.curve(
            [
                (x, 706),
                (x + wd * 0.4, 694),
                (x + wd, 712),
                (x + wd * 0.8, 742),
                (x + wd * 0.3, 748),
                (x - 60, 730),
            ],
            hx("ffc98a"),
        )
    a = paint(l.arr(), seed=28, jit=0.05)
    m = np.array((0.72, 0.52, 0.56), np.float32)
    a[..., :3] *= m
    l = L(w, H)
    r = np.random.RandomState(9)
    [
        l.poly([(x, gl(x) - 12), (x + 9, gl(x) - 12), (x + 9, gl(x) - 3), (x, gl(x) - 3)], hx("ffd074"))
        for x in (300 + r.rand(26) * (w - 600))
    ]
    b = l.arr()
    a[..., :3] = a[..., :3] * (1 - b[..., 3:]) + b[..., :3] * b[..., 3:]
    save("landC", feather(a, 240, 0)[180:900])
    np.save("landC_x.npy", x0)


def _tower(l, r, x, base, top, wd, wall, lit, dens, cw=11, ch=13):
    wl = hx(wall)
    l.poly([(x, base), (x + wd, base), (x + wd, top), (x, top)], wl)
    l.poly(
        [(x + wd * 0.72, base), (x + wd, base), (x + wd, top), (x + wd * 0.72, top)],
        mix(wl, hx("05070f"), 0.4),
    )
    k = r.randint(4)
    if k == 0:
        l.poly(
            [(x + wd * 0.3, top), (x + wd * 0.7, top), (x + wd * 0.7, top - 18), (x + wd * 0.3, top - 18)], wl
        )
        l.line([(x + wd * 0.5, top - 18), (x + wd * 0.5, top - 60)], mix(wl, hx("8fa0c0"), 0.3), 2.4)
        l.ell(x + wd * 0.5, top - 62, 3, 3, hx("ff5a4a"))
    if k == 1:
        l.poly([(x, top), (x + wd * 0.5, top - 26), (x + wd, top)], wl)
    for yy_ in np.arange(top + 9, base - 6, ch):
        for xx_ in np.arange(x + 6, x + wd - 7, cw):
            if r.rand() < dens:
                l.poly(
                    [
                        (xx_, yy_),
                        (xx_ + cw * 0.55, yy_),
                        (xx_ + cw * 0.55, yy_ + ch * 0.55),
                        (xx_, yy_ + ch * 0.55),
                    ],
                    mix(hx(lit[r.randint(len(lit))]), wl, r.rand() * 0.35),
                )


def skyline():
    w = 3400
    r = np.random.RandomState(6)
    l = L(w, 760)
    X = -20
    while X < w:
        wd = 44 + r.rand() * 70
        _tower(
            l,
            r,
            X,
            760,
            300 + r.rand() ** 0.7 * 250,
            wd,
            ["2a2c55", "33305c", "272a4e"][r.randint(3)],
            ["ffc977", "ffe3a0", "9fc4e8", "ff9f8a"],
            0.34,
            9,
            11,
        )
        X += wd * (0.7 + 0.5 * r.rand())
    save("cityfar", paint(l.arr(), ((26, 8, 6), (11, 3.4, 2.6), (5, 1.7, 1.4)), seed=31, jit=0.03, thr=0.045))


CITY = [
    (129, 560),
    (130.5, 520),
    (131, 520),
    (132, 486),
    (133, 528),
    (134.5, 452),
    (135, 452),
    (136, 500),
    (137, 540),
    (138.5, 470),
    (139, 470),
    (140, 430),
    (141, 486),
    (142.5, 400),
    (143, 400),
    (144, 452),
    (145, 500),
    (146.5, 420),
    (147, 420),
    (148, 372),
    (149, 446),
    (150.5, 360),
    (151, 360),
    (152, 418),
    (153, 476),
    (154.5, 388),
    (155, 388),
    (156, 330),
    (157, 420),
    (158.5, 560),
]


def city():
    x0 = LX(126) + W - 500
    w = int(LX(160) + W - x0) + 500
    l = L(w, H)
    r = np.random.RandomState(8)
    signs = ["ff4f6a", "2fd0c8", "ffb03a", "7a6bff", "ff7ad0", "4fd06a"]
    lit = ["ffc977", "ffe3a0", "ffdf9a", "bfe0f0"]
    X = 120
    while X < w:
        wd = 80 + r.rand() * 90
        _tower(
            l,
            r,
            X,
            760,
            470 + r.rand() * 150,
            wd,
            ["2d2b4f", "34304f", "2a3154"][r.randint(3)],
            lit,
            0.4,
            13,
            16,
        )
        X += wd * (0.9 + 0.4 * r.rand())
    glow_ = []
    i = 0
    C_ = CITY
    while i < len(C_):  # the roofs and billboards he runs on
        g, y = C_[i]
        xa = xb = CB(g) - x0
        if i + 1 < len(C_) and C_[i + 1][1] == y and C_[i + 1][0] - g < 0.6:
            xb = CB(C_[i + 1][0]) - x0
            i += 1
        i += 1
        wd = max(150, xb - xa + 128)
        xc = (xa + xb) / 2
        if xc < 60 or xc > w - 60:
            continue
        k = r.randint(3)
        a, b = xc - wd / 2, xc + wd / 2
        if k == 0 and y < 520:  # billboard on legs above a block
            _tower(l, r, a - 10, 760, y + 150, wd + 20, "3a3658", lit, 0.5, 14, 17)
            [l.line([(q, y + 150), (q, y + 80)], hx("1a1c30"), 6) for q in (a + 18, xc, b - 18)]
            l.poly([(a, y + 92), (b, y + 92), (b, y), (a, y)], hx("15182c"))
            c = signs[r.randint(6)]
            l.poly([(a + 7, y + 85), (b - 7, y + 85), (b - 7, y + 7), (a + 7, y + 7)], hx(c))
            glow_.append((xc, y + 46, c))
            q = r.randint(3)
            if q == 0:
                l.ell(xc - wd * 0.2, y + 46, 26, 26, hx("fff4dc"))
                l.line([(xc, y + 34), (b - 24, y + 34)], hx("fff4dc"), 9)
                l.line([(xc, y + 58), (b - 44, y + 58)], hx("fff4dc"), 6)
            if q == 1:
                [
                    l.poly(
                        [
                            (a + 20 + j * 26, y + 80),
                            (a + 38 + j * 26, y + 80),
                            (a + 38 + j * 26, y + 60 - 14 * (j % 3)),
                            (a + 20 + j * 26, y + 60 - 14 * (j % 3)),
                        ],
                        hx("fff4dc"),
                    )
                    for j in range(int((wd - 40) / 26))
                ]
            if q == 2:
                l.curve(
                    [(a + 20, y + 70), (a + wd * 0.3, y + 24), (a + wd * 0.55, y + 62), (b - 20, y + 20)],
                    hx("fff4dc"),
                    close=False,
                    lw=9,
                )
        else:
            _tower(l, r, a, 760, y, wd, ["3d3a63", "453a5c", "384468"][r.randint(3)], lit, 0.55, 15, 18)
            l.poly([(a - 5, y + 9), (b + 5, y + 9), (b + 5, y), (a - 5, y)], hx("8b86ad"))
            if r.rand() < 0.75:
                c = signs[r.randint(6)]
                vx = b - 30 if r.rand() < 0.5 else a + 8
                l.poly([(vx, y + 26), (vx + 24, y + 26), (vx + 24, y + 142), (vx, y + 142)], hx("14172a"))
                [
                    l.poly(
                        [
                            (vx + 5, y + 32 + j * 22),
                            (vx + 19, y + 32 + j * 22),
                            (vx + 19, y + 47 + j * 22),
                            (vx + 5, y + 47 + j * 22),
                        ],
                        hx(c),
                    )
                    for j in range(5)
                ]
                glow_.append((vx + 12, y + 84, c))
    # elevated road with traffic
    l.poly([(0, H), (0, 716), (w, 716), (w, H)], hx("23253c"))
    l.poly([(0, 716), (w, 716), (w, 726), (0, 726)], hx("6a6788"))
    l.poly([(0, 752), (w, 752), (w, 758), (0, 758)], hx("4a4868"))
    [l.line([(x, 716), (x, 702)], hx("5a587a"), 3) for x in range(0, w, 36)]
    l.line([(0, 702), (w, 702)], hx("7d7a9c"), 4)
    p = paint(l.arr(), ((40, 11, 8), (18, 5, 3.6), (8, 2.4, 2)), seed=38, jit=0.04, thr=0.05)
    m = L(w, H)
    [m.ell(x, y, 60, 46, hx(c), 0.55) for x, y, c in glow_]
    g = cv2.GaussianBlur(np.dstack([m.arr()[..., :3] * m.arr()[..., 3:], m.arr()[..., 3:]]), (0, 0), 34)
    p[..., :3] = np.clip(p[..., :3] + g[..., :3] * 0.55, 0, 1)
    save("landD", feather(p, 200, 260)[180:900])
    np.save("landD_x.npy", x0)
    # cars, two directions
    for nm, front in (("carR", False), ("carL", True)):
        l = L(2300, 60)
        for i in range(9):
            x = 60 + i * 240 + r.rand() * 90
            c = hx(["c9473a", "e9e6dc", "35507f", "2c2f3c", "d8a23a"][r.randint(5)])
            l.curve(
                [
                    (x, 44),
                    (x + 4, 28),
                    (x + 26, 24),
                    (x + 38, 12),
                    (x + 74, 12),
                    (x + 90, 26),
                    (x + 112, 30),
                    (x + 114, 44),
                ],
                mix(c, hx("14172a"), 0.35),
            )
            l.poly([(x + 34, 24), (x + 42, 15), (x + 72, 15), (x + 82, 24)], hx("ffdf9a"), 0.7)
            l.ell(x + 26, 45, 8, 8, hx("0c0d16"))
            l.ell(x + 90, 45, 8, 8, hx("0c0d16"))
            l.ell(x + (114 if not front else 2), 34, 6, 5, hx("fff2c4"))
            l.ell(x + (2 if not front else 114), 34, 5, 5, hx("ff3a2e"))
        save(nm, periodic(paint(l.arr(), ((8, 2.4, 1.9), (4.4, 1.5, 1.2)), seed=3, thr=0.04), 100))


STORM = [
    (160, 560),
    (161, 548),
    (162.5, 520),
    (163, 520),
    (164, 560),
    (165, 540),
    (166.5, 500),
    (167, 500),
    (168, 545),
]
PIER = [
    (176, 560),
    (177.2, 545),
    (178.5, 510),
    (179.2, 510),
    (180, 548),
    (181.25, 560),
    (182.5, 520),
    (183.25, 520),
    (184, 556),
    (185.25, 530),
    (186.5, 476),
    (187.2, 476),
    (188, 440),
]


def storm():
    """broken viaduct over a black sea"""
    x0 = LX(157) + W - 900
    w = int(LX(192) + W - x0) + 700
    l = L(w, H)
    r = np.random.RandomState(14)

    def pier(xa, xb, y, br):
        wd = max(120, xb - xa + 110)
        xc = (xa + xb) / 2
        a, b = xc - wd / 2, xc + wd / 2
        l.poly([(xc - 26, H), (xc + 26, H), (xc + 20, y + 40), (xc - 20, y + 40)], hx("3d4552"))
        l.poly([(xc + 6, H), (xc + 26, H), (xc + 20, y + 40), (xc + 5, y + 40)], hx("252c38"))
        l.poly([(xc - 46, y + 46), (xc + 46, y + 46), (xc + 30, y + 72), (xc - 30, y + 72)], hx("333b48"))
        e = [(a, y), (b, y)]
        for i in range(5):
            e.append((b + (8 if i % 2 else -14) * br - 4, y + 9 + i * 8))
        for i in range(5):
            e.append((a + (-8 if i % 2 else 14) * br + 4, y + 41 - i * 8))
        l.poly(e, hx("566070"))
        l.poly([(a, y), (b, y), (b, y + 8), (a, y + 8)], hx("8c98a4"))
        for i in range(4):
            sx_ = (b - 6) if i % 2 else (a + 6)
            sg = 1 if i % 2 else -1
            l.curve(
                [
                    (sx_, y + 14 + i * 6),
                    (sx_ + sg * (16 + r.rand() * 18), y + 18 + i * 7),
                    (sx_ + sg * (20 + r.rand() * 20), y + 34 + i * 8),
                ],
                hx("1c222c"),
                close=False,
                lw=3,
            )

    i = 0
    C_ = STORM + PIER
    while i < len(C_):
        g, y = C_[i]
        xa = xb = CB(g) - x0
        if i + 1 < len(C_) and C_[i + 1][1] == y and C_[i + 1][0] - g < 0.8:
            xb = CB(C_[i + 1][0]) - x0
            i += 1
        i += 1
        pier(xa, xb, y, 0.6 + r.rand())
    l.poly([(CB(188) - x0 + 40, H)] + [(CB(188) - x0 + 40, H)], hx("000000"))
    # collapsed deck he climbs out along, beats 168-175
    xa, xb = CB(168) - x0 - 60, CB(175) - x0 + 80
    l.poly(
        [
            (xa, 548),
            (xa + 260, 556),
            (xb - 420, 700),
            (xb - 120, 640),
            (xb, 566),
            (xb, 604),
            (xb - 110, 690),
            (xb - 420, 760),
            (xa + 240, 604),
            (xa, 594),
        ],
        hx("566070"),
    )
    l.poly(
        [
            (xa, 548),
            (xa + 260, 556),
            (xb - 420, 700),
            (xb - 120, 640),
            (xb, 566),
            (xb, 576),
            (xb - 118, 652),
            (xb - 420, 712),
            (xa + 258, 566),
            (xa, 558),
        ],
        hx("8c98a4"),
    )
    np.save("deck.npy", np.array([xa + x0, xb + x0]))
    save(
        "landE",
        feather(paint(l.arr(), ((40, 11, 8), (18, 5, 3.6), (8, 2.4, 2)), seed=48, jit=0.05, thr=0.05), 0, 0)[
            180:1080
        ],
    )
    np.save("landE_x.npy", x0)
    for k, (per, hh, c0, c1, fo) in enumerate(
        (
            (1900, 150, "1d3a4a", "31586a", "9fc0c4"),
            (2300, 210, "16303f", "2a5262", "c4dcd9"),
            (2700, 270, "0f2432", "234555", "e6f2ec"),
        )
    ):
        l = L(per + 240, hh + 60)
        n = per + 240
        amp = [14, 26, 40][k]
        lam = [190, 287, 450][k]
        f = (
            lambda x: amp
            + 16
            - amp * (abs(math.sin(math.pi * x / lam)) ** 0.8) * 1.0
            + 4 * math.sin(x / 37.0)
        )
        l.poly([(0, hh + 60)] + [(x, f(x)) for x in range(0, n, 4)] + [(n, hh + 60)], hx(c0))
        for i in range(700):
            x = r.rand() * n
            y = f(x) + 8 + r.rand() ** 1.4 * hh
            l.line(
                [(x, y), (x + 20 + r.rand() * 50, y + 4 * math.cos(math.pi * x / lam) * 3)],
                mix(hx(c0), hx(c1), r.rand()),
                3 + 5 * r.rand(),
                0.8,
            )
        for i in range(520):
            x = r.rand() * n
            q = r.rand() ** 2
            y = f(x) + q * 34
            l.line(
                [(x, y), (x + 10 + 22 * r.rand(), y + 3)],
                hx(fo),
                (2 + 3.4 * r.rand()) * (1 - q * 0.6),
                0.85 * (1 - q),
            )
        save(
            f"wave{k}",
            periodic(paint(l.arr(), ((30, 8, 6), (13, 3.6, 2.8), (6, 1.9, 1.6)), seed=50 + k, jit=0.05), 240),
        )


def nearD():
    per = 1857
    l = L(per + 200, 640)
    l.poly([(per / 2 - 8, 640), (per / 2 + 8, 640), (per / 2 + 5, 60), (per / 2 - 5, 60)], hx("2a2c42"))
    l.line([(per / 2, 66), (per / 2 - 30, 40), (per / 2 - 110, 34)], hx("2a2c42"), 9)
    l.poly([(per / 2 - 150, 42), (per / 2 - 92, 40), (per / 2 - 92, 30), (per / 2 - 146, 30)], hx("3a3c56"))
    l.ell(per / 2 - 122, 44, 26, 6, hx("fff0c0"))
    a = hblur(paint(l.arr(), ((14, 4, 3), (7, 2, 1.6)), jit=0.04, seed=16), 21)[:, :per]
    m = L(per, 640)
    m.ell(per / 2 - 122, 46, 40, 18, (1, 1, 1))
    g = (
        cv2.GaussianBlur(m.arr()[..., 3], (0, 0), 46) * 1.5
        + cv2.GaussianBlur(m.arr()[..., 3], (0, 0), 14) * 0.7
    )
    g = np.clip(g, 0, 0.9)[..., None]
    o = a.copy()
    al = g + a[..., 3:] * (1 - g)
    o[..., :3] = (np.array(hx("ffcf86"), np.float32) * g + a[..., :3] * a[..., 3:] * (1 - g)) / np.maximum(
        al, 1e-4
    )
    o[..., 3:] = al
    save("lampD", o)
    l = L(per + 300, 200)
    r = np.random.RandomState(2)
    l.poly([(0, 30), (per + 300, 30), (per + 300, 200), (0, 200)], hx("34364e"))
    l.poly([(0, 30), (per + 300, 30), (per + 300, 42), (0, 42)], hx("77759a"))
    [
        l.line(
            [(r.rand() * 2100, 50 + r.rand() * 140) for _ in range(1)] * 1
            + [(r.rand() * 2100, 50 + r.rand() * 140)],
            hx("2a2c42"),
            4,
            0.4,
        )
        for _ in range(0)
    ]
    for x in range(0, per + 300, 232):
        l.poly([(x, 44), (x + 7, 44), (x + 7, 200), (x, 200)], hx("23253a"))
        l.poly([(x + 90, 70), (x + 130, 70), (x + 130, 84), (x + 90, 84)], hx("e0503a"))
    a = hblur(paint(l.arr(), seed=15, jit=0.04), 46)
    save("railD", periodic(a, 300))


def oncoming():
    """a train going the other way: hides a change of years"""
    w = 5200
    l = L(w, H)
    l.poly([(60, 60), (w, 60), (w, 880), (20, 880), (20, 150)], hx("1f3a34"))
    l.poly([(20, 640), (w, 640), (w, 668), (20, 668)], hx("d9b04a"))
    for x in range(140, w - 300, 430):
        l.poly([(x, 210), (x + 300, 210), (x + 300, 540), (x, 540)], hx("ffdf9a"))
        if (x // 430) % 3 != 2:
            bp(
                l,
                x + 90,
                610,
                300,
                ["c9574a", "4f8f94", "3f5484", "b08a4a"][(x // 430) % 4],
                "3a3a44",
                ["short", "bob"][x % 2],
                "2c2426",
                1,
                (20, 60),
                (10, 50),
                sit=True,
            )
            l.poly([(x, 540), (x + 300, 540), (x + 300, 640), (x, 640)], hx("1f3a34"))
        if (x // 430) % 4 == 3:
            l.poly([(x + 345, 60), (x + 365, 60), (x + 365, 880), (x + 345, 880)], hx("0c1614"))
    save("oncoming", hblur(paint(l.arr(), ((40, 12, 8), (18, 5, 4)), seed=5, jit=0.04), 90)[60:880])


PORT = [
    dict(
        jac="3c5270",
        jl="6b86a0",
        jd="1a2436",
        sk="b77a55",
        sl="f2bd8a",
        sd="70432f",
        h="1d181c",
        hl="6a4a38",
        sh=None,
        age=0,
    ),
    dict(
        jac="43464e",
        jl="71757e",
        jd="1c1e24",
        sk="b47853",
        sl="eeb887",
        sd="6b402e",
        h="1d181c",
        hl="6a4a38",
        sh="e9e6dc",
        age=1,
    ),
    dict(
        jac="3a4a44",
        jl="6a7f74",
        jd="19221f",
        sk="ae7450",
        sl="e6b081",
        sd="643b2b",
        h="2a2426",
        hl="7a6358",
        sh="c9d2d6",
        age=2,
    ),
    dict(
        jac="4a3f3c",
        jl="7a6a62",
        jd="201a18",
        sk="a86f4c",
        sl="dfa97c",
        sd="5e3828",
        h="4a4444",
        hl="a09894",
        sh="b9b0a0",
        age=3,
    ),
    dict(
        jac="6b5442",
        jl="9a8068",
        jd="2a1f19",
        sk="a46c4a",
        sl="dba67a",
        sd="5a3627",
        h="8a8480",
        hl="d8d2cc",
        sh="8d9a92",
        age=4,
    ),
]


def portrait(p, smile=0):
    l = L(760, 760)
    X = lambda q: [(a - 500, b - 160) for a, b in q]
    C1 = lambda q, c, al=1, **k: l.curve(X(q), c, al, **k)
    jac, jl, jd = hx(p["jac"]), hx(p["jl"]), hx(p["jd"])
    sk, sl, sd = hx(p["sk"]), hx(p["sl"]), hx(p["sd"])
    sdd = mix(sd, (0, 0, 0), 0.4)
    h, hl = hx(p["h"]), hx(p["hl"])
    A = p["age"]
    C1(
        [
            (550, 930),
            (576, 770),
            (680, 694),
            (790, 664),
            (880, 672),
            (960, 664),
            (1066, 698),
            (1170, 770),
            (1200, 930),
        ],
        jac,
    )
    C1([(550, 930), (576, 770), (680, 694), (790, 664), (800, 720), (700, 780), (680, 930)], jl)
    C1([(960, 664), (1066, 698), (1170, 770), (1200, 930), (1000, 930), (960, 780)], jd)
    C1([(800, 560), (950, 560), (952, 690), (880, 742), (800, 686)], sd)
    C1([(796, 600), (830, 640), (838, 700), (800, 686)], sk)
    if p["sh"]:
        l.poly(
            X([(800, 662), (880, 760), (960, 662), (975, 690), (890, 800), (870, 800), (786, 690)]),
            hx(p["sh"]),
        )
        l.poly(X([(850, 745), (880, 800), (910, 745), (905, 930), (855, 930)]), hx(p["sh"]))
        C1([(770, 672), (800, 655), (872, 800), (840, 930), (700, 930), (730, 760)], mix(jac, jl, 0.35))
        C1([(986, 672), (956, 655), (888, 800), (920, 930), (1050, 930), (1020, 760)], mix(jac, jd, 0.6))
    else:
        C1(
            [(776, 668), (812, 650), (880, 748), (948, 650), (982, 668), (930, 790), (870, 820), (826, 780)],
            mix(jac, jd, 0.5),
        )
        C1([(812, 650), (880, 748), (948, 650), (930, 720), (880, 770), (832, 720)], hx("d8d0c0"))
    w = [0, 4, 6, 6, 2][A]
    C1(
        [
            (772 - w, 430),
            (780, 350),
            (830, 300),
            (900, 292),
            (960, 320),
            (984 + w, 390),
            (982 + w, 476),
            (964 + w, 540),
            (920, 588 + w),
            (878, 600 + w),
            (832, 586 + w),
            (788 - w, 534),
        ],
        sk,
    )
    C1(
        [
            (772 - w, 430),
            (782, 356),
            (830, 330),
            (858, 400),
            (846, 470),
            (852, 540),
            (842, 588),
            (832, 586 + w),
            (788 - w, 534),
        ],
        sl,
    )
    C1(
        [
            (930, 350),
            (984 + w, 390),
            (982 + w, 476),
            (964 + w, 540),
            (920, 588 + w),
            (884, 600 + w),
            (906, 540),
            (912, 460),
        ],
        sd,
    )
    q = lambda a, b: (a - 500, b - 160)
    l.ell(*q(826, 443), 30, 13, mix(sl, sk, 0.9))
    l.ell(*q(916, 443), 27, 13, mix(sd, sdd, 0.25))
    l.line(X([(800, 428), (824, 420), (850, 426)]), mix(h, hx("1d181c"), 0.4), 8)
    l.line(X([(894, 426), (920, 420), (942, 430)]), mix(h, hx("1d181c"), 0.4), 8)
    C1([(802, 448), (824, 457 - 3 * smile), (848, 450)], hx("1d181c"), 1, close=False, lw=7)
    C1([(896, 450), (918, 457 - 3 * smile), (940, 447)], hx("1d181c"), 1, close=False, lw=7)
    C1([(866, 440), (882, 440), (892, 506), (884, 518), (862, 514), (872, 490)], sd)
    C1([(860, 440), (870, 440), (872, 500), (856, 512), (850, 502)], sl)
    m = 6 * smile
    C1(
        [(842 - m / 2, 554 - m), (870, 551 + m * 0.6), (900 + m / 2, 555 - m)],
        hx("6d3529"),
        1,
        close=False,
        lw=6,
    )
    l.line(X([(850, 572), (872, 575), (892, 571)]), mix(sk, sd, 0.6), 5)
    if A >= 1:
        for x, c in ((826, 1), (917, 1)):
            l.curve(
                X([(x - 36, 440), (x - 30, 422), (x + 30, 422), (x + 36, 440), (x + 28, 464), (x - 28, 464)]),
                hx("20222a"),
                1,
                True,
                lw=5,
            )
        l.line(X([(862, 436), (881, 436)]), hx("20222a"), 5)
        l.line(X([(790, 436), (764, 442)]), hx("20222a"), 5)
        l.line(X([(953, 436), (984, 442)]), hx("20222a"), 5)
    if A >= 2:
        L_ = mix(sk, sd, 0.75)
        for s_ in ([(848, 512), (836, 532), (832, 550)], [(902, 514), (914, 534), (916, 552)]):
            l.line(X(s_), L_, 3 + A * 0.6, 0.35 + 0.15 * A)
    if A >= 3:
        for s_ in (
            [(806, 474), (824, 482), (844, 476)],
            [(898, 476), (918, 482), (938, 474)],
            [(826, 384), (870, 378), (930, 386)],
            [(838, 400), (880, 396), (920, 402)],
        ):
            l.line(X(s_), mix(sk, sd, 0.7), 3.4, 0.6)
    HR = [
        [
            (764, 440),
            (756, 370),
            (784, 296),
            (846, 256),
            (920, 254),
            (978, 290),
            (1004, 362),
            (994, 440),
            (982, 430),
            (974, 392),
            (948, 402),
            (918, 376),
            (890, 404),
            (856, 380),
            (826, 410),
            (800, 392),
            (784, 410),
            (778, 440),
        ],
        [
            (766, 430),
            (758, 362),
            (786, 292),
            (848, 254),
            (922, 252),
            (980, 290),
            (1002, 360),
            (992, 430),
            (980, 410),
            (968, 360),
            (930, 334),
            (880, 346),
            (836, 330),
            (800, 356),
            (786, 390),
            (778, 430),
        ],
        [
            (768, 424),
            (760, 358),
            (788, 290),
            (850, 256),
            (922, 254),
            (978, 290),
            (1000, 356),
            (990, 424),
            (978, 396),
            (964, 346),
            (926, 320),
            (880, 326),
            (836, 318),
            (802, 344),
            (788, 384),
            (778, 424),
        ],
        [
            (768, 424),
            (762, 362),
            (790, 296),
            (850, 264),
            (920, 262),
            (974, 296),
            (998, 358),
            (990, 424),
            (978, 394),
            (960, 340),
            (920, 308),
            (880, 314),
            (838, 308),
            (806, 336),
            (790, 380),
            (778, 424),
        ],
        [
            (768, 424),
            (762, 366),
            (792, 300),
            (850, 270),
            (918, 268),
            (972, 300),
            (998, 360),
            (990, 424),
            (978, 392),
            (958, 336),
            (918, 302),
            (880, 306),
            (840, 302),
            (808, 332),
            (790, 378),
            (778, 424),
        ],
    ][A]
    C1(HR, h)
    l.c.save()
    l.curve(X(HR))
    l.c.clip()
    for i in range(34):
        a = i / 33
        x0 = 870 + (a - 0.5) * 60
        C1(
            [
                (x0, 258 + 20 * abs(a - 0.5)),
                (780 + a * 205, 296 + 20 * math.sin(i)),
                (764 + a * 236, 372 + 30 * math.sin(i * 1.7)),
            ],
            mix(h, hl, (1 - a) ** 1.3 * 0.85),
            0.7,
            close=False,
            lw=6,
        )
    l.c.restore()
    l.ell(*q(766, 468), 13, 30, sl)
    l.ell(*q(990, 470), 10, 28, sd)
    return l


def portraits():
    for i, p in enumerate(PORT):
        a = paint(
            portrait(p, [0, 0.3, 0, 0, 0.6][i]).arr(),
            ((22, 6, 4), (11, 3.2, 2.4), (5.5, 1.7, 1.5)),
            jit=0.05,
            seed=6,
            thr=0.05,
        )
        np.save(f"s_port{i}.npy", np.ascontiguousarray((a[..., :3] * a[..., 3:]).astype(np.float32)))
        np.save(f"s_porta{i}.npy", a[..., 3])
    # companion, beside him
    l = portrait(
        dict(
            PORT[2],
            jac="9c5a5a",
            jl="d08a80",
            jd="4a2a30",
            sk="c08a68",
            sl="f6c8a0",
            sd="7a4c3a",
            h="1d181c",
            hl="7a4a3a",
            sh=None,
            age=0,
        ),
        1.0,
    )
    X = lambda q: [(a - 500, b - 160) for a, b in q]
    l.curve(
        X(
            [
                (764, 470),
                (748, 360),
                (784, 286),
                (846, 248),
                (924, 246),
                (984, 286),
                (1014, 362),
                (1010, 520),
                (1024, 640),
                (980, 660),
                (976, 520),
                (980, 400),
                (950, 352),
                (900, 340),
                (846, 352),
                (800, 392),
                (786, 470),
                (792, 640),
                (744, 650),
            ]
        ),
        hx("1d181c"),
    )
    a = paint(l.arr(), ((22, 6, 4), (11, 3.2, 2.4), (5.5, 1.7, 1.5)), jit=0.05, seed=7, thr=0.05)
    np.save("s_portW.npy", np.ascontiguousarray((a[..., :3] * a[..., 3:]).astype(np.float32)))
    np.save("s_portaW.npy", a[..., 3])
