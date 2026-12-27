"""scrolls for the second half"""

from scrolls_a import *


def tunnel():
    per = 1857
    ov = 300
    l = L(per + ov, 900)
    r = np.random.RandomState(2)
    l.grad([(0, hx("080a13")), (0.45, hx("161726")), (1, hx("07080e"))], 0, 900)
    for i in range(520):
        y = 40 + r.rand() * 840
        x = r.rand() * (per + ov)
        l.line(
            [(x, y), (x + 160 + r.rand() * 620, y)],
            mix(hx("0a0c17"), hx("3f3448"), r.rand() ** 2),
            3 + r.rand() * 9,
            0.55,
        )
    for y, c in ((330, "2c2a3c"), (346, "14141f"), (640, "2f2c3e"), (660, "12121c")):
        l.line([(0, y), (per + ov, y)], hx(c), 7)
    a = paint(
        l.arr(), ((120, 12, 9), (60, 6, 5)), seed=2, ang=np.zeros((900, per + ov), np.float32), angj=0.03
    )
    b = periodic(a, ov)
    x = per / 2
    m = L(per, 900)
    g = C.LinearGradient(x - 190, 0, x + 190, 0)
    [g.add_color_stop_rgba(q, 1, 1, 1, v) for q, v in ((0, 0), (0.2, 0.8), (0.5, 1), (0.8, 0.8), (1, 0))]
    m.c.set_source(g)
    m.c.rectangle(x - 190, 196, 380, 18)
    m.c.fill()
    k = m.arr()[..., 3]
    o = b[..., :3]
    for s_, c, am in ((90, "ff9a3c", 2.6), (26, "ffb45e", 1.3)):
        o = o + cv2.GaussianBlur(k, (0, 0), s_)[..., None] * np.array(hx(c), np.float32) * am
    o = o + k[..., None] * np.array(hx("ffe9b0"), np.float32)
    save("tunnel", np.dstack([np.clip(o, 0, 1), np.ones((900, per), np.float32)]))


def reflbg():
    l = L(W, 900)
    for y, h_ in ((150, 26), (196, 8)):
        l.poly([(140, y), (1800, y), (1800, y + h_), (140, y + h_)], hx("6b5136"), 0.55)
    for i in range(7):
        x = 230 + i * 230
        c = [hx("7a3b2e"), hx("355a5e"), hx("6a5a34")][i % 3]
        l.curve([(x, 150), (x + 8, 86), (x + 80, 76), (x + 150, 90), (x + 158, 150)], c, 0.55)
    l.poly([(600, 400), (740, 384), (740, 900), (600, 900)], hx("3d5a4c"), 0.55)
    l.poly([(1430, 384), (1600, 400), (1600, 900), (1430, 900)], hx("3d5a4c"), 0.55)
    a = paint(l.arr(), ((22, 6, 4), (11, 3.2, 2.4)), jit=0.05, seed=6)
    np.save("s_reflbg.npy", np.ascontiguousarray((a[..., :3] * a[..., 3:]).astype(np.float32)))


def palesky():
    w = 2600
    l = L(w, H)
    l.grad([(0, hx("a9b4bb")), (0.5, hx("c9cfcf")), (1, hx("e6e1d6"))], 0, 640)
    n = noise2(w, H, 101, 4, 6, 3.6)
    a = l.arr()
    band = np.clip((n - 0.45) * 3, 0, 1) * 0.6
    cl = np.array(hx("dfe0dc"))[None, None]
    a[..., :3] = a[..., :3] * (1 - band[..., None]) + cl * band[..., None]
    save("skyG", paint(a, ((80, 20, 13), (34, 10, 7)), seed=7, horiz=8)[:700])


def bare(l, r, x, y, s):
    def br(p, a, n, ln, wd):
        q = (p[0] + math.sin(a) * ln, p[1] - math.cos(a) * ln)
        l.line([p, q], mix(hx("4f4a48"), hx("8a8078"), r.rand() * 0.5), wd)
        if n:
            [
                br(
                    q,
                    a + d + (r.rand() - 0.5) * 0.3,
                    n - 1,
                    ln * (0.66 + 0.14 * r.rand()),
                    max(1.2, wd * 0.62),
                )
                for d in (-0.42, 0.40)
            ]

    br((x, y), (r.rand() - 0.5) * 0.12, 5, 46 * s, 7 * s)


def landG():
    x0 = LX(249) + W - 700
    w = int(LX(290) - x0) + W + 300
    l = L(w, H)
    r = np.random.RandomState(61)
    n = noise1(w + 10, 6, 33, 1.0, int(w / 260))
    gl = lambda x: 662 - n[int(max(0, min(w, x)))] * 7
    X = 500
    xw = CB(270) - x0
    while X < w - 200:
        if abs(X - xw) < 420:
            X += 200
            continue
        k = r.randint(5)
        if k <= 1:
            [
                bare(l, r, X + i * 90 + r.rand() * 40, gl(X) + 6, 0.8 + r.rand() * 0.7)
                for i in range(1 + r.randint(3))
            ]
            X += 460
        elif k == 2:
            house(l, r, X, gl(X) + 4, 1.4, "6d7378", "d9d6cc")
            bare(l, r, X + 110, gl(X) + 6, 0.9)
            X += 560
        else:
            X += 520
    fieldbase(
        l, r, 0, w, gl, ["b5ab92", "c9c0a6", "a39a84", "d8d2bf", "bdb49c", "e6e3d8"], "8a8068", "d9cfae"
    )
    for i in range(900):
        x = r.rand() * w
        y = 680 + r.rand() * 120
        l.line([(x, y), (x + 2, y - 7 - 6 * r.rand())], hx("8a7d62"), 2, 0.6)
    l.curve([(3100, 702), (3420, 690), (3800, 700), (3900, 726), (3500, 744), (3060, 730)], hx("cfdadd"))
    l.line([(3180, 712), (3600, 706)], hx("f2f5f3"), 4, 0.8)
    # the little stop where someone waits
    l.poly([(xw - 330, H), (xw - 330, 716), (xw + 330, 716), (xw + 330, H)], hx("9d968c"))
    l.poly([(xw - 330, 716), (xw + 330, 716), (xw + 330, 726), (xw - 330, 726)], hx("e4dfd2"))
    l.line([(xw + 190, 716), (xw + 190, 520)], hx("5b625f"), 9)
    l.poly([(xw + 120, 520), (xw + 262, 520), (xw + 262, 556), (xw + 120, 556)], hx("5f7f86"))
    l.line([(xw + 138, 538), (xw + 244, 538)], hx("eef0ea"), 6)
    l.poly([(xw - 250, 716), (xw - 120, 716), (xw - 120, 668), (xw - 250, 668)], hx("86705a"))
    l.poly([(xw - 250, 676), (xw - 120, 676), (xw - 120, 668), (xw - 250, 668)], hx("b59a7a"))
    bp(
        l,
        xw,
        720,
        214,
        "b5626a",
        "6a3a44",
        "bob",
        "1d181c",
        -1,
        (14, 30),
        (-6, 14),
        (3, -3),
        skirt=True,
        sk="e2b48f",
    )
    l.poly([(xw + 44, 718), (xw + 96, 718), (xw + 96, 668), (xw + 44, 668)], hx("7a5a44"))
    l.line([(xw + 58, 668), (xw + 58, 656), (xw + 82, 656), (xw + 82, 668)], hx("4a3428"), 4)
    save(
        "landG",
        feather(
            paint(l.arr(), ((46, 13, 9), (24, 7, 5), (11, 3.2, 2.6), (6, 1.9, 1.6)), seed=18, jit=0.05),
            260,
            200,
        )[180:900],
    )
    np.save("landG_x.npy", x0)


def life():
    """ordinary days: every scene is drawn twice, swapped on the beat"""
    x0 = LX(286) + W - 330
    w = int(LX(350) - x0) + W + 200
    r0 = np.random.RandomState(5)
    base = L(w, H)
    l = base
    r = r0
    gy_ = lambda x: 668
    walls = ["f1e6d0", "d9e2d3", "e9cfae", "c9d6da", "efd9c8", "f6e9d2"]
    roofs = ["5b6470", "8c4b3c", "6d6a68"]
    xg = LX(345) + W - x0 - 200
    X = 40
    while X < xg - 260:  # low houses and trees behind
        wd = 150 + r.rand() * 130
        hh = 92 + r.rand() * 60
        wl = hx(walls[r.randint(6)])
        y = 700
        l.poly([(X, y), (X + wd, y), (X + wd, y - hh), (X, y - hh)], wl)
        l.poly(
            [(X + wd * 0.8, y), (X + wd, y), (X + wd, y - hh), (X + wd * 0.8, y - hh)],
            mix(wl, hx("66789a"), 0.35),
        )
        c = hx(roofs[r.randint(3)])
        l.poly(
            [
                (X - 12, y - hh + 3),
                (X + wd + 12, y - hh + 3),
                (X + wd - 12, y - hh - 36),
                (X + 12, y - hh - 36),
            ],
            c,
        )
        [
            l.line(
                [(X + 6 + i * 13, y - hh + 1), (X + 14 + i * 12.4, y - hh - 33)],
                mix(c, (1, 1, 1), 0.16),
                2.4,
                0.7,
            )
            for i in range(int(wd / 13))
        ]
        for u in np.arange(X + 22, X + wd - 40, 58):
            l.poly(
                [(u, y - hh + 24), (u + 30, y - hh + 24), (u + 30, y - hh + 54), (u, y - hh + 54)],
                hx("4f6d7a") if r.rand() < 0.6 else hx("ffd98c"),
            )
            l.line([(u + 15, y - hh + 24), (u + 15, y - hh + 54)], mix(wl, (1, 1, 1), 0.4), 2.4)
        if r.rand() < 0.6:
            l.poly(
                [
                    (X + wd * 0.42, y),
                    (X + wd * 0.42 + 34, y),
                    (X + wd * 0.42 + 34, y - 52),
                    (X + wd * 0.42, y - 52),
                ],
                hx("8a4a3a"),
            )
            l.poly(
                [
                    (X + wd * 0.42 - 7, y - 20),
                    (X + wd * 0.42 - 1, y - 20),
                    (X + wd * 0.42 - 1, y - 48),
                    (X + wd * 0.42 - 7, y - 48),
                ],
                hx("d8402f"),
            )
            l.poly(
                [
                    (X + wd * 0.42 + 35, y - 20),
                    (X + wd * 0.42 + 41, y - 20),
                    (X + wd * 0.42 + 41, y - 48),
                    (X + wd * 0.42 + 35, y - 48),
                ],
                hx("d8402f"),
            )
        X += wd + 16 + r.rand() * 50
        if r.rand() < 0.6:
            [tree(l, r, X + r.rand() * 70, 704, 24 + r.rand() * 20) for _ in range(5)]
            X += 70
    fl = lambda x: 706
    l.poly([(0, H), (0, 700), (xg + 200, 700), (xg + 320, H)], hx("d8c8a6"))
    l.poly([(0, 700), (xg + 200, 700), (xg + 206, 707), (0, 707)], hx("b7a684"))
    [
        l.line(
            [(x, 716 + q * 80), (x + 22 + 40 * r.rand(), 716 + q * 80)],
            mix(hx("d8c8a6"), hx("b09a74") if r.rand() < 0.55 else hx("f2e8cc"), 0.8),
            2 + 4 * q,
            0.7,
        )
        for x, q in zip(r.rand(500) * (xg + 200), r.rand(500))
    ]
    # wheat at the far end, where the town lets go
    for i in range(5200):
        x = xg + 150 + r.rand() ** 0.8 * (w - xg - 150)
        y = 668 + r.rand() ** 1.2 * 210
        q = (y - 668) / 210
        l.line(
            [(x, y + 10), (x + 3, y - 6 - 16 * q), (x + 9 + 6 * q, y - 14 - 26 * q)],
            mix(hx("b98a2f"), hx("ffe08a"), r.rand()),
            2 + 3.4 * q,
            0.9,
        )
    B0 = base.arr()
    out = []
    for v in (0, 1):
        l = L(w, H)
        r = np.random.RandomState(9)
        X = 150
        pos = []
        F = 758

        def mark(n):
            pos.append((n, X))

        # 1 quilts and a grandmother beating them
        mark("quilts")
        [l.line([(X + q, F - 30), (X + q, F - 236)], hx("6a5a48"), 7) for q in (0, 420)]
        l.line([(X, F - 228), (X + 210, F - 220), (X + 420, F - 228)], hx("4a4038"), 3)
        for i, c in enumerate(("d8566a", "5f93a8", "e9b24a")):
            a = X + 22 + i * 132
            s_ = 6 * (1 if (v == 0) else -1) * (i == 1)
            l.curve(
                [
                    (a, F - 224),
                    (a + 116, F - 222),
                    (a + 118 + s_, F - 140),
                    (a + 114 + s_, F - 66),
                    (a + 4 + s_, F - 64),
                    (a - 2 + s_, F - 140),
                ],
                hx(c),
            )
            [
                l.ell(a + 20 + (j % 3) * 38, F - 196 + (j // 3) * 42, 9, 9, hx("fff1d6"))
                or l.ell(a + 20 + (j % 3) * 38, F - 196 + (j // 3) * 42, 4, 4, mix(hx(c), (0, 0, 0), 0.3))
                for j in range(9)
            ]
        at = bp(
            l,
            X + 478,
            F,
            142,
            "7a6a9a",
            "3a3a48",
            "bun",
            "b9b4b0",
            -1,
            ((118, -10) if v == 0 else (66, -6)),
            (30, 40),
            (4, -4),
            lean=4,
        )
        hnd = (X + 478 - math.sin(math.radians(118 if v == 0 else 66)) * 40, F - 104 - (-16 if v else 22))
        l.line([hnd, (hnd[0] - 46, hnd[1] - (34 if v == 0 else -8))], hx("b98a4a"), 5)
        X += 640
        # 2 breakfast stall
        mark("stall")
        l.poly([(X, F - 4), (X + 250, F - 4), (X + 250, F - 66), (X, F - 66)], hx("9c6a46"))
        l.poly([(X, F - 66), (X + 250, F - 66), (X + 250, F - 74), (X, F - 74)], hx("d9b07a"))
        l.poly([(X - 20, F - 196), (X + 270, F - 196), (X + 250, F - 226), (X, F - 226)], hx("c9473a"))
        [
            l.poly(
                [
                    (X - 20 + i * 48, F - 196),
                    (X + 4 + i * 48, F - 196),
                    (X + 16 + i * 42, F - 226),
                    (X - 4 + i * 42 + 0, F - 226),
                ],
                hx("fff1d6"),
            )
            for i in range(6)
        ]
        [l.line([(X + q, F - 74), (X + q, F - 198)], hx("6a5a48"), 5) for q in (4, 246)]
        for i in range(4):
            l.poly(
                [
                    (X + 26, F - 74 - i * 17),
                    (X + 92, F - 74 - i * 17),
                    (X + 92, F - 88 - i * 17),
                    (X + 26, F - 88 - i * 17),
                ],
                hx("d2a566"),
            )
            l.line([(X + 26, F - 81 - i * 17), (X + 92, F - 81 - i * 17)], hx("a87c44"), 2.4)
        l.poly(
            [
                (X + 22, F - 142 - (12 if v else 0)),
                (X + 96, F - 142 - (12 if v else 0)),
                (X + 84, F - 154 - (12 if v else 0)),
                (X + 34, F - 154 - (12 if v else 0)),
            ],
            hx("c08f50"),
        )
        [
            l.ell(
                X + 58 + 20 * math.sin(i * 1.7 + v * 2),
                F - 170 - i * 13,
                13 + i * 2,
                9 + i,
                (1, 1, 1),
                0.34 - 0.03 * i,
            )
            for i in range(9)
        ]
        bp(
            l,
            X + 150,
            F - 10,
            150,
            "f3efe4",
            "3a4a5a",
            "cap",
            "2c2426",
            -1,
            ((96, -20) if v else (76, -14)),
            (40, 30),
            (3, -3),
            apron="6a8a9a",
            hat="f3efe4",
        )
        for i, (c, d, q) in enumerate((("5f7f9a", 1, 330), ("b0704a", -1, 440))):
            l.poly(
                [(X + q - 18, F), (X + q + 18, F), (X + q + 14, F - 34), (X + q - 14, F - 34)], hx("7a5a44")
            )
            bp(
                l,
                X + q,
                F,
                146,
                c,
                "3a3a48",
                ["short", "bob"][i],
                "2c2426",
                d,
                ((70, 70) if (v == 0) == (i == 0) else (50, 62)),
                (40, 60),
                (2, 8),
                sit=True,
            )
        l.poly([(X + 356, F - 2), (X + 416, F - 2), (X + 416, F - 52), (X + 356, F - 52)], hx("9c6a46"))
        [l.ell(X + q, F - 57, 13, 6, hx("fbf6ea")) for q in (372, 400)]
        X += 640
        # 3 the square dance: four aunties in time
        mark("dance")
        for i, c in enumerate(("d8566a", "e0a23c", "4f8f94", "b85c8a", "6a8a4a")):
            d = 1 if v == 0 else -1
            bp(
                l,
                X + i * 92 + (9 if v else -9),
                F - (6 if (i + v) % 2 else 0) - (i % 2) * 16,
                140,
                c,
                "2f3444",
                ["bob", "bun", "short"][i % 3],
                ["2c2426", "6a6462"][i % 2],
                d,
                (128, 14),
                (-46, -24),
                ((16, -4) if v == 0 else (4, -16)),
                lean=5,
            )
        l.poly([(X + 470, F), (X + 530, F), (X + 530, F - 46), (X + 470, F - 46)], hx("33343c"))
        l.ell(X + 500, F - 24, 14 + 2 * v, 14 + 2 * v, hx("9aa0a6"))
        [
            l.line(
                [(X + 470 - q * 16, F - 60 - q * 10), (X + 462 - q * 16, F - 74 - q * 10)], hx("fff1d6"), 4
            )
            for q in range(1 + 2 * v)
        ]
        X += 660
        # 4 school crossing
        mark("school")
        bp(
            l,
            X + 20,
            F,
            156,
            "3f5f9a",
            "2c3444",
            "cap",
            "2c2426",
            1,
            ((92, 0) if v == 0 else (104, 0)),
            (-88, 0),
            (3, -3),
            hat="f2c230",
        )
        [
            l.poly(
                [
                    (X + 90 + i * 52, F + 18),
                    (X + 116 + i * 52, F + 18),
                    (X + 108 + i * 52, F + 30),
                    (X + 80 + i * 52, F + 30),
                ],
                hx("fffaf0"),
                0.9,
            )
            for i in range(7)
        ]
        for i in range(5):
            c = ["f2c230", "d8566a", "5f93a8", "f2c230", "7aa05a"][i]
            hop = 8 if (i + v) % 2 else 0
            bp(
                l,
                X + 130 + i * 62,
                F + 8 - hop,
                92,
                c,
                "35507f",
                ["bob", "short"][i % 2],
                "2c2426",
                1,
                ((40, 20) if (i + v) % 2 else (-30, 20)),
                ((-30, 20) if (i + v) % 2 else (40, 20)),
                ((20, -18) if (i + v) % 2 else (-14, 16)),
                hat="f2c230" if i % 2 == 0 else None,
            )
            l.curve(
                [
                    (X + 118 + i * 62, F - 54 - hop),
                    (X + 104 + i * 62, F - 50 - hop),
                    (X + 103 + i * 62, F - 28 - hop),
                    (X + 118 + i * 62, F - 26 - hop),
                ],
                hx("c9473a"),
            )
        X += 600
        # 5 haircut under a tree
        mark("barber")
        l.line([(X + 40, F - 20), (X + 36, F - 150)], hx("6b5a48"), 20)
        [tree(l, r, X - 60 + r.rand() * 200, F - 140 - r.rand() * 60, 30 + r.rand() * 18) for _ in range(12)]
        l.poly([(X + 150, F), (X + 190, F), (X + 186, F - 38), (X + 154, F - 38)], hx("7a5a44"))
        at = bp(
            l, X + 170, F, 150, "fbf6ea", "3a3a48", "short", "8d8a86", 1, (30, 60), (20, 50), (2, 8), sit=True
        )
        l.curve([(X + 146, F - 84), (X + 190, F - 86), (X + 204, F - 30), (X + 140, F - 28)], hx("fbf6ea"))
        bp(
            l,
            X + 112,
            F,
            152,
            "5f7f86",
            "3a3a48",
            "short",
            "2c2426",
            1,
            ((104, -12) if v else (96, 6)),
            ((86, -4) if v else (92, -16)),
            (3, -3),
        )
        l.poly([(X + 262, F - 60), (X + 318, F - 60), (X + 318, F - 150), (X + 262, F - 150)], hx("b8d4da"))
        l.poly([(X + 256, F - 54), (X + 324, F - 54), (X + 324, F - 60), (X + 256, F - 60)], hx("8a5a3c"))
        l.line([(X + 290, F), (X + 290, F - 54)], hx("6a5a48"), 8)
        X += 520
        # 6 chess
        mark("chess")
        l.poly([(X + 80, F - 4), (X + 170, F - 4), (X + 176, F - 50), (X + 74, F - 50)], hx("9aa09c"))
        l.poly([(X + 66, F - 50), (X + 184, F - 50), (X + 184, F - 58), (X + 66, F - 58)], hx("d6d6cc"))
        [l.ell(X + 92 + i * 17, F - 60, 6, 3, hx("c9473a") if i % 2 else hx("2c2a2c")) for i in range(5)]
        for q, d, c, h_ in ((30, 1, "6b5a4c", (74, 16)), (222, -1, "5c6b5a", (50, 40))):
            l.poly(
                [(X + q - 16, F), (X + q + 16, F), (X + q + 14, F - 36), (X + q - 14, F - 36)], hx("8a8478")
            )
            bp(
                l,
                X + q,
                F,
                150,
                c,
                "3a3a44",
                "short" if d > 0 else "bald",
                "b9b4b0",
                d,
                (h_ if (v == 0) or d < 0 else (112, 0)),
                (40, 50),
                (2, 8),
                sit=True,
            )
        bp(
            l,
            X + 126,
            F - 24,
            140,
            "8a9aa6",
            "3a3a44",
            "short",
            "55504f",
            1,
            (16, 96),
            (12, 100),
            (3, -3),
            lean=8,
        )
        X += 420
        # 7 bride
        mark("wedding")
        bp(l, X + 60, F, 150, "c9302c", "c9302c", "bun", "1d181c", 1, (60, 30), (20, 40), (3, -3), skirt=True)
        bp(
            l,
            X + 122,
            F,
            158,
            "2c3444",
            "2c3444",
            "short",
            "1d181c",
            -1,
            (56, 30),
            ((140, 0) if v else (120, 0)),
            (3, -3),
        )
        l.ell(X + 92, F - 96, 9, 9, hx("f6c8d0"))
        for i, (c, q) in enumerate((("e0a23c", -60), ("5f93a8", 250), ("7aa05a", 320))):
            bp(
                l,
                X + q,
                F - (7 if (i + v) % 2 else 0),
                142,
                c,
                "3a3a48",
                ["bob", "short", "bun"][i],
                "2c2426",
                1 if q < 0 else -1,
                ((158, 0) if (i + v) % 2 else (128, 0)),
                ((-150, 0) if (i + v) % 2 else (-20, 20)),
                (4, -4),
            )
        q = np.random.RandomState(20 + v)
        [
            l.poly(
                [(a, b), (a + 7, b + 2), (a + 5, b + 8), (a - 1, b + 6)],
                hx(["f2c230", "d8402f", "5f93a8", "f6a6b8"][j % 4]),
            )
            for j, (a, b) in enumerate(zip(X - 40 + q.rand(70) * 360, F - 240 + q.rand(70) * 200))
        ]
        X += 560
        # 8 football
        mark("ball")
        bp(
            l,
            X + 20,
            F - (12 if v else 0),
            104,
            "d8402f",
            "fffaf0",
            "short",
            "2c2426",
            1,
            (60, 20),
            (-50, 20),
            ((62, -10) if v else (-20, 12)),
        )
        bp(
            l,
            X + 300,
            F - (0 if v else 10),
            100,
            "3f7f9a",
            "2c3444",
            "short",
            "2c2426",
            -1,
            (70, 20),
            (-60, 20),
            ((10, -20) if v else (50, -16)),
        )
        bp(
            l,
            X + 170,
            F - (16 if not v else 0),
            96,
            "e0a23c",
            "35507f",
            "bob",
            "2c2426",
            1,
            (150, 0),
            (-150, 0),
            (14, -14),
        )
        bx, by = (X + 96, F - 60) if v else (X + 214, F - 170)
        l.ell(bx, by, 14, 14, hx("fffdf6"))
        l.ell(bx + 3, by - 2, 5, 5, hx("2c2a2c"))
        X += 460
        # 9 scooter with everyone on it
        mark("scooter")
        bb = 5 if v else 0
        y = F - bb
        [
            l.ell(X + q, F - 17, 18, 18, hx("24262c")) or l.ell(X + q, F - 17, 8, 8, hx("b9bcc0"))
            for q in (20, 150)
        ]
        l.curve(
            [
                (X - 6, y - 40),
                (X + 30, y - 52),
                (X + 88, y - 46),
                (X + 104, y - 26),
                (X + 136, y - 32),
                (X + 146, y - 92),
                (X + 160, y - 92),
                (X + 164, y - 24),
                (X + 100, y - 12),
                (X + 16, y - 18),
            ],
            hx("3f8f8a"),
        )
        bp(
            l,
            X + 88,
            y - 8,
            146,
            "5f6f9a",
            "3a3a48",
            "short",
            "2c2426",
            1,
            (66, 14),
            (60, 14),
            (4, 10),
            sit=True,
        )
        bp(
            l,
            X + 38,
            y - 10,
            142,
            "d8566a",
            "3a3a48",
            "bob",
            "2c2426",
            1,
            (70, 0),
            (62, 0),
            (4, 10),
            sit=True,
        )
        bp(
            l,
            X + 122,
            y - 30,
            82,
            "f2c230",
            "35507f",
            "short",
            "2c2426",
            1,
            (74, 0),
            (60, 0),
            (4, 10),
            sit=True,
        )
        X += 340
        # 10 mending a bicycle, and a first walk
        mark("walk")
        [
            l.c.set_line_width(5)
            or l.c.arc(X + q, F - 36, 34, 0, 6.3)
            or l.c.set_source_rgb(*hx("2c2e34"))
            or l.c.stroke()
            for q in (0, 112)
        ]
        l.line([(X, F - 36), (X + 44, F - 86), (X + 96, F - 86), (X + 112, F - 36)], hx("2f7d86"), 5)
        l.line([(X + 44, F - 86), (X + 56, F - 36), (X + 96, F - 86)], hx("2f7d86"), 5)
        bp(
            l,
            X - 50,
            F,
            140,
            "6a8a9a",
            "3a3a48",
            "short",
            "2c2426",
            1,
            ((66, 20) if v else (54, 30)),
            (58, 30),
            (2, 8),
            sit=True,
        )
        bp(
            l,
            X + 330,
            F,
            140,
            "8a6a9a",
            "3a3a48",
            "bun",
            "b9b4b0",
            -1,
            ((52, 6) if v else (60, 6)),
            (46, 6),
            (8, -6),
            lean=20,
        )
        bp(
            l,
            X + 262,
            F - (3 if v else 0),
            64,
            "f2a0a0",
            "5f93a8",
            "short",
            "2c2426",
            -1,
            (110, 0),
            (-96, 0),
            ((16, -14) if v else (-12, 16)),
        )
        X += 540
        p = paint(l.arr(), ((9, 2.8, 2.1), (5, 1.6, 1.3)), jit=0.045, seed=33, thr=0.045)
        out.append(p)
        if v == 0:
            np.save("life_pos.npy", np.array([(q + x0) for _, q in pos]))
            print([(n, int(q + x0)) for n, q in pos], "end", int(X + x0), "gold from", int(xg + x0))
    bg = paint(B0, ((40, 11, 8), (20, 6, 4.4), (9, 2.8, 2.2)), seed=18, jit=0.05, thr=0.05)
    for v in (0, 1):
        a = out[v]
        al = a[..., 3:]
        o = al + bg[..., 3:] * (1 - al)
        c = (a[..., :3] * al + bg[..., :3] * bg[..., 3:] * (1 - al)) / np.maximum(o, 1e-4)
        save(f"life{v}", feather(np.dstack([c, o]), 200, 0)[180:940])
    np.save("life_x.npy", x0)


def goldsky():
    w = 2500
    l = L(w, H)
    l.grad([(0, hx("3f7fa6")), (0.30, hx("8fc0c4")), (0.62, hx("ffe0a0")), (1, hx("ffbf6b"))], 0, 520)
    n = noise2(w, H, 41, 5, 6, 3.2)
    yy = np.mgrid[0:H, 0:w][0] / H
    a = l.arr()
    band = np.clip((n - 0.46) * 5, 0, 1) * np.clip(1.25 - yy * 2.0, 0, 1)
    sh = np.clip((np.roll(n, -30, 0) - n) * 7 + 0.5, 0, 1)[..., None]
    cl = np.array(hx("fff1cf")) * sh + np.array(hx("c98f86")) * (1 - sh)
    a[..., :3] = a[..., :3] * (1 - band[..., None]) + cl * band[..., None]
    img = paint(a, ((70, 20, 13), (32, 9, 6)), seed=2, horiz=6)
    m = L(w, H)
    m.ell(560, 430, 54, 54, (1, 1, 1))
    k = m.arr()[..., 3]
    o = img[..., :3]
    for s_, c, am in ((130, "ff9a4a", 1.1), (36, "ffd890", 0.35)):
        o = o + cv2.GaussianBlur(k, (0, 0), s_)[..., None] * np.array(hx(c), np.float32) * am
    l = L(w, H)
    l.ell(560, 430, 54, 54, hx("fff7d8"))
    o = over(np.clip(o, 0, 1), paint(l.arr(), ((14, 4, 3), (7, 2, 1.6)), jit=0.03, seed=9))
    save("skyI", np.dstack([o, img[..., 3]])[:560])
    l = L(3000, H)
    [
        [
            l.poly(
                [(0, H)]
                + [(x, y - noise1(3001, 6, sd, 1.05, bs)[x] * am) for x in range(0, 3000, 4)]
                + [(3000, H)],
                hx(c),
            )
        ]
        for y, am, sd, c, bs in ((470, 42, 5, "b99a94", 5), (505, 20, 8, "a58a5e", 6))
    ]
    save("hillI", paint(l.arr(), jit=0.05, seed=4)[300:600])


def gold():
    r = np.random.RandomState(11)
    per = 2400
    ov = 260
    bands = np.linspace(520, 1100, 16)
    meta = []
    for b in range(15):
        y0, y1 = bands[b], bands[b + 1]
        v = (y0 - 520) / 560
        hh = int(y1 - y0 + 60 + 90 * v)
        l = L(per + ov, hh + int(60 * v) + 20)
        oy = int(14 + 60 * v)
        n1 = noise1(per + ov + 1, 5, 50 + b, 1.1, 5) * (5 + 20 * v)
        c = mix(mix(hx("e8b75a"), hx("b98a2f"), v), hx("5d6b2c"), v**1.6 * 0.75)
        l.poly([(0, H)] + [(x, oy + n1[x]) for x in range(0, per + ov, 4)] + [(per + ov, H)], c)
        for i in range(int((900 - 560 * v) * 1.35)):
            x = r.rand() * (per + ov)
            y = oy + n1[int(x)] + r.rand() * 60 * (1 + v) - 2
            h_ = (7 + 46 * v) * (0.5 + r.rand())
            q = (3 + 22 * v) * (r.rand() + 0.3)
            l.line(
                [(x, y), (x + q * 0.5, y - h_ * 0.6), (x + q, y - h_)],
                mix(mix(c, hx("ffe28a"), 0.35 + 0.5 * r.rand()), hx("6b5a22"), r.rand() ** 3 * 0.8),
                1.2 + 3.4 * v,
                0.9,
            )
        a = l.arr()
        g = paint(
            a,
            ((10 + 26 * v, 2.5 + 5 * v, 2 + 3.5 * v), (7 + 9 * v, 1.6 + 2 * v, 1.5 + 1.6 * v)),
            jit=0.06,
            seed=60 + b,
            ang=np.full(a.shape[:2], -1.2, np.float32),
            angj=0.9,
        )
        np.save(f"s_gold{b}.npy", pre(periodic(g, ov)))
        meta.append((int(y0) - oy, y0, y1))
    np.save("goldmeta.npy", np.array(meta))
    print("gold", round(time.time() - TT, 1))
    w = 2200
    t = L(w, 120)
    Y0, Y1 = 30, 90
    t.poly([(16, Y0), (w, Y0), (w, Y1), (0, Y1), (0, Y0 + 22)], hx("35604e"))
    t.poly([(18, Y0 - 5), (w, Y0 - 5), (w, Y0 + 3), (12, Y0 + 3)], hx("9db09a"))
    t.poly([(0, Y1 - 14), (w, Y1 - 14), (w, Y1 - 9), (0, Y1 - 9)], hx("e6c35c"))
    wn = []
    for i in range(int(w / 24)):
        x = 20 + i * 24
        if i % 14 == 13:
            t.poly([(x - 3, Y0 - 6), (x + 3, Y0 - 6), (x + 3, Y1), (x - 3, Y1)], hx("1d2f2a"))
            continue
        t.poly([(x - 7, Y0 + 13), (x + 7, Y0 + 13), (x + 7, Y0 + 31), (x - 7, Y0 + 31)], hx("fff0b8"))
        wn.append(x)
    for i in range(95):
        t.ell(20 + i * 23, Y1 + 3, 5, 5, hx("1f2622"))
    save("trainI", paint(t.arr(), ((10, 3, 2.4), (5, 1.6, 1.3)), jit=0.04, seed=7, thr=0.04))
    np.save("trainwin.npy", np.array(wn))


def landJ():
    w = 4400
    l = L(w, H)
    r = np.random.RandomState(4)
    n = noise1(w + 1, 6, 15, 1.0, 7)
    sky_ = None

    def rd(l, y, am, sd, c, bs):
        n = noise1(w + 1, 6, sd, 1.0, bs)
        l.poly([(0, H)] + [(x, y - n[x] * am) for x in range(0, w, 3)] + [(w, H)], hx(c))

    rd(l, 578, 8, 20, "8fa36c", 9)
    for i in range(44):
        q = i / 44
        y = 584 + q**1.5 * 215
        h_ = 2 + q * 20
        x = r.rand() * w - 300
        wd = 260 + r.rand() * 800
        l.poly(
            [(x, y), (x + wd, y - 2), (x + wd + h_ * 4, y + h_ * 1.1), (x - h_ * 3, y + h_ * 1.2)],
            hx(["b9b878", "d9c98a", "7d9a63", "c4d0c4", "a3b574"][r.randint(5)]),
        )
    a = paint(l.arr(), ((60, 8, 6), (28, 5, 4), (12, 3, 2.4)), jit=0.06, seed=22, horiz=20)
    l = L(w, H)
    for ox in (900, 2500, 3600):
        for x, s, rf in (
            (30, 1.0, "8c4b3c"),
            (100, 1.25, "5b6470"),
            (188, 0.9, "9a5a44"),
            (250, 1.1, "5b6470"),
            (-34, 0.8, "6a5a55"),
        ):
            house(l, r, ox + x, 592, s, rf, "efe6d6")
        for i in range(26):
            x = ox - 80 + r.rand() * 420
            s = 9 + r.rand() * 17
            l.ell(x, 594 - s * 0.8, s * 0.75, s * 1.15, mix(hx("4a6b52"), hx("9aa95e"), r.rand()))
    for x, y, s in (
        (420, 668, 1.35),
        (560, 690, 1.6),
        (1520, 650, 1.1),
        (1640, 662, 1.35),
        (1790, 690, 1.7),
        (2300, 660, 1.2),
        (3000, 680, 1.5),
        (3120, 664, 1.2),
        (3900, 680, 1.4),
    ):
        poplar(l, r, x, y, s)
    # the road he takes, along the line
    l.poly([(0, 712), (w, 712), (w, 744), (0, 744)], hx("dcc7a0"))
    [
        l.line(
            [(x, 714 + q * 28), (x + 16 + 26 * r.rand(), 714 + q * 28)],
            hx("b89f78") if r.rand() < 0.6 else hx("f2e6c8"),
            2 + 2 * q,
            0.7,
        )
        for x, q in zip(r.rand(900) * w, r.rand(900))
    ]
    b = paint(l.arr(), ((14, 4, 3), (7, 2.2, 1.7), (4.4, 1.5, 1.2)), jit=0.055, seed=23, thr=0.045)
    al = b[..., 3:]
    o = al + a[..., 3:] * (1 - al)
    c = (b[..., :3] * al + a[..., :3] * a[..., 3:] * (1 - al)) / np.maximum(o, 1e-4)
    save("landJ", np.dstack([c, o])[180:900])
    l = L(2800, H)
    for y, am, sd, c in ((500, 60, 15, "a9bcc2"), (545, 40, 18, "8aa5a2")):
        n = noise1(2801, 6, sd, 1.0, 4)
        l.poly([(0, H)] + [(x, y - n[x] * am) for x in range(0, 2800, 3)] + [(2800, H)], hx(c))
    save("hillJ", paint(l.arr(), jit=0.05, seed=15)[:640])
    ww = 2500
    l = L(ww, H)
    l.grad([(0, hx("7fa3b5")), (0.4, hx("b5c9c9")), (0.75, hx("f0e2cc")), (1, hx("f7dcc0"))], 0, 600)
    n = noise2(ww, H, 52, 5, 6, 3)
    q = l.arr()
    band = np.clip((n - 0.5) * 4, 0, 1) * 0.75
    sh = np.clip((np.roll(n, -24, 0) - n) * 7 + 0.55, 0, 1)[..., None]
    cl = np.array(hx("fbf3e6")) * sh + np.array(hx("a9b5bd")) * (1 - sh)
    q[..., :3] = q[..., :3] * (1 - band[..., None]) + cl * band[..., None]
    save("skyJ", paint(q, ((70, 18, 12), (30, 9, 6)), seed=2, horiz=8)[:680])


def child():
    """the child who takes the seat (drawn facing left, then mirrored)"""
    r = np.random.RandomState(3)
    l = L()
    h, hD, sk = hx("2c2224"), hx("171216"), hx("c98a63")
    rim = hx("ffe9c4")
    jac, jd = hx("c98f2e"), hx("7a5420")
    l.curve(
        [(1330, 1110), (1350, 1010), (1410, 962), (1500, 950), (1580, 966), (1640, 1016), (1664, 1110)], jac
    )
    l.curve([(1500, 955), (1580, 966), (1640, 1016), (1664, 1110), (1520, 1110)], jd)
    l.curve([(1462, 975), (1466, 900), (1536, 900), (1540, 975), (1500, 990)], mix(sk, hD, 0.4))
    l.curve(
        [
            (1396, 830),
            (1386, 856),
            (1378, 872),
            (1385, 882),
            (1386, 904),
            (1404, 926),
            (1450, 940),
            (1490, 920),
            (1480, 820),
        ],
        sk,
    )
    l.curve([(1424, 840), (1414, 890), (1424, 934), (1450, 940), (1490, 922), (1490, 830)], mix(sk, hD, 0.45))
    l.curve(
        [
            (1384, 838),
            (1384, 770),
            (1424, 712),
            (1496, 690),
            (1570, 710),
            (1614, 770),
            (1618, 850),
            (1590, 920),
            (1540, 948),
            (1484, 940),
            (1462, 900),
            (1456, 866),
            (1430, 850),
            (1408, 850),
        ],
        h,
    )
    for i in range(110):
        q = r.rand()
        b = r.rand()
        x0, y0 = 1500 + 30 * (q - 0.5), 704 + 24 * b
        ex_ = 1398 + q * 214
        ey = 852 + 80 * math.sin(q * 2.6) * (0.6 + 0.4 * b)
        s_ = (q - 0.5) * 1.5
        l.curve(
            [
                (x0 + (ex_ - x0) * 0.25 + s_ * 36, y0 + 22 * b),
                (x0 + (ex_ - x0) * 0.8 + s_ * 40, y0 + (ey - y0) * 0.45),
                (ex_, ey),
            ],
            mix(hD, mix(h, rim, 0.25), max(0, 1 - q * 1.4) * r.rand() + 0.12 * r.rand()),
            close=False,
            lw=3 + 3 * r.rand(),
            al=0.55,
        )
    l.curve([(1466, 862), (1452, 846), (1462, 828), (1484, 832), (1488, 866), (1476, 890)], mix(sk, hD, 0.2))
    l.line([(1384, 836), (1384, 770), (1424, 712), (1492, 691)], rim, 4, 0.9)
    l.line([(1386, 856), (1378, 872), (1385, 882), (1386, 904), (1404, 926)], rim, 3.5, 0.9)
    l.line([(1352, 1008), (1410, 962), (1462, 953)], rim, 4, 0.8)
    save("child", np.ascontiguousarray(paint(l.arr(), PLV, jit=0.03, seed=21, thr=0.03)[:, ::-1]))
