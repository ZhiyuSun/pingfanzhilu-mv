"""2:17-5:02  tunnel / winter plain / ordinary days / everyone's runner / the road"""

from core import *
from arm import *
from scrolls_a import LX, CB


class TUN:
    """45 seconds of nothing but himself"""

    AG = [(192, 1), (214, 2), (231, 3), (243, 4)]
    IT = [
        (192, ("paper", "cup", "phone")),
        (200, ("paper", "bottle", "phone")),
        (206, ("flower", "cup", "photo")),
        (211, ("milk", "flower", "photo")),
        (216, ("milk", "toy", "photo")),
        (221, ("toy", "paper", "photo")),
        (226, ("paper", "phone", "bottle")),
        (231, ("bottle", "paper", "letter")),
        (236, ("pills", "paper", "letter")),
        (241, ("pills", "letter", "photo")),
        (247, ("pills", "mug", "photo")),
        (300, ()),
    ]

    def __init__(s):
        s.cab = Cabin((1, 2))
        s.tun = ld("tunnel")
        s.bg = np.load("s_reflbg.npy")
        s.port = {k: (np.load(f"s_port{k}.npy"), np.load(f"s_porta{k}.npy")) for k in (1, 2, 3, 4, "W")}
        s.R = Runner(
            [("run", 212, 228)],
            lambda g: 120.0,
            lambda g: lk([(212, (1500,)), (216, (1180,)), (223, (1080,)), (228, (120,))], g)[0],
            lambda g, x: 742.0,
            lambda g: 300.0,
            {},
        )
        s.sc = None

    def add(s, img, k, x0, y0, b, al=0.42):
        p, a = s.port[k]
        x0 = int(x0)
        y0 = int(y0)
        xa, xb = max(0, x0), min(W, x0 + 760)
        ya, yb = max(0, y0), min(900, y0 + 760)
        r = img[ya:yb, xa:xb]
        A = a[ya - y0 : yb - y0, xa - x0 : xb - x0, None]
        r *= 1 - al * A
        r += p[ya - y0 : yb - y0, xa - x0 : xb - x0] * b

    def frame(s, f):
        g = G(f)
        t = f / FPS
        z = Z(g)
        img = np.zeros((H, W, 3), np.float32)
        kk = pulse(KICK, g, 0.13)
        sn = pulse(SNARE, g, 0.1)
        off = z - Z(200) + PER / 2 - 1080
        strip(img, s.tun, off % PER, 0, 1, 1)  # a lamp passes his face on every beat
        lx = (PER / 2 - off) % PER
        lx = lx if lx < PER - 300 else lx - PER
        near = lambda c, w=430.0: max(
            math.exp(-(((lx - c) / w) ** 2)),
            math.exp(-(((lx + PER - c) / w) ** 2)),
            math.exp(-(((lx - PER - c) / w) ** 2)),
        )
        ent = ramp(g, 192, 194)
        out = ramp(g, 250.4, 254)
        img[:900] = img[:900] * (1 - 0.22) + s.bg * (0.25 + 0.4 * near(1000, 600)) * ent
        # crossfade of ages happens in the dark between two lamps
        i = [k for k, (a, _) in enumerate(s.AG) if a <= g][-1]
        a0, cur = s.AG[i]
        fr = 0.26 + 0.80 * near(1080) + 0.10 * sn
        x0, y0 = 700 + 4 * math.sin(t * 0.7), 118 + 3 * math.sin(t * 1.1)
        w = ramp(g, 205.4, 206.4) * (1 - ramp(g, 225.4, 226.4))
        mv = -110 * w
        if w > 0:
            s.add(img, "W", x0 + 330, y0 + 34, (0.20 + 0.72 * near(1420)) * w, 0.42 * w)
        if i and g < a0 + 0.9:
            q = ramp(g, a0, a0 + 0.9)
            s.add(img, s.AG[i - 1][1], x0 + mv, y0, fr * (1 - q) * ent, 0.42 * (1 - q))
            s.add(img, cur, x0 + mv, y0, fr * q * ent, 0.42 * q)
        else:
            s.add(img, cur, x0 + mv, y0, fr * ent, 0.42)
        # while the child is small the little man is out there again, faint, and then he can't keep up
        if 212 < g < 228:
            if s.sc is None:
                s.sc = sim_scarf(
                    lambda q: s.R.state(G(q)) if 212 <= G(q) <= 228 else None, FR(212) + 1, FR(228)
                )
            st = s.R.state(g)
            put_runner(
                img, st, s.sc.get(f), (f // 3) % 5, op=0.62 * ramp(g, 212.5, 215) * (1 - ramp(g, 224, 227.4))
            )
        l_ = ramp(g, 192, 193)
        img *= 0.25 + 0.75 * l_

        def drops(l, ox, oy):
            r = np.random.RandomState(9)
            for i in range(46):
                x, y, q = r.rand() * W, r.rand() * 900, 1.4 + r.rand() * 2.6
                X = (x - t * 9 * q) % W
                l.line([(X, y), (X - 26 * q, y + 7 * q)], hx("ffc98a"), q * 0.3, 0.12)
                l.ell(X, y, q, q, hx("ffdca8"), 0.28)
            return 1

        layer(img, drops, 0, 0, W, 900, None, 0, 1 - ramp(g, 204, 212))
        if out > 0:  # daylight coming
            xx = np.arange(W) / W
            m = np.clip((xx - (1.25 - 1.5 * out)) * 3.2, 0, 1)[None, :, None].astype(np.float32)
            img[:] = img * (1 - m) + np.array((1.0, 0.98, 0.93), np.float32) * m * (1 + 0.5 * out)
        strip(img, s.cab.sheen, 0, 0, 0.35)
        L_ = near(1000, 520)
        ct = np.array((1.02, 0.80, 0.56), np.float32) * (0.42 + 0.62 * L_) * (1 + 0.10 * kk)
        ct = ct * (1 - out) + np.array((1.35, 1.33, 1.28), np.float32) * out
        prof = np.zeros(W, np.float32)
        s.cab.interior(img, ct, prof, 0.85 * (1 - out))
        hop = 7 * kk
        j = [k for k, (a, _) in enumerate(s.IT) if a <= g][-1]
        a0, its = s.IT[j]
        q = ramp(g, a0, a0 + 0.45)
        XS_ = (1140, 1320, 1500)
        if j and q < 1:
            for x, n in zip(XS_, s.IT[j - 1][1]):
                if n not in its:
                    s.cab.item(img, n, x, 1000, ct, 1 - q)
        prev = s.IT[j - 1][1] if j else ()
        for k, n in enumerate(its):
            x = XS_[k]
            if n in prev and prev.index(n) != k:
                x = XS_[prev.index(n)] + (x - XS_[prev.index(n)]) * q
                o_ = 1
            else:
                o_ = 1 if n in prev or not j else q
            s.cab.item(
                img,
                n,
                x,
                1000,
                ct,
                o_,
                hop * (1 if n not in ("paper", "photo") else 0.4)
                + (26 * (1 - q) * math.sin(math.pi * q) if o_ < 1 else 0),
            )
        age = 1 if g < 231.45 else 2
        dm = 1
        if 230.6 < g < 232.3:
            dm = 1 - 0.8 * math.exp(-(((g - 231.45) / 0.35) ** 2))
        s.cab.passenger(
            img,
            g,
            age,
            ct,
            3.5 - 6 * ramp(g, 212, 215) * (1 - ramp(g, 226, 229)) - 3 * ramp(g, 249, 252),
            dm,
            2.4 * kk,
        )
        w = ramp(g, 212, 213.4) * (1 - ramp(g, 225, 227))
        p = drum(REST_, g, None, 0.95 * w) if w > 0 else LOOSE_
        p = blend(LOOSE_, p, w)
        put_arm(img, g, p, AGE[age], ct * dm, shoulder(g, 0, 0, 2.4 * kk), light=0.55)
        z_ = 1.05 - 0.02 * ramp(g, 192, 250) + 0.05 * ramp(g, 204, 250)
        return s.cab.finish(img, f, g, (z_, 1060, 470), 1, 1.1, shake=1.6 * kk, gate=0.72)


class DAY:
    """the plain, then ordinary days"""

    def __init__(s):
        s.cab = Cabin((2,))
        s.skyG, s.skyB, s.far, s.mid0, s.near, s.pol, s.lG, s.l0, s.l1 = [
            ld(n) for n in "skyG sky far mid0 near poles landG life0 life1".split()
        ]
        s.xG, s.xL = float(np.load("landG_x.npy")), float(np.load("life_x.npy"))
        s.skyI = ld("skyI")
        s.meta = np.load("seameta.npy")
        pos = np.load("life_pos.npy")
        gX = lambda X: float(
            np.interp(X, [LX(q) for q in np.arange(286, 352, 0.1)], np.arange(286, 352, 0.1))
        )
        sz = lambda g: lk([(319, (96,)), (328, (140,)), (340, (165,))], g)[0]
        xs = lambda g: lk([(319, (2050,)), (327, (1180,)), (334, (1010,)), (349, (1010,))], g)[0]
        P_ = [
            ("jog", 319, 328),
            ("leap", 328, 329, 70),
            ("leap", 329, 330.5, 120),
            ("jog", 330.5, 336),
            ("leap", 336, 337, 110),
            ("leap", 337, 338.5, 170),
            ("leap", 338.5, 339, 24),
            ("leap", 339, 340, 110),
            ("leap", 340, 342.5, 250),
            ("run", 342.5, 344),
            ("leap", 344, 346.5, 290),
            ("run", 346.5, 348),
            ("leap", 348, 352, 300),
        ]
        s.path = P_
        s.R = Runner(P_, sz, xs, lambda g, x: 772.0, lambda g: RL * VN(g), {})
        s.sc = None
        s.fx = FX(3)
        for g in np.arange(326, 348, 0.5):
            s.fx.burst(
                g,
                xs(g),
                772,
                3 + 6 * hitat(g),
                (-60, 140),
                (40, 220),
                5,
                ["e6d9b2", "d8c8a6", "ffe08a"],
                0.5,
                500,
            )
        for g in (330.5, 338.5, 340, 342.5, 346.5):
            s.fx.burst(g, 1010, 772, 20, (-160, 260), (60, 320), 6, ["ffe08a", "fff1d6", "e7b84a"], 0.75)
        s.pz = lambda k: Z(257) + k * PER  # poles pass him on the snares

    def frame(s, f):
        g = G(f)
        t = f / FPS
        z = Z(g)
        lx = LX(g)
        img = np.zeros((H, W, 3), np.float32)
        kk = pulse(KICK, g, 0.13)
        sn = pulse(SNARE, g, 0.1)
        d = ramp(g, 283, 291)
        gold = ramp(g, 338, 347)
        img[560:900] = np.array(hx("d9d4c6"), np.float32) * (1 - d) + np.array(hx("e8d6ae"), np.float32) * d
        strip(img, s.skyG, 30 + 5 * (t - 180), 0, 1 - d)
        if d > 0:
            strip(img, s.skyB, 200 + 6 * (t - 200), 0, d)
        if gold > 0:
            strip(img, s.skyI, 200 + 3 * (t - 240), 0, gold)
        p = np.zeros_like(img)
        q = 0.42 + 0.58 * d
        b = img.copy()
        strip(img, s.far, 500 + RF * (z - Z(255)) * 0.35, 0)
        strip(img, s.mid0, (300 + RM * (z - Z(255))) % 3500, 0, 1, 1)
        img[:] = b * (1 - q) + img * q
        if g < 291.5:
            strip(img, s.lG, lx - s.xG, 180)
        if g > 283:
            strip(img, (s.l0, s.l1)[int(g + 1e-3) % 2], lx - s.xL, 180 - 2.5 * kk)
        warm = np.array(
            lk(
                [
                    (254, (0.94, 0.97, 1.02)),
                    (286, (0.98, 0.99, 1.0)),
                    (292, (1.03, 1.01, 0.97)),
                    (336, (1.04, 1.0, 0.94)),
                    (348, (1.10, 0.98, 0.82)),
                ],
                g,
            ),
            np.float32,
        )
        img *= warm
        st = None
        if g >= 319:
            if s.sc is None or f not in s.sc:
                a = max(FR(319) + 1, f - 30)
                s.sc = sim_scarf(lambda q: s.R.state(G(q)), a, min(FR(348) + 2, f + 900))
            st = s.R.state(g)
            z_ = st["s"] / 170
            if st["gr"]:
                layer(
                    img,
                    lambda l, x0, y0: l.ell(60 * z_, 14 * z_, 40 * z_, 6 * z_, hx("4a3a22"), 0.3) or 1,
                    st["hip"][0] - 64 * z_,
                    768 - 10 * z_,
                    int(120 * z_),
                    int(28 * z_),
                )
            put_runner(img, st, s.sc.get(f), (f // 3) % 5)
            layer(
                img,
                lambda l, x0, y0: s.fx.draw(l, g, x0, y0, RL * VN(g)),
                420,
                240,
                1200,
                620,
                FXL,
                700 + (f // 3) % 5,
            )
        # poles
        k1 = math.floor((Z(287) - s.pz(0)) / PER)
        prof = np.zeros(W, np.float32)
        xx = np.arange(W)
        off = z - s.pz(0) + PER / 2 - 1000
        lastx = 1000 + s.pz(k1) - z
        if lastx > -120:
            strip(img, s.pol, off, 238, 1, 1, lastx + 90)
        for k in range(-3, k1 + 1):
            c = 1000 + s.pz(k) - z
            if -400 < c < W + 400:
                prof += 0.42 * np.exp(-(((xx - c) / 105.0) ** 2)).astype(np.float32)
        b = img[740:900].copy()
        strip(img, s.near, z, 752, 1 - gold * 0.0, 1)
        tn = np.array((0.98, 0.84, 0.80), np.float32) * (1 - d) + np.array((1.03, 1.0, 0.94), np.float32) * d
        m = np.abs(img[752:892] - b[12:152]).max(2, keepdims=True) > 1e-4
        n_ = img[752:892]
        if d < 1:
            gr = n_.mean(2, keepdims=True)
            n_ = n_ * d + (gr * np.array((1.12, 1.04, 0.88), np.float32) * 1.05) * (1 - d)
        img[752:892] = np.where(m, n_ * tn, img[752:892])
        fl = 1 - ramp(g, 254, 257.5)
        if fl > 0:
            img[:] = img * (1 - fl) + np.array((1.0, 0.985, 0.95), np.float32) * fl * 1.15
        strip(img, s.cab.sheen, 0, 0)
        ct = np.array(
            lk(
                [
                    (254, (1.35, 1.33, 1.28)),
                    (257.5, (0.86, 0.88, 0.92)),
                    (280, (0.86, 0.87, 0.90)),
                    (283, (0.94, 0.92, 0.90)),
                    (292, (1.05, 1.02, 0.97)),
                    (336, (1.08, 1.02, 0.94)),
                    (348, (1.22, 1.02, 0.80)),
                ],
                g,
            ),
            np.float32,
        )
        s.cab.interior(img, ct, prof)
        hop = 8 * kk
        # what he is given, what is taken; what goes by; what stays
        c = s.cab
        ev = dict(photo=(247, 269, 1500), apple=(259, 267, 1424), toy=(261, 265, 1140))
        for n, (a, b_, x) in ev.items():
            o_ = (1 if n == "photo" else ramp(g, a - 0.12, a + 0.25)) * (1 - ramp(g, b_ - 0.12, b_ + 0.3))
            c.item(
                img, n, x, 1006, ct, o_, (20 * (1 - ramp(g, a, a + 0.4)) if g < a + 1 and n != "photo" else 0)
            )
        o_ = 1 - ramp(g, 262.88, 263.3)
        c.item(img, "pills", 1140, 1000, ct, 1 - ramp(g, 255.8, 256.6))
        c.item(img, "mug", 1320, 1000 if g < 255 else 1000 - 10 * ramp(g, 255, 257), ct, 1, hop, 0.25 * hop)
        c.steam(img, g, 1320, 865, 0.4 + 0.6 * ramp(g, 284, 292))
        if g > 288:
            c.item(img, "flower", 1500, 1000, ct, ramp(g, 300, 301), hop * 0.7)
        look = lk(
            [
                (254, (3,)),
                (258, (1,)),
                (268.5, (1,)),
                (270.4, (-1,)),
                (272.6, (-1,)),
                (276, (5,)),
                (283, (4,)),
                (290, (0,)),
                (318, (1,)),
                (322, (0,)),
                (330, (-1,)),
                (346, (-5,)),
                (349, (-5,)),
            ],
            g,
        )[0]
        if st is not None and g > 327:
            look = max(-9, -9 * (690 - st["hip"][1]) / 440) * ramp(g, 327, 329)
        pd = float(np.interp(430, xx, prof))
        c.passenger(img, g, 2, ct, look, 1 - 0.5 * pd, 2.8 * kk + 1.3 * sn)
        w = ramp(g, 320.5, 323)
        p = (
            blend(
                LOOSE_,
                drum(REST_, g, s.R if g > 328 else None, 0.35 * ramp(g, 321, 323) + 0.65 * ramp(g, 325, 331)),
                w,
            )
            if w > 0
            else LOOSE_
        )
        put_arm(img, g, p, AGE[2], ct * (1 - 0.35 * pd), shoulder(g, 0, 0, 2.8 * kk + 1.3 * sn))
        q_ = 1 - ramp(g, 254, 266)
        z_ = 1 + 0.08 * q_ + 0.02 * ramp(g, 262, 284) + 0.9 * max(0, (g - 343.5) / 4.7) ** 2.6
        return c.finish(img, f, g, (z_, 1010 + 50 * q_, 470), 1 - 0 * g, 0.8, shake=2 * kk)


class SEA:
    """outside at last: every window lets its own little runner go"""

    COL = [
        "f4efe0",
        "f7c948",
        "e08a3a",
        "2f7281",
        "efb0a0",
        "3f5484",
        "7f9f58",
        "fff6e6",
        "a8566f",
        "5aa39b",
        "6b4a6e",
    ]

    def __init__(s):
        s.cab = Cabin((2,))
        s.sky, s.hill, s.train = ld("skyI"), ld("hillI"), ld("trainI")
        s.wn = np.load("trainwin.npy")
        s.meta = np.load("goldmeta.npy")
        s.g = [ld(f"gold{b}") for b in range(15)]
        r = np.random.RandomState(11)
        s.P = []
        cnt = [
            (350, 1),
            (351, 2),
            (352, 4),
            (353, 7),
            (354, 12),
            (355, 22),
            (356, 40),
            (357, 70),
            (358, 90),
            (359, 90),
        ]
        for g0, n in cnt:
            for _ in range(n):
                for _t in range(30):
                    v = r.rand() ** 1.45 if g0 > 352 else 0.25 + 0.5 * r.rand()
                    y = 540 + v * 428
                    x = r.rand() * (W + 240) - 120
                    if not (y > 640 and abs(x - 960) < 170 + (y - 650) * 0.4):
                        break
                s.P.append(
                    [
                        y,
                        x,
                        18 + v * 150,
                        r.randint(len(s.COL)),
                        g0,
                        r.randint(2),
                        r.rand() * 30 - 15,
                        375 + r.rand() * 6.6,
                        r.rand(),
                    ]
                )
        s.P.sort(key=lambda q: q[0])

        def bake(C_, z, fn, n, lv):
            o = []
            for i in range(n):
                st = fn(i)
                w, h = int(z * 2.1), int(z * 1.9)
                l = L(w, h)
                draw_runner(l, st, None, st["hip"][0] - w * 0.52, st["hip"][1] - h * 0.52, C_)
                p = paint(l.arr(), lv, jit=0.03, seed=i, thr=0.03)
                al = p[..., 3]
                rim = np.clip(al - np.roll(np.roll(al, 2, 1), 2, 0), 0, 1)[..., None]
                p[..., :3] = p[..., :3] * (1 - 0.55 * rim) + np.array(hx("ffe7a6"), np.float32) * 0.55 * rim
                o.append((pre(p), w * 0.52, h * 0.52))
            return o

        s.SZ = (170, 72)
        s.spr = []
        for z in s.SZ:
            R = Runner(
                [("run", 0, 2), ("leap", 2, 4, 60), ("walk", 4, 6)],
                lambda g: z,
                lambda g: 500.0,
                lambda g, x: 500.0,
                lambda g: 300.0 * z / 170,
                {},
            )
            lv = ((6.0, 1.8, 1.4), (3.4, 1.1, 0.9)) if z > 100 else ((3.4, 1.1, 0.9),)
            s.spr.append(
                [
                    dict(
                        run=bake(rcol(c), z, lambda i: R.state(i / 14.0), 14, lv),
                        leap=bake(rcol(c), z, lambda i: R.state(2.36 + i * 0.17), 8, lv),
                        walk=bake(rcol(c), z, lambda i: R.state(4 + i / 8.0), 16, lv),
                    )
                    for c in s.COL
                ]
            )
        l = L(120, 30)
        l.ell(60, 15, 48, 9, hx("4a3510"), 1)
        s.sh = pre(cv2.GaussianBlur(l.arr(), (0, 0), 2))
        s.fl = []
        for c in s.COL:
            l = L(70, 70)
            [
                (
                    l.line([(35 + dx * 0.5, 68), (35 + dx, 34 + dy)], hx("6d7a35"), 2.6),
                    [
                        l.ell(35 + dx + 6 * math.cos(a), 30 + dy + 6 * math.sin(a), 4.4, 4.4, hx(c))
                        for a in np.arange(0, 6, 1.25)
                    ],
                    l.ell(35 + dx, 30 + dy, 3, 3, hx("e9ae34")),
                )
                for dx, dy in ((-16, 6), (0, -8), (15, 3))
            ]
            s.fl.append(pre(paint(l.arr(), ((3.4, 1.3, 1.0),), seed=4, thr=0.03)))
        P_ = [
            ("leap", 346, 349, 280),
            ("leap", 349, 350.5, 150),
            ("leap", 350.5, 352, 170),
            ("run", 352, 356),
            ("leap", 356, 358.5, 300),
            ("run", 358.5, 360),
        ]
        for q in (360, 364, 368, 372):
            P_ += [("leap", q, q + 2.5, 330), ("run", q + 2.5, q + 4)]
        P_ += [("jog", 376, 379), ("walk", 379, 384)]
        s.R = Runner(
            P_, lambda g: 178.0, lambda g: 960.0, lambda g, x: 795.0, lambda g: RL * VN(g) * 1.02 + 1, {}
        )
        s.path = P_
        s.sc = None
        s.fx = FX(4)
        for q in P_:
            if q[0] == "leap" and q[1] > 347:
                s.fx.burst(
                    q[2],
                    960,
                    795,
                    26,
                    (-200, 300),
                    (80, 380),
                    6.5,
                    ["ffe08a", "fff1d6", "e7b84a", "c9a03a"],
                    0.85,
                    700,
                )

    def frame(s, f):
        g = G(f)
        t = f / FPS
        z = Z(g)
        img = np.zeros((H, W, 3), np.float32)
        kk = pulse(KICK, g, 0.14)
        sn = pulse(SNARE, g, 0.1)
        T_ = z - Z(348)
        img[:] = np.array(hx("ffc873"), np.float32)
        strip(img, s.sky, 60 + 2.5 * (t - 248), 0)
        strip(img, s.hill, 60 + 0.012 * T_, 300)
        cm = min(1, (g - 348) / 30)
        tx = 560 - 240 * S((g - 348) / 20) + 14 * math.sin(t * 0.5)
        strip(img, s.train, -tx, 438)
        layer(
            img,
            lambda l, ox, oy: [
                l.poly(
                    [
                        (x + tx - 7 - ox, 481 - oy),
                        (x + tx + 7 - ox, 481 - oy),
                        (x + tx + 7 - ox, 499 - oy),
                        (x + tx - 7 - ox, 499 - oy),
                    ],
                    hx("ffe9a6"),
                    0.55 * (kk + 0.5 * sn),
                )
                for x in s.wn
                if -10 < x + tx < W + 10
            ]
            or 1,
            0,
            440,
            W,
            70,
            None,
            0,
            1,
            3,
        )
        k = 0
        st = s.R.state(g)
        drew = False
        if s.sc is None:
            s.sc = sim_scarf(lambda q: s.R.state(G(q)), FR(348) - 1, FR(383) + 3)
        u4 = (g - 360) % 4
        jump = 360 <= g < 376 and u4 < 2.5
        slow = ramp(g, 374, 381)
        nav = ramp(g, 379.5, 382.6)
        for b, (ys, y0, y1) in enumerate(s.meta):
            v = RL * (y0 + 18 - 520) / 272.0
            strip(img, s.g[b], v * T_ + b * 613, int(ys) - (2.2 * kk if b > 6 else 0), 1, 1)
            while k < len(s.P) and s.P[k][0] < y1:
                y, x, zz, ci, g0, par, dr, g1, rnd = s.P[k]
                k += 1
                if g < g0:
                    continue
                a = min(1, (g - g0) / 1.5)
                sw = x + dr * 4 * math.sin((g - g0) * 0.21 + rnd * 6) + (g - g0) * 0
                big = 0 if zz > 62 else 1
                base = s.SZ[big]
                if a < 1:
                    xw = s.wn[int(rnd * (len(s.wn) - 1))] + tx
                    xw = max(60, min(W - 60, xw if tx - 20 < xw < W else 700 + rnd * 1100))
                    X = xw + (sw - xw) * a
                    Yf = 498 + (y - 498) * a - (90 + zz * 1.5) * 4 * a * (1 - a) * 0.8
                    Q = 12 + (zz - 12) * a
                    sp = s.spr[big][ci]["leap"][min(7, int(a * 8))]
                    hop = 1
                else:
                    X = sw
                    Q = zz
                    Yf = y
                    hop = 0
                    if g > g1:
                        fd = ramp(g, g1, g1 + 1.4)
                        vX = v * 0
                        q = zz / 170 * 1.3
                        if fd > 0:
                            sprite(img, s.fl[ci], X, y + 4, 0, 35, 66, fd, ONE, max(0.25, q))
                        if fd >= 1:
                            continue
                        op = 1 - fd
                    else:
                        op = 1
                    dl = 0.38 * (1 - (y - 540) / 430) + 0.10 * rnd
                    uj = (u4 - dl) / (1.75 + 0.35 * rnd)
                    if jump and 0 < uj < 1:
                        u = uj
                        H_ = zz * (0.62 + 0.34 * rnd) * (1 - abs(2 * u - 1) ** 2.3)
                        w = 0.05 + 0.9 * u
                        sp = s.spr[big][ci]["leap"][min(7, int(w * 8))]
                        Yf = y - H_
                        hop = u > 0.06
                    elif slow > 0.35:
                        sp = s.spr[big][ci]["walk"][int(((g * 0.5 + rnd * 0.0 + 0.5 * par) % 1) * 16) % 16]
                    else:
                        sp = s.spr[big][ci]["run"][int(((g + 0.5 * par) % 1) * 14) % 14]
                    sprite(img, s.sh, X - Q * 0.1, y, 0, 60, 15, 0.38 * op * (1 - 0.4 * hop), ONE, Q / 120.0)
                    im, cx, cy = sp
                    sc_ = Q / base
                    ft = 0.455 if not hop else 0.30
                    sprite(img, im, X, Yf - Q * ft, 0, cx, cy + 0 * Q, op, ONE, sc_)
                    continue
                im, cx, cy = sp
                sprite(img, im, X, Yf - Q * 0.3, 0, cx, cy, 1, ONE, Q / base)
            if not drew and y1 > 795:
                drew = True
                layer(
                    img,
                    lambda l, x0, y0_: l.ell(70, 16, 52, 8, hx("4a3510"), 0.36) or 1,
                    960 - 78,
                    785,
                    140,
                    32,
                )
                if nav < 1:
                    put_runner(img, st, s.sc.get(f), (f // 3) % 5, op=1)
                if nav > 0:
                    put_runner(img, st, s.sc.get(f), (f // 3) % 5, rcol("26364d", "d8372b"), nav, adult=True)
                layer(
                    img,
                    lambda l, x0, y0_: s.fx.draw(l, g, x0, y0_, RL * VN(g)),
                    400,
                    380,
                    1200,
                    560,
                    FXL,
                    700 + (f // 3) % 5,
                )
        # drifting seed light
        if not hasattr(s, "mo"):
            r = np.random.RandomState(5)
            s.mo = [
                (r.rand() * W, 360 + r.rand() * 640, 1 + 2.6 * r.rand(), r.rand() * 6, 20 + r.rand() * 120)
                for _ in range(190)
            ]

        def mot(l, ox, oy):
            for x, y, q, ph, v in s.mo:
                l.ell(
                    (x - v * (t - 248) - 0.2 * T_ * q / 3) % W,
                    y + 16 * math.sin(t * 0.8 + ph) - 26 * kk * q / 3,
                    q,
                    q * 0.85,
                    hx("fff3c0"),
                    0.25 + 0.45 * (0.5 + 0.5 * math.sin(t * 2 + ph)),
                )
            return 1

        layer(img, mot, 0, 340, W, 700, None, 0, ramp(g, 350, 358))
        img *= np.array(
            lk([(348, (1, 1, 1)), (372, (1.02, 1, 0.98)), (383, (0.98, 0.98, 1.0))], g), np.float32
        )
        z_ = 1.34 - 0.34 * S((g - 348) / 12) + 0.10 * ramp(g, 372, 383) + 0.012 * kk
        wh = 1 - ramp(g, 348, 349.4)
        if wh > 0:
            img[:] = img * (1 - 0.75 * wh) + np.array((1.05, 0.98, 0.80), np.float32) * 0.75 * wh
        en = ramp(g, 381.6, 383.2)
        img[:] = img * (1 - en) + np.array(hx("f3ead8"), np.float32) * en
        return s.cab.finish(img, f, g, (z_, 960, 700), 1, 0.9, shake=3 * kk)


CH = dict(jac=hx("c98f2e"), jacD=hx("7a5420"), skin=hx("d09468"), rim=hx("ffe9c4"))

CREST = P_(
    (742, 26, 4),
    (0.80, -0.10, -0.60),
    4,
    ((16, 26, 16), (20, 30, 18), (25, 34, 20), (31, 38, 22)),
    6,
    (16, 30),
)


class END:
    """he gets off; someone else sits down"""

    def __init__(s):
        s.cab = Cabin((2,))
        s.sky, s.hill, s.land, s.near, s.child = [ld(n) for n in "skyJ hillJ landJ near child".split()]
        s.Z0 = Z(383)
        s.wx = lambda g: 1010 + 44 * (g - 383) - RL * (Z(g) - s.Z0)  # walker, on the ground
        s.W = Runner(
            [("walk", 380, 424)], lambda g: 150.0, s.wx, lambda g, x: 732.0, lambda g: RL * VN(g), {}
        )
        s.scW = None
        xs = lambda g: lk([(404, (560,)), (408, (900,)), (412, (1180,)), (424, (1420,))], g)[0]
        s.pY = [
            ("leap", 404, 406.5, 250),
            ("jog", 406.5, 411),
            ("leap", 411, 413.5, 260),
            ("jog", 413.5, 424),
        ]
        s.Y = Runner(
            s.pY,
            lambda g: lk([(404, (60,)), (407, (104,)), (424, (112,))], g)[0],
            xs,
            lambda g, x: 664.0,
            lambda g: RL * VN(g) + 40,
            {404: 640.0},
        )
        s.scY = None

    def frame(s, f):
        g = G(f)
        t = f / FPS
        z = Z(g) - s.Z0
        img = np.zeros((H, W, 3), np.float32)
        img[560:900] = np.array(hx("f3dcc2"), np.float32)
        strip(img, s.sky, 40 + 3 * (t - 273), 0)
        strip(img, s.hill, 100 + 0.02 * z, 0)
        strip(img, s.land, 300 + RL * z, 180)
        if s.scW is None:
            s.scW = sim_scarf(lambda q: s.W.state(G(q)), FR(383) - 1, min(NF, FR(424)), 2600)
            s.scY = sim_scarf(
                lambda q: s.Y.state(G(q)) if 404 <= G(q) <= 424 else None, FR(404) + 1, min(NF, FR(424))
            )
        if g > 404:
            st = s.Y.state(g)
            put_runner(img, st, None, (f // 3) % 5, YCOL, ramp(g, 404, 404.6))
        st = s.W.state(min(423.9, g))
        layer(
            img,
            lambda l, x0, y0: l.ell(52, 10, 40, 6, hx("6a5636"), 0.36) or 1,
            st["hip"][0] - 56,
            724,
            110,
            22,
        )
        put_runner(img, st, s.scW.get(f), (f // 4) % 4, rcol("26364d", "d8372b"), adult=True)
        strip(img, s.near, z + 400, 754, 1, 1)
        wh = 1 - ramp(g, 383, 385.5)
        if wh > 0:
            img[:] = img * (1 - wh) + np.array(hx("f3ead8"), np.float32) * wh
        strip(img, s.cab.sheen, 0, 0)
        ct = np.array(
            lk([(383, (1.08, 1.04, 0.96)), (400, (1.02, 1.0, 0.96)), (424, (1.0, 0.96, 0.90))], g), np.float32
        )
        kk = pulse(KICK, g, 0.13) * (1 if g > 391 else 0.2)
        s.cab.interior(img, ct)
        s.cab.item(img, "mug", 1320, 990, ct, 1, 4 * kk, 0.8 * kk)
        s.cab.item(img, "flower", 1500, 1000, ct, 1, 2 * kk)
        s.cab.item(img, "ticket", 1130, 1012, ct, 1, 1.5 * kk)
        s.cab.steam(img, g, 1320, 865)
        up = ramp(g, 392.6, 395.2)
        ov = math.sin(math.pi * ramp(g, 394.4, 396.4)) * 8
        if up > 0:
            br = 1.5 * math.sin(t * 1.9)
            look = -3 * ramp(g, 404, 406) * (1 - ramp(g, 409, 411)) - 4 * ramp(g, 411, 412) * (
                1 - ramp(g, 413, 415)
            )
            sprite(
                img,
                s.child,
                430 + 36 * (1 - up),
                1080 + 470 * (1 - up) - ov + br + 2 * kk,
                look * 0.6 + 0.4 * math.sin(t * 1.2),
                430,
                1080,
                1,
                ct,
            )
            hu = ramp(g, 395.2, 397.6)
            w = ramp(g, 400.5, 402.5)
            sh = V(532, 118, 232) + V(36 * (1 - up), -(470 * (1 - up) - ov + br + 2 * kk) / CP, 0)
            q = settle(CREST, sc=0.74) if not hasattr(s, "cr") else s.cr
            s.cr = q
            p = q.copy()
            if w > 0:
                la = drum(
                    REST_,
                    g,
                    s.Y if g >= 404 else None,
                    0.45 * ramp(g, 401, 402.5) + 0.6 * ramp(g, 404, 404.5),
                )
                d_ = la - REST_
                p = q + d_ * w
                p[1] = q[1] + d_[1] * 0.74
            p[1] += 70 * math.sin(math.pi * hu) * (hu < 1) - 0
            p[0] -= 150 * (1 - hu)
            p[2] += 190 * (1 - hu)
            p[1] -= 150 * (1 - hu) ** 2
            if hu > 0:
                put_arm(img, g, p, CH, ct, sh, 0.74)
        z_ = 1.03 - 0.03 * ramp(g, 383, 400) + 0.03 * ramp(g, 404, 422)
        fd = 1 - ramp(g, 414.5, 419.5)
        out = s.cab.finish(img, f, g, (z_, 1010, 470), 1, 0.8, shake=kk)
        if fd < 1 or g > 414:
            if not hasattr(s, "tt"):
                from PIL import Image, ImageDraw, ImageFont

                im = Image.new("L", (W, H), 0)
                d = ImageDraw.Draw(im)
                fp_, ix_ = font("Bold")
                F2 = ImageFont.truetype(fp_, 38, index=ix_)
                T2 = "音乐　朴树《平凡之路》"
                w = sum(d.textlength(c, font=F2) + 8 for c in T2) - 8
                x = (W - w) / 2
                for c in T2:
                    d.text((x, 512), c, font=F2, fill=225)
                    x += d.textlength(c, font=F2) + 8
                s.tt = np.asarray(im).astype(np.float32) / 255
            o = out.astype(np.float32) * fd
            a = ramp(g, 417.2, 419) * (1 - ramp(g, 421.6, 422.7))
            o = o + s.tt[..., None] * np.array((250, 240, 220), np.float32) * a
            out = np.clip(o + 0.5, 0, 255).astype(np.uint8)
        return out
