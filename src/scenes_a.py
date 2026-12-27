"""0:00-2:17  departure / the drawing on the glass / chorus 1 / rooftops at dusk / city / storm"""

from core import *
from arm import *
from scrolls_a import LX, CB, PKB, ROOFB, CITY, STORM, PIER, gB


def ridge_top(s, y0, smooth=17):
    a = s[..., 3] > 128
    t = np.where(a.any(0), a.argmax(0), s.shape[0]).astype(np.float32) + y0
    return cv2.blur(t[None], (smooth, 1))[0]


Z81 = Z(81)
POLE0 = PER / 2 - 1000 - Z81


def polex(k, g):
    return 1000 + Z81 + k * PER - Z(g)  # screen x of pole k (k=0 passes him on beat 81)


def wire(g, x):
    u = ((x + Z(g) + POLE0) - PER / 2) / PER % 1.0
    d = min(u, 1 - u) * PER
    return 238 + 38 + 60 * 4 * u * (1 - u) - 25 * math.exp(-((d / 34) ** 2))


def hopA(ya, yb, T, want):
    top = 150
    return max(24, min(want, (ya + yb) / 2 - top - 20))


class S1:
    def __init__(s):
        s.cab = Cabin((0, 1))
        L_ = ld
        s.sky = {k: ld(n) for k, n in dict(A="skyA", B="sky", C="skyC", D="skyD", E="skyE").items()}
        s.far, s.mid0, s.near, s.shrub, s.pol, s.boat = [
            ld(n) for n in "far mid0 near shrub poles boat".split()
        ]
        s.stat = [ld("station0"), ld("station1")]
        s.land = {k: ld("land" + k) for k in "ABCDE"}
        s.crowd = [ld("crowdB0"), ld("crowdB1")]
        s.cityfar, s.lamp, s.rail, s.carR, s.carL, s.onc = [
            ld(n) for n in "cityfar lampD railD carR carL oncoming".split()
        ]
        s.wave = [ld(f"wave{k}") for k in range(3)]
        s.x0 = dict(
            A=float(np.load("landA_x.npy")),
            B=LX(76),
            C=float(np.load("landC_x.npy")),
            D=float(np.load("landD_x.npy")),
            E=float(np.load("landE_x.npy")),
        )
        s.meta = np.load("seameta.npy")
        s.sea = [[ld(f"sea{k}_{v}") for v in (0, 1)] for k in range(len(s.meta))]
        s.seabase = np.repeat(np.load("s_seabase.npy").astype(np.float32), W, 1)
        s.rt = ridge_top(s.mid0, 0)
        deck = np.load("deck.npy")
        xa, xb = deck
        s.deck = [(xa, 548), (xa + 260, 556), (xb - 420, 700), (xb - 120, 640), (xb, 566)]
        s.port = [
            (np.load(f"s_port{i}.npy"), np.ascontiguousarray(np.load(f"s_porta{i}.npy"))) for i in (0, 1)
        ]
        s.setup()

    def ground(s, g, x):
        if g < 34:
            return 600.0
        if g < 50:
            q = x + 30 + RM * (Z(g) - Z(76))
            q = max(0, min(len(s.rt) - 1, q % len(s.rt)))
            return float(s.rt[int(q)]) + 3
        if g < 78:
            return 653.0
        if g < 111.5:
            return gB(LX(g) + x - s.x0["B"])
        if g < 125:
            return wire(g, x)
        if g < 160:
            return 700.0
        q = LX(g) + x
        d = s.deck
        if d[0][0] - 30 <= q <= d[-1][0] + 30:
            for (a, u), (b, v) in zip(d, d[1:]):
                if q <= b:
                    return u + (v - u) * max(0, (q - a) / (b - a))
            return d[-1][1]
        return 1100.0

    def setup(s):
        size = lambda g: (
            lk(
                [
                    (28, (218,)),
                    (32, (218,)),
                    (36, (50,)),
                    (48, (54,)),
                    (52, (98,)),
                    (64, (104,)),
                    (66.5, (170,)),
                ],
                g,
            )[0]
            if g < 66.5
            else (170.0 if g < 126 else lk([(126, (170,)), (130, (150,))], g)[0])
        )
        xs = lambda g: lk(
            [
                (30, (810,)),
                (32, (830,)),
                (36, (1130,)),
                (48, (1190,)),
                (52, (1090,)),
                (64, (1040,)),
                (66.5, (880,)),
                (76, (900,)),
                (80, (1000,)),
            ],
            g,
        )[0]
        vel = lambda g: (
            300.0 if g < 34 else RM * VN(g) * 1.6 if g < 50 else RL * VN(g) if g < 111.5 or g > 125 else 200.0
        )
        ct = {}
        add = lambda lst: [ct.__setitem__(a, b) for a, b in lst]
        add([(76 + q, y) for q, y, _, _ in PKB])
        add([(76 + q, y) for q, y in ROOFB.items()])
        add(CITY)
        add(STORM)
        add(PIER)
        ct[92] = 690.0
        ct[97] = 690.0
        ct[112] = wire(112, 1051)
        ct[124] = wire(124, 1051)
        ct[126.5] = 700.0
        ct[158.5] = 560
        ct[172.35] = None
        ct[193] = 1080.0
        ct[175] = 566.0
        ct[168] = STORM[-1][1]
        s.ct = ct
        P_ = [
            ("run", 28, 32),
            ("leap", 32, 36, 150),
            ("run", 36, 42),
            ("leap", 42, 44, 62),
            ("run", 44, 48),
            ("leap", 48, 52, 190),
            ("run", 52, 55.5),
            ("leap", 55.5, 57, 96),
            ("run", 57, 60),
            ("leap", 60, 62, 150),
            ("run", 62, 64),
            ("leap", 64, 66.5, 240),
            ("run", 66.5, 69),
            ("leap", 69, 71, 250),
            ("run", 71, 73),
            ("leap", 73, 74.5, 160),
            ("run", 74.5, 80),
            ("leap", 80, 82.5, 300),
            ("run", 82.5, 84),
            ("leap", 84, 85, 70),
            ("leap", 85, 86.5, 150),
            ("leap", 86.5, 87, 26),
            ("leap", 87, 88, 80),
            ("leap", 88, 89, 80),
            ("leap", 89, 90.5, 120),
            ("leap", 90.5, 92, 150),
            ("run", 92, 97),
            ("leap", 97, 98.5, 300),
            ("leap", 98.5, 99, 24),
            ("leap", 99, 100, 84),
            ("leap", 100, 101, 84),
            ("leap", 101, 102.5, 170),
            ("leap", 102.5, 103, 24),
            ("leap", 103, 104, 84),
            ("leap", 104, 105, 84),
            ("leap", 105, 106.5, 170),
            ("leap", 106.5, 107, 24),
            ("leap", 107, 108, 120),
            ("leap", 108, 112, 240),
            ("tip", 112, 124),
            ("leap", 124, 126.5, 100),
            ("run", 126.5, 128),
        ]
        seq = [128] + [g for g, _ in CITY]
        ct[128] = 700.0
        for a, b in zip(seq, seq[1:]):
            P_.append(("leap", a, b, {0.5: 24, 1: 92, 1.5: 190}.get(b - a, 150)))
        P_ += [("leap", 158.5, 160, 170)]
        q = [g for g, _ in STORM]
        P_ += [("leap", a, b, {0.5: 22, 1: 80, 1.5: 160}.get(b - a, 150)) for a, b in zip(q, q[1:])]
        P_ += [
            ("run", 168, 171),
            ("leap", 171, 172.35, 60),
            ("run", 172.35, 174.85),
            ("leap", 174.85, 176, 96),
        ]
        q = [g for g, _ in PIER]
        P_ += [("leap", a, b, 20 + 70 * max(0, (b - a) - 0.5) ** 1.1 * 1.7) for a, b in zip(q, q[1:])]
        P_ += [("leap", 188, 193, 120)]
        del ct[172.35], ct[175]
        ct[126.5] = 700.0
        for g in (80, 82.5, 84, 85):
            ct.pop(g, None)
        P2 = []
        for q in P_:
            if q[0] == "leap" and q[1] >= 78:
                r0 = ct.get(q[1])
                r1 = ct.get(q[2])
                ya = (r0 if r0 is not None else 600) - 78
                yb = (r1 if r1 is not None else 600) - 78
                q = (q[0], q[1], q[2], hopA(ya, min(yb, 900), q[2] - q[1], q[3]) if q[1] != 188 else 120)
            P2.append(q)
        s.path = P2
        s.R = Runner(P2, size, xs, s.ground, vel, ct)

        def fn(f):
            g = G(f)
            return s.R.state(g) if 28 <= g <= 192.4 else None

        s.fn = fn
        s.fx = FX()
        F = s.fx
        for g in np.arange(66.5, 80, 0.5):
            F.burst(g, xs(g), 653, 5, (-60, 120), (40, 190), 5.5, ["e6d9a2", "b7b46a", "8aa552"], 0.5, 500)
        for g in (57, 62):
            F.burst(g, xs(g), 653, 12, (-90, 160), (40, 200), 4.5, ["e6d9a2", "b7b46a", "ffe9a8"], 0.6)
        for g in (69, 71, 73, 74.5, 80, 82.5, 84, 85):
            F.burst(
                g,
                1000,
                s.R.cy(g),
                22,
                (-160, 260),
                (60, 330),
                7,
                ["e6d9a2", "b7b46a", "8aa552", "d9d977"],
                0.75,
            )
        for q, y, _, _ in PKB:
            F.burst(
                76 + q, 1010, y, 42, (-190, 470), (40, 470), 7.5, ["fffaf0", "e6eff5", "cfdfeb"], 1.0, 620, 44
            )
        F.burst(
            92, 1010, 690, 90, (-190, 540), (140, 760), 6.6, ["f4fbf6", "c6e6e4", "8fd0d2"], 1.0, 1100, 44
        )
        F.rings.append((92, 1000, 2.0))
        for i, g in enumerate(np.arange(92.5, 97.1, 0.5)):
            h = hitat(g)
            F.burst(
                g,
                1012,
                690,
                8 + 22 * h,
                (-90, 330),
                (90, 300 + 300 * h),
                4.2 + 2 * h,
                ["f4fbf6", "c6e6e4", "8fd0d2"],
                0.55 + 0.25 * h,
                1100,
            )
            F.rings.append((g, 1012, 0.7 + 0.9 * h))
        for q, y in ROOFB.items():
            F.burst(76 + q, 1000, y, 14, (-190, 260), (40, 210), 7, ["efe6d2", "d9cbb0", "ffffff"], 0.55, 500)
        for g, y in CITY:
            F.burst(
                g,
                1000,
                y,
                16,
                (-160, 300),
                (60, 300),
                4.6,
                ["ffd98a", "ff7ad0", "8ff0ea", "fff4dc"],
                0.6,
                700,
            )
        for g, y in STORM + PIER:
            F.burst(g, 1000, y, 16, (-160, 300), (60, 260), 5, ["c4d6dc", "8aa3b0", "566070"], 0.6, 900)
        for i in range(40):
            g = 158 + i
            k = KICK[int(g * 2)]
            if k > 0.5:
                F.burst(
                    g,
                    1250 + (i * 337) % 600,
                    690,
                    34,
                    (-160, 260),
                    (180, 520 + 240 * k),
                    7,
                    ["e6f2ec", "a9c4c8", "6f94a0"],
                    1.0,
                    900,
                    90,
                )
        s.sc = None

    def scarf(s, f):
        if s.sc is None or f not in s.sc[2]:
            a = max(FR(28), f - 40)
            s.sc = (a, f + 400, sim_scarf(s.fn, a, min(FR(192.4), f + 400)))
        return s.sc[2].get(f)

    def look(s, g):
        # head leads the eye a touch
        def tg(q):
            if q < 14:
                return 2.0
            if q < 27:
                return -3.0
            if q < 28:
                return -2.0
            if q > 191.5:
                return 5.0
            y = s.R.state(max(28, min(192, q)))["hip"][1]
            return max(-9.5, min(4, -9.5 * (585 - y) / 440))

        return sum(tg(g - d) * w for d, w in ((0.05, 0.2), (0.2, 0.3), (0.4, 0.3), (0.65, 0.2)))

    def draw_glass(s, img, g):
        """breath on the window, and what he draws in it"""
        if not 8 < g < 37:
            return
        op = 0.74 * ramp(g, 9, 15.5) * (1 - ramp(g, 29, 36))
        r = 1 + 0.6 * ramp(g, 28, 36)
        X, Y = np.meshgrid(np.arange(480), np.arange(270))
        x = X * 4.0
        y = Y * 4.0
        d = ((x - 840) / (500 * r)) ** 2 + ((y - 480) / (330 * r)) ** 2
        n = getattr(s, "_fn", None)
        if n is None:
            n = s._fn = noise2(480, 270, 5, 7, 4)
        fog = np.clip(1.25 - d + 0.35 * (n - 0.5), 0, 1) ** 0.8 * op
        if g > 28.5:
            h = ramp(g, 28.5, 34)
            fog *= np.clip(((x - 835) / (60 + 760 * h)) ** 2 + ((y - 500) / (60 + 560 * h)) ** 2 - 0.35, 0, 1)
        fog = cv2.resize(cv2.GaussianBlur(fog.astype(np.float32), (0, 0), 2), (W, H))
        l = L()
        pr = lambda a, b: max(0, min(1, (g - a) / (b - a)))
        hd = (912, 318)
        STR = s.strokes()
        tip = None
        for a, b, pts in STR:
            q = pr(a, b)
            if q <= 0:
                continue
            n_ = max(1, int(q * (len(pts) - 1)))
            l.line(pts[: n_ + 1], (1, 1, 1), 19, 1)
            tip = pts[n_]
        m = cv2.GaussianBlur(l.arr()[..., 3], (0, 0), 1.6) * (1 - ramp(g, 29, 31))
        fog *= 1 - 0.93 * m
        lum = np.array((0.80, 0.86, 0.93), np.float32) * (0.62 + 0.38 * ramp(g, 0, 30))
        img[:] = img * (1 - fog[..., None]) + lum * fog[..., None]
        img *= 1 - 0.45 * (m * ramp(g, 16, 18))[..., None]

    def strokes(s):
        if hasattr(s, "_st"):
            return s._st
        c = lambda *p: [
            (p[i][0] + (p[i + 1][0] - p[i][0]) * t / 10, p[i][1] + (p[i + 1][1] - p[i][1]) * t / 10)
            for i in range(len(p) - 1)
            for t in range(10)
        ] + [p[-1]]
        head = [(832 + 28 * math.cos(a), 420 + 31 * math.sin(a)) for a in np.linspace(-1.6, 4.9, 40)]
        c0 = c
        c = lambda *p: c0(*[(832 + (x - 70 - 844) * 0.94, 420 + (y + 70 - 390) * 0.94) for x, y in p])
        s._st = [
            (17, 18, head),
            (18.5, 19, c((908, 356), (888, 448))),
            (19.5, 20, c((902, 382), (950, 404), (986, 366))),
            (20.5, 21, c((902, 382), (858, 404), (822, 440))),
            (21.5, 22, c((888, 448), (950, 470), (990, 526))),
            (22.5, 23, c((888, 448), (836, 482), (770, 470))),
            (23.5, 24.3, [(819 - x, 461 - 10 * math.sin(x / 17.0)) for x in range(0, 112, 4)]),
        ]
        return s._st

    def armpose(s, g):
        if g < 11.6:
            return LOOSE_.copy()
        if g < 27.6:
            st = s.strokes()
            tip, off = st[0][2][0], 0.0
            for i, (a, b, p) in enumerate(st):
                if g < a:
                    if i:
                        q = S((g - st[i - 1][1]) / (a - st[i - 1][1]))
                        e = st[i - 1][2][-1]
                        tip = (e[0] + (p[0][0] - e[0]) * q, e[1] + (p[0][1] - e[1]) * q)
                        off = 34 * math.sin(math.pi * q)
                    break
                if g <= b:
                    tip = p[min(len(p) - 1, int(round((g - a) / (b - a) * (len(p) - 1))))]
                    break
                tip = p[-1]
            if g > 24.3:
                off = 60 * S((g - 24.3) / 1.2)
            q = ramp(g, 11.6, 15.2) * (1 - ramp(g, 24.6, 27.6))
            off += 46 * (1 - S((g - 15.2) / 1.6)) if g < 16.8 else 0
            pt = point_at(tip, off_=off)
            return blend(LOOSE_ if g < 20 else REST_, pt, q)
        if g < 40:
            return REST_.copy()
        amp = (
            0.55 * ramp(g, 40, 46) + 0.45 * ramp(g, 60, 78)
            if g < 112
            else (0.45 + 0.10 * ramp(g, 112, 113) if g < 126 else 1 - 0.35 * ramp(g, 140, 158))
        )
        p = drum(REST_, g, s.R if g > 55 else None, amp)
        if g > 160:
            w = ramp(g, 163, 184) * 0.94 + 0.06 * ramp(g, 187.5, 188.2)
            w *= 1 - ramp(g, 190.3, 192.2)
            base = blend(REST_, LOOSE_, ramp(g, 189, 192))
            p = blend(drum(base, g, s.R if g < 188 else None, 0.65 * (1 - ramp(g, 162, 174))), FIST, w)
            p[1] += 2.2 * math.sin(g * P * 31) * ramp(g, 176, 187) * w * 0.5
        return p

    def poles(s, img, g):
        for k0, k1 in ((-40, 5), (15, 26)):
            a = polex(k0, g) - 90
            b = polex(k1, g) + 90
            if b < 0 or a > W:
                continue
            sv = img[:, : max(0, int(a))].copy() if a > 0 else None
            strip(img, s.pol, Z(g) + POLE0, 238, 1, 1, b)
            if sv is not None:
                img[:, : sv.shape[1]] = sv

    def frame(s, f):
        g = G(f)
        t = f / FPS
        img = np.zeros((H, W, 3), np.float32)
        z = Z(g)
        lx = LX(g)
        st = s.fn(f)
        seed = (f // 3) % 5
        kk = pulse(KICK, g, 0.13)
        sn = pulse(SNARE, g, 0.10)
        # skies
        kA, kC, kD, kE = 1 - ramp(g, 34, 70), ramp(g, 104, 114), ramp(g, 121, 129), ramp(g, 154, 160)
        if kA < 1 and kC < 1:
            strip(img, s.sky["B"], 60 + 6 * (t - 54.3), 0)
        if kA > 0:
            strip(img, s.sky["A"], 40 + 3 * t, 0, kA)
        if kC > 0 and kD < 1:
            strip(img, s.sky["C"], 20 + 5 * (t - 70), 0, kC)
        if kD > 0 and kE < 1:
            strip(img, s.sky["D"], 20 + 4 * (t - 85), 0, kD)
        if kE > 0:
            strip(img, s.sky["E"], 20 + 13 * (t - 110), 0, kE)
        if g > 118:
            hz = np.array(
                lk(
                    [
                        (118, (0.95, 0.62, 0.40)),
                        (127, hx("8a4262")),
                        (154, hx("8a4262")),
                        (160, hx("52656f")),
                    ],
                    g,
                ),
                np.float32,
            )
            w_ = np.clip((np.arange(560, 900) - 575) / 60.0, 0, 1)[:, None, None].astype(np.float32)
            img[560:900] = img[560:900] * (1 - w_) + hz * w_
        fl = 0
        for q in (160, 168, 176, 180, 184, 188):
            if q <= g < q + 1.6:
                d = (g - q) * P
                fl = max(fl, math.exp(-d / 0.13) * (1 if d < 0.09 or d > 0.15 else 0.45))
        if fl > 0.02 and g > 158:
            img[:700] += fl * np.array((0.42, 0.50, 0.62), np.float32)
        zz = z - Z(76)
        day = g < 130
        mount = 1 - ramp(g, 120, 128)
        if mount > 0:
            (
                strip(img, s.far, 20 + RF * zz if zz > -1e9 else 0, 0, mount)
                if 20 + RF * zz >= 0
                else strip(img, s.far, max(0, 20 + RF * zz + 400) - 0, 0, mount)
            )
            m0 = 30 + RM * zz
            strip(img, s.mid0, m0 % s.mid0.shape[1], 0, mount, 1)
        if g < 124:
            img[604:864] = (
                s.seabase[:260]
                if g < 112
                else img[604:864] * (ramp(g, 112, 124)) + s.seabase[:260] * (1 - ramp(g, 112, 124))
            )
            if g > 50:
                for k, (y0, v) in enumerate(s.meta):
                    v = v / 1300.0
                    tw = 0.5 + 0.5 * math.sin(t * 4.4 + k * 1.9)
                    o_ = 0.95 * (1 - ramp(g, 112, 122))
                    strip(img, s.sea[k][0], v * zz + k * 777, int(y0), o_ * (0.35 + 0.65 * tw), 1)
                    strip(img, s.sea[k][1], v * zz + k * 777 + 900, int(y0), o_ * (1 - 0.65 * tw), 1)
        if 120 < g < 161:
            strip(
                img,
                s.cityfar,
                (0.05 * (z - Z(120))) % 3000,
                40 + 260 * (1 - ramp(g, 121, 127)),
                (1 - kE) * ramp(g, 120, 125),
            )
        if g > 156.5:
            strip(
                img,
                s.wave[0],
                0.16 * z + 30 * math.sin(t * 0.9),
                648 + 7 * math.sin(math.pi * g) - 14 * kk,
                ramp(g, 157, 161),
                1,
            )
        # rings under the shore
        if 91.5 < g < 101:
            layer(img, lambda l, ox, oy: s.fx.drawrings(l, g, ox, oy, RL * VN(g)), 130, 620, 1300, 160)
        # land
        if lx - s.x0["A"] < s.land["A"].shape[1]:
            strip(img, s.land["A"], lx - s.x0["A"], 180, ramp(g, 20, 30))
        if 58 < g < 140:
            strip(img, s.land["B"], lx - s.x0["B"], 180)
            if lx + W > CB(98.5) - 300:
                strip(img, s.crowd[int(g * 2) % 2], lx - s.x0["B"], 660 - 3 * kk)
        if 112 < g < 146:
            strip(img, s.land["C"], lx - s.x0["C"], 180)
        if g > 70:
            bx = CB(97.75) - 40 - lx
            if -200 < bx < W + 200:
                sprite(
                    img,
                    s.boat,
                    bx,
                    712 + 3 * math.sin(t * 2.4) - 4 * kk,
                    2.2 * math.sin(t * 1.9) + 2 * kk,
                    130,
                    206,
                    1,
                    ONE,
                    1.12,
                )
        if 118 < g < 166:
            strip(img, s.land["D"], lx - s.x0["D"], 180)
            if g > 124:
                strip(img, s.carR, (0.12 * z) % 2200, 668, 1 - kE, 1, None)
                strip(img, s.carL, (0.62 * z) % 2200, 690, 1 - kE, 1)
        if g > 150:
            strip(img, s.land["E"], lx - s.x0["E"], 180)
        # time of day over everything outside
        tint = lk(
            [
                (0, (0.60, 0.66, 0.92)),
                (30, (0.70, 0.72, 0.94)),
                (50, (0.92, 0.88, 0.94)),
                (74, (1, 1, 1)),
                (103, (1, 1, 1)),
                (112, (1.02, 0.80, 0.70)),
                (122, (0.74, 0.52, 0.58)),
                (128, (0.80, 0.76, 0.95)),
                (150, (0.86, 0.84, 1.0)),
                (162, (0.80, 0.88, 0.95)),
                (191, (0.62, 0.70, 0.78)),
            ],
            g,
        )
        if not (76 < g < 102):
            img *= np.array(tint, np.float32)
        if g > 156.5:
            strip(
                img,
                s.wave[1],
                0.24 * z - 40 * math.sin(t * 0.8),
                702 + 10 * math.sin(math.pi * g + 1) - 20 * kk,
                ramp(g, 157, 161),
                1,
            )
        # mist at dawn
        if g < 60:
            o_ = 0.5 * (1 - ramp(g, 30, 60))
            yy = np.exp(-(((np.arange(H) - 655) / 70.0) ** 2))[:, None, None].astype(np.float32)
            img[:] = img * (1 - o_ * yy) + np.array((0.86, 0.72, 0.72), np.float32) * o_ * yy
        if g < 34:
            strip(img, s.stat[1 if (int(g) % 2 and 4 < g < 20) else 0], 300 + 0.55 * z, 40)
        # the drawing
        if g < 33:
            s.poles(img, g)
        s.draw_glass(img, g)
        # runner
        if st is not None:
            fade = ramp(g, 28, 29.5)
            sc = s.scarf(f)
            vel = RL * VN(g)
            x, y = st["hip"]
            rot = 0
            if 171.05 < g < 172.35:
                rot = 26 * math.sin(math.pi * (g - 171.05) / 1.3)
            if g > 189.2:
                rot = 150 * ramp(g, 189.2, 192.4)
            if 91.2 < g < 98.2:
                l = L(500, 400)
                ox, oy = int(x) - 250, int(y) - 190
                draw_runner(l, st, sc, ox, oy)
                a = l.arr()
                k = np.ones((9, 17), np.float32) / 153
                a = np.dstack([a[..., :3] * a[..., 3:], a[..., 3]])
                a = cv2.filter2D(a, -1, k)
                a[..., :3] /= np.maximum(a[..., 3:], 1e-3)
                a = cv2.resize(a[::-1], (500, 240))
                w_ = np.sin(np.arange(240) * 0.33 + t * 9) * 5
                a = np.stack([np.roll(a[i], int(w_[i]), 0) for i in range(240)])
                d = 690 - (oy + 400)
                lb.patch(
                    img,
                    W,
                    H,
                    np.ascontiguousarray(a.astype(np.float32)),
                    500,
                    240,
                    ox,
                    690 + int(d * 0.6),
                    0.5,
                )
            elif st["gr"] and (50 < g < 85.5 or 98.4 < g < 108.3):
                z_ = st["s"] / 170
                layer(
                    img,
                    lambda l, x0, y0: l.ell(60 * z_, 14 * z_, 40 * z_, 6 * z_, hx("27361f"), 0.30) or 1,
                    x - 64 * z_,
                    st["gr"] - 10 * z_,
                    int(120 * z_),
                    int(28 * z_),
                )
            if 99 < g < 106:
                s.birds(img, g)
            put_runner(img, st, sc, seed, op=fade, rot=rot)
            if g > 56.9:
                layer(
                    img, lambda l, x0, y0: s.fx.draw(l, g, x0, y0, vel), 420, 140, 1200, 720, FXL, 700 + seed
                )
        if 33 <= g < 128:
            s.poles(img, g)
        if 124 < g < 164:
            strip(img, s.lamp, z + POLE0, 150, ramp(g, 125, 129) * (1 - kE), 1)
        if g > 157:
            strip(
                img,
                s.wave[2],
                0.42 * z + 30 * math.sin(t * 1.1),
                758 + 13 * math.sin(math.pi * g + 2) - 26 * kk,
                ramp(g, 158, 162),
                1,
            )
        # trackside
        nt = min(1, ramp(g, 20, 30))
        keep = None
        if g < 130 or g > 156:
            if g < 130:
                o_ = nt * (1 - ramp(g, 126, 129))
            else:
                o_ = ramp(g, 157, 161)
            tn = np.array(tint, np.float32)
            b = img[740:900].copy()
            if 77 < g < 92:
                strip(img, s.shrub, (0.477 * zz) % 3400, 628, 1, 1)
            strip(img, s.near, z, 748, o_, 1)
            if g < 74 or g > 104:
                d = np.abs(img[748:888] - b[8:148]).max(2, keepdims=True) > 1e-4
                img[748:888] = np.where(
                    d,
                    img[748:888] * tn * (1 if g < 150 else np.array((0.30, 0.36, 0.46), np.float32)),
                    img[748:888],
                )
        if 124 < g < 162:
            strip(img, s.rail, z, 772, ramp(g, 125, 129) * (1 - ramp(g, 158, 161)), 1)
        # oncoming train: two beats of flicker, and years go by
        oz = (g - 126.1) * P * 2600
        if 0 < oz + 1900 and 125.3 < g < 129.6:
            strip(img, s.onc, oz - W, 60)
        # rain
        if g > 156:
            s.rain(img, g, f, ramp(g, 157, 164))
        night = ramp(g, 122, 130)
        s.reflect(img, g, night)
        strip(img, s.cab.sheen, 0, 0, 1 - 0.6 * night)
        # carriage light
        xx = np.arange(W)
        prof = np.zeros(W, np.float32)
        for k in range(-40, 30):
            if k <= 5 or 15 <= k < 26:
                c = polex(k, g)
                if -400 < c < W + 400 and g < 128:
                    prof += 0.36 * np.exp(-(((xx - c) / 95.0) ** 2)).astype(np.float32)
        ct = lk(
            [
                (0, (0.50, 0.56, 0.80)),
                (24, (0.66, 0.68, 0.86)),
                (50, (0.88, 0.86, 0.92)),
                (74, (1, 1, 0.98)),
                (84, (1.02, 1.01, 0.98)),
                (88, (1.07, 1.08, 1.09)),
                (94, (1.0, 1.05, 1.10)),
                (100, (1.05, 1.02, 0.98)),
                (108, (1.1, 0.96, 0.84)),
                (116, (0.98, 0.74, 0.64)),
                (124, (0.62, 0.52, 0.62)),
                (130, (0.80, 0.68, 0.62)),
                (156, (0.74, 0.66, 0.66)),
                (164, (0.62, 0.62, 0.66)),
                (191, (0.50, 0.48, 0.50)),
            ],
            g,
        )
        lampk = ramp(g, 120, 128)
        ct = np.array(ct, np.float32)
        if 126.4 < g < 128.6:
            ct = ct * (1 - 0.82 * math.exp(-(((g - 127.5) / 0.42) ** 2)))
        if g > 126:
            ct = ct * (1 + 0.22 * pulse(SNARE, g, 0.22) * (1 - kE))
            ct = ct + fl * np.array((0.35, 0.42, 0.52), np.float32)
        s.cab.interior(img, ct, prof, lampk * 0.75)
        bump = 3.2 * kk * (1 if g > 79 else 0.4) + 1.2 * pulse(SNARE, g, 0.08)
        hop = 9 * kk if g > 79 else 0
        s.items(img, g, ct * (1 + 0.25 * lampk), hop)
        age = 0 if g < 127.6 else 1
        pd = float(np.interp(430, xx, prof))
        ln_ = 2.6 * ramp(g, 13, 16) * (1 - ramp(g, 24.5, 27.5))
        s.cab.passenger(img, g, age, ct, s.look(g), 1 - 0.5 * pd, bump, 1, ln_)
        put_arm(
            img,
            g,
            s.armpose(g),
            AGE[age],
            ct * (1 - 0.35 * pd),
            shoulder(g, 0, ln_, bump),
            light=1.0 - 0.45 * night,
        )
        zc = 1 + 0.030 * ramp(g, 60, 108) - 0.03 * ramp(g, 120, 130) + 0.05 * ramp(g, 160, 190)
        fade = ramp(g, 0, 6)
        return s.cab.finish(
            img,
            f,
            g,
            (zc, 1010, 430),
            fade,
            0.8 + 0.5 * night,
            shake=2.2 * kk * (1 if g > 79 else 0)
            + (2.4 * math.sin(t * 23) * ramp(g, 170, 188) if g > 160 else 0),
            gate=0.8 - 0.12 * night,
        )

    def items(s, img, g, tn, hop):
        c = s.cab
        old = 1 - ramp(g, 127.35, 127.65)
        if old > 0:
            c.item(img, "mug", 1275, 975, tn, old, hop, 0.6 * hop * 0.3)
            c.item(img, "ticket", 1116, 1012, tn, old, hop * 0.35)
            c.item(img, "seeds", 1496, 1012, tn, old * ramp(g, 30, 31), hop * 0.5)
            c.steam(img, g, op=old * (1 - 0.5 * ramp(g, 60, 100)))
        if old < 1:
            n = 1 - old
            c.item(img, "paper", 1140, 1012, tn, n, hop * 0.35)
            c.item(img, "cup", 1330, 985, tn, n, hop, 0.3 * hop)
            c.item(img, "phone", 1490, 1012, tn, n, hop * 0.5)

    def birds(s, img, g):
        if not hasattr(s, "bd"):
            r = np.random.RandomState(3)
            s.bd = [
                (
                    b,
                    960 + r.rand() * 120,
                    555,
                    -60 + r.rand() * 430,
                    -(150 + r.rand() * 230),
                    r.rand() * 6,
                    27 + r.rand() * 11,
                )
                for b in [99.0] * 8 + [102.5] * 6
            ]

        def fn(l, ox, oy):
            n = 0
            for b0, x, y, vx, vy, ph, z in s.bd:
                a = (g - b0) * P
                if 0 < a < 3:
                    bird(
                        l,
                        x - 135 * a + vx * a - ox,
                        y + vy * a - 26 * a * a - oy,
                        z * (1 - 0.12 * a),
                        ph + a * 30,
                        hx("fbf7ee"),
                    )
                    n += 1
            return n

        layer(img, fn, 130, 60, 1660, 560)

    def rain(s, img, g, f, k):
        r = np.random.RandomState(f)
        l = L(960, 450)
        n = int(190 * k)
        for i in range(n):
            x = r.rand() * 1010 - 20
            y = r.rand() * 450
            q = 0.5 + r.rand()
            l.line([(x, y), (x - 15 * q, y + 22 * q)], hx("cfe0e8"), 0.7 + 0.7 * q, 0.25 + 0.3 * r.rand())
        a = cv2.resize(l.arr(), (W, 900))
        lb.patch(img, W, H, np.ascontiguousarray(a), W, 900, 0, 0, 0.8)
        if not hasattr(s, "dr"):
            q = np.random.RandomState(9)
            s.dr = [
                (q.rand() * W, q.rand() * 900, 2 + q.rand() * 4.5, q.rand(), 40 + q.rand() * 220)
                for _ in range(120)
            ]

        def fn(l, ox, oy):
            t = g * P
            for i, (x, y, z, ph, v) in enumerate(s.dr[: int(120 * k)]):
                q = (t * 0.23 + ph) % 1
                X = x - v * q * 1.6
                Y = y + v * q * 0.55
                al = min(1, q * 8) * min(1, (1 - q) * 6)
                l.line([(X, Y), (X + z * 7, Y - z * 2.4)], hx("dbe8ee"), z * 0.5, 0.16 * al)
                l.ell(X, Y, z, z * 0.92, hx("e6f0f4"), 0.42 * al)
                l.ell(X + z * 0.25, Y + z * 0.3, z * 0.6, z * 0.5, hx("26323e"), 0.45 * al)
            return 1

        layer(img, fn, 0, 0, W, 900)

    def reflect(s, img, g, night):
        if night <= 0:
            return
        i = 0 if g < 127.6 else 1
        p, a = s.port[i]
        k = night * (0.17 + 0.10 * ramp(g, 160, 188))
        x0, y0 = 720, 150
        h = min(760, H - y0)
        r = img[y0 : y0 + h, x0 : x0 + 760]
        r *= 1 - 0.35 * k * a[:h, :, None]
        r += p[:h] * k
