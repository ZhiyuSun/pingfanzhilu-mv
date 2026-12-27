"""his right arm: a small 3D skeleton (shoulder-elbow-wrist-hand) seen from behind him, painted flat.
world px, 10 px = 1 cm. X right, Y up from the table, Z toward us. table: Z=-215 is the window ledge."""

from core import *

CP, SP = 0.88, 0.47


def pj(p):
    return np.array([p[0], 985 - p[1] * CP + p[2] * SP])


V = lambda *a: np.array(a, float)
nz = lambda v: v / (np.linalg.norm(v) + 1e-9)
SH = V(588, 170, 262)  # shoulder joint
FW = [92, 96, 90, 79]
LAT = [31, 10, -12, -32]
SEG = [(47, 28, 21), (52, 32, 22), (47, 30, 22), (37, 23, 19)]
RAD = [(11.6, 10.4, 9.2, 7.8), (11.8, 10.6, 9.3, 7.9), (11.2, 10.0, 8.8, 7.5), (9.8, 8.8, 7.8, 6.6)]


# a pose is a flat vector: wrist(3) dir(3) roll | 4x(mcp,pip,dip) | spread | thumb(flex,opp)
def P_(w, d, roll, f, spread=4, th=(20, 35)):
    return np.array(list(w) + list(d) + [roll] + [a for q in f for a in q] + [spread] + list(th), float)


REST = P_(
    (862, 34, -6),
    (0.80, -0.10, -0.60),
    4,
    ((16, 26, 16), (20, 30, 18), (25, 34, 20), (31, 38, 22)),
    5,
    (16, 30),
)
LOOSE = P_(
    (862, 40, -6),
    (0.80, -0.06, -0.60),
    6,
    ((22, 34, 20), (30, 42, 24), (40, 50, 28), (50, 56, 30)),
    3,
    (24, 36),
)
FIST = P_(
    (856, 44, -4),
    (0.80, -0.02, -0.60),
    8,
    ((62, 88, 48), (68, 92, 50), (72, 94, 50), (76, 94, 50)),
    1,
    (46, 52),
)


def frame(p):
    d = nz(p[3:6])
    up = V(0, 1, 0) if abs(d[1]) < 0.92 else V(0, 0.3, 1)
    n = nz(up - d * np.dot(up, d))
    r = math.radians(p[6])
    t = np.cross(n, d)
    n, t = n * math.cos(r) + t * math.sin(r), t * math.cos(r) - n * math.sin(r)
    return d, n, t


def joints(p, sc=1.0):
    w = p[:3]
    d, n, t = frame(p)
    F = []
    for i in range(4):
        o = w + (d * FW[i] + t * LAT[i] + n * (3 - 1.6 * abs(i - 1.2))) * sc
        ab = math.radians((1.4 - i) * p[19])
        D = d * math.cos(ab) + t * math.sin(ab)
        pts = [o]
        a = 0
        for k in range(3):
            a += math.radians(p[7 + 3 * i + k])
            o = o + (D * math.cos(a) - n * math.sin(a)) * SEG[i][k] * sc
            pts.append(o)
        F.append(pts)
    fl, op = math.radians(p[20]), math.radians(p[21])
    o = w + (d * 20 + t * 25 - n * 7) * sc
    dr = nz(d * math.cos(op * 0.9) + t * math.sin(math.radians(46) - op * 0.25) - n * math.sin(op) * 0.55)
    T = [o]
    a = 0
    for L_ in (46, 34, 27):
        o = o + nz(dr * math.cos(a) + (d * 0.5 - t * 0.75 - n * 0.25) * math.sin(a)) * L_ * sc
        T.append(o)
        a += fl
    return F, T


def settle(p, which=(0, 1, 2, 3), sc=1.0, h=8.0):
    """lower the chosen fingers (at the knuckle) until each tip rests on the table"""
    p = p.copy()
    for i in which:
        lo, hi = p[7 + 3 * i] - 34, p[7 + 3 * i] + 62
        for _ in range(14):
            m = (lo + hi) / 2
            p[7 + 3 * i] = m
            y = joints(p, sc)[0][i][3][1]
            if y > h * sc:
                lo = m
            else:
                hi = m
    return p


def tap(p, la, lb__, sc=1.0):
    """resting hand; la, lb = how far index / middle tips are lifted (px)"""
    p = p.copy()
    for i, v in ((0, la), (1, lb__)):
        if v <= 0.3:
            continue
        lo, hi = p[7 + 3 * i] - 70, p[7 + 3 * i] + 5
        p[8 + 3 * i] -= min(9, v * 0.22)
        y0 = None
        for _ in range(14):
            m = (lo + hi) / 2
            p[7 + 3 * i] = m
            y = joints(p, sc)[0][i][3][1]
            if y > (8 + v) * sc:
                lo = m
            else:
                hi = m
    return p


def elbow(w, d, hint, sh=SH, la=290.0, lb_=262.0):
    """two-bone reach. hint = where the elbow would like to be"""
    r = w - sh
    D = np.linalg.norm(r)
    D2 = min(la + lb_ - 2, D)
    u = r / D
    a = (la * la - lb_ * lb_ + D2 * D2) / (2 * D2)
    h = math.sqrt(max(0, la * la - a * a))
    q = hint - sh
    q = q - u * np.dot(q, u)
    return sh + u * a + nz(q) * h


def circ(c, r, n=18):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1)


def hull(cs):
    return [
        tuple(q[0]) for q in cv2.convexHull(np.concatenate([circ(c, r) for c, r in cs]).astype(np.float32))
    ]


def draw_arm(l, ox, oy, pal, p, el=None, sc=1.0, sh=SH, light=1.0):
    O = lambda P3: pj(P3) - np.array([ox, oy])
    F, T = joints(p, sc)
    d, n, t = frame(p)
    w = p[:3]
    if el is None:
        el = elbow(w, d, V(sh[0] + 190, -60, sh[2] + 40), sh)
    J, JD, RM = pal["jac"], pal["jacD"], pal["rim"]
    sk = mix(pal["skin"], hx("f0b88c"), 0.42)
    sd = mix(pal["skin"], JD, 0.34)
    lt = mix(sk, RM, 0.42)
    ln = mix(pal["skin"], JD, 0.62)
    a, b, c = O(sh), O(el), O(w)
    fd = nz(w - el)
    cuff = O(w - fd * 16 * sc)
    k = lambda P3: 1 + 0.00055 * P3[2]  # a touch of perspective
    ra, rb, rc = 60 * sc, 43 * sc, 29 * sc

    # the sleeve: upper arm, elbow, forearm as one piece of cloth
    def limb(q0, q1, r0, r1, h0, h1, hs=0.0):
        H_ = hull([(q0, r0), (q1, r1)])
        l.poly(H_, J)
        c_ = l.c
        m = np.array([-(q1 - q0)[1], (q1 - q0)[0]]) / (np.linalg.norm(q1 - q0) + 1e-6)
        m = m if m[1] * 1.0 + m[0] * 0.55 > 0 else -m  # m = the shaded side (down and right)
        c_.save()
        c_.move_to(*H_[0])
        [c_.line_to(*q) for q in H_[1:]]
        c_.close_path()
        c_.clip()
        qs = q0 + (q1 - q0) * hs
        l.poly(hull([(qs + m * r0 * 1.10, r0 * 0.72), (q1 + m * r1 * 1.02, r1 * 0.80)]), mix(J, JD, 0.50))
        l.poly(
            hull([(qs + (q1 - q0) * 0.12 + m * r0 * 1.55, r0 * 0.72), (q1 + m * r1 * 1.45, r1 * 0.80)]),
            mix(J, JD, 0.92),
        )
        c_.restore()
        e0 = q0 + (q1 - q0) * h0 - m * (r0 + (r1 - r0) * h0 - 2.6)
        e1 = q0 + (q1 - q0) * h1 - m * (r0 + (r1 - r0) * h1 - 2.6)
        l.line([tuple(e0), tuple(e1)], RM, 4 * sc, 0.74 * light)

    limb(a, b, ra, rb, 0.10, 0.74, 0.34)
    limb(b, cuff, rb, rc, 0.20, 0.93)
    u = (cuff - b) / (np.linalg.norm(cuff - b) + 1e-6)
    v = (b - a) / (np.linalg.norm(b - a) + 1e-6)
    m = np.array([-u[1], u[0]])
    inner = 1 if np.dot(m, -v) > 0 else -1
    for i, (q, L_) in enumerate(((6, 30), (24, 24), (44, 17))):
        e = b + u * q * sc + m * inner * (rb - 4 * sc - i * 2 * sc)
        l.curve(
            [
                tuple(e),
                tuple(e - m * inner * L_ * 0.55 * sc + u * 5 * sc),
                tuple(e - m * inner * L_ * sc + u * 3 * sc),
            ],
            mix(J, JD, 0.95),
            0.6,
            close=False,
            lw=3.6 * sc,
        )
    if "shirt" in pal:
        l.poly(hull([(O(w - fd * 12 * sc), 24 * sc), (O(w + d * 3 * sc), 21 * sc)]), pal["shirt"])
    hem = hull([(O(w - fd * 30 * sc), 30.5 * sc), (cuff, 30 * sc)])
    # hand, painted back to front
    wr = [(O(w - d * 4 * sc), 18.5 * sc), (O(w + d * 14 * sc + t * 6 * sc), 19 * sc)]
    parts = []
    for i in range(4):
        q = F[i]
        z = np.mean([x[2] for x in q])
        parts.append((z, i))
    pz = np.mean([x[2] for x in T])
    parts.append((pz, 9))
    parts.sort(key=lambda x: x[0])
    palmz = (w + d * 50 * sc)[2]

    def finger(i):
        q = [O(x) for x in F[i]]
        r = [x * sc for x in RAD[i]]
        dn = np.array([1.2, 2.2]) * sc
        for j in range(3):
            l.poly(hull([(q[j] + dn * 0.8, r[j] + 0.9), (q[j + 1] + dn * 0.8, r[j + 1] + 0.9)]), ln)
        for j in range(3):
            l.poly(hull([(q[j], r[j]), (q[j + 1], r[j + 1])]), mix(sk, sd, 0.10 + 0.10 * (i == 3)))
        for j in range(3):
            m = (q[j] + q[j + 1]) / 2
            l.line(
                [
                    tuple(q[j] + np.array([-0.5, -0.42 * r[j]])),
                    tuple(q[j + 1] + np.array([-0.5, -0.42 * r[j + 1]])),
                ],
                lt,
                r[j] * 0.55,
                0.55 * light,
            )
        l.curve(
            [
                tuple(q[1] + np.array([-4 * sc, -r[1] * 0.55])),
                tuple(q[1] + np.array([1 * sc, -r[1] * 0.8])),
                tuple(q[1] + np.array([5 * sc, -r[1] * 0.35])),
            ],
            ln,
            0.35,
            close=False,
            lw=2 * sc,
        )
        dd = q[3] - q[2]
        dd = dd / (np.linalg.norm(dd) + 1e-6)
        nv = F[i][3] - F[i][2]
        nn = nz(np.cross(np.cross(nv, n), nv))
        if nn[1] * SP + nn[2] * CP > 0.12:
            c_ = q[3] + dd * r[3] * 0.05 + np.array([nn[0], -nn[1] * CP + nn[2] * SP]) * r[3] * 0.52
            l.ell(
                c_[0],
                c_[1],
                r[3] * 0.72,
                r[3] * 0.55,
                mix(sk, hx("ffe9da"), 0.62),
                0.95,
                rot=math.atan2(dd[1], dd[0]),
            )

    def thumb():
        q = [O(x) for x in T]
        r = [x * sc for x in (17, 13, 11, 8.6)]
        dn = np.array([1.2, 2.2]) * sc
        for j in range(3):
            l.poly(hull([(q[j] + dn, r[j] + 1.4), (q[j + 1] + dn, r[j + 1] + 1.4)]), ln)
        for j in range(3):
            l.poly(hull([(q[j], r[j]), (q[j + 1], r[j + 1])]), mix(sk, sd, 0.12))
        l.line(
            [tuple(q[1] + np.array([0, -0.4 * r[1]])), tuple(q[3] + np.array([0, -0.4 * r[3]]))],
            lt,
            r[2] * 0.5,
            0.5 * light,
        )

    def palm():
        cs = (
            wr
            + [(O(F[i][0]), RAD[i][0] * 1.12 * sc) for i in range(4)]
            + [(O(w + (d * 30 + t * 22) * sc), 17 * sc), (O(w + (d * 34 - t * 24) * sc), 15 * sc)]
        )
        l.poly([(x + 1.2 * sc, y + 2.4 * sc) for x, y in hull([(c_, r_ + 0.6) for c_, r_ in cs])], ln)
        l.poly(hull(cs), sk)
        lo = O(w + (d * 40 - t * 26 - n * 4) * sc)
        l.poly(
            hull(
                [
                    (lo, 12 * sc),
                    (O(F[3][0]) + np.array([0, 3 * sc]), 8 * sc),
                    (O(w + (d * 6 - t * 12) * sc), 10 * sc),
                ]
            ),
            mix(sk, sd, 0.55),
            0.7,
        )
        for i in range(4):
            k0 = O(F[i][0])
            l.ell(k0[0] - 1 * sc, k0[1] - 3.4 * sc, 7.4 * sc, 5.0 * sc, lt, 0.62 * light)
            k1 = O(w + (d * 30 + t * LAT[i] * 0.55) * sc)
            l.line(
                [tuple(k0 + (k1 - k0) * 0.18), tuple(k0 + (k1 - k0) * 0.72)], mix(sk, sd, 0.7), 2.0 * sc, 0.30
            )
        for i in range(3):
            m = (O(F[i][0]) + O(F[i + 1][0])) / 2
            l.ell(m[0] + 2 * sc, m[1] + 1 * sc, 3.2 * sc, 4.6 * sc, ln, 0.42)

    drawn = False
    curl = lambda i: p[7 + 3 * i] > 48
    for z, i in parts:  # fingers folded under the hand go before the back of it
        if i != 9 and curl(i) and n[1] * SP + n[2] * CP > 0:
            finger(i)
    if T[2][2] < palmz or p[21] > 40:
        thumb()
        td = True
    else:
        td = False
    palm()
    for z, i in parts:
        if i == 9:
            if not td:
                thumb()
        elif not curl(i):
            finger(i)
    l.poly(hem, mix(J, RM, 0.10))
    h2 = hull(
        [(cuff + np.array([1, 5 * sc]), 25 * sc), (O(w - fd * 30 * sc) + np.array([1, 5 * sc]), 26 * sc)]
    )
    l.poly(h2, mix(J, JD, 0.25), 0.6)
    return 1


def shadow(l, ox, oy, p, sc=1.0, el=None, sh=SH):
    F, T = joints(p, sc)
    w = p[:3]
    pts = [w] + [q for f in F for q in f] + T[1:]
    fl = lambda q: (
        pj(V(q[0] + 0.10 * q[1], 0, q[2] + 0.12 * q[1])) - np.array([ox, oy]),
        (9 + 0.05 * max(0, q[1])) * sc,
    )
    a = 1 / (1 + max(0, min(q[1] for q in pts)) / 60.0)
    for f in F:
        l.poly(hull([fl(f[k]) for k in range(1, 4)]), hx("2e1c0e"), 0.30 * a)
    l.poly(hull([fl(w)] + [fl(f[0]) for f in F]), hx("2e1c0e"), 0.30 * a)
    if el is not None:
        l.poly(hull([(fl(el)[0] + np.array([4, 10]), 40 * sc), (fl(w)[0], 24 * sc)]), hx("2e1c0e"), 0.34 * a)
    return 1


def point_at(tip, sc=1.0, curl=0.0, dirn=(0.66, 0.36, -0.66), roll=30, off_=0.0):
    """index finger touching the glass at a screen point"""
    Z_ = -213.0 + off_
    Y_ = (985 + Z_ * SP - tip[1]) / CP
    t3 = V(tip[0], Y_, Z_)
    p = P_((0, 0, 0), dirn, roll, ((4 + curl, 16, 10), (46, 70, 38), (56, 78, 42), (64, 80, 42)), 3, (12, 8))
    off = joints(p, sc)[0][0][3]
    p[:3] = t3 - off
    return p


REST_ = settle(REST)
LOOSE_ = settle(LOOSE)


def blend(a, b, w):
    return a + (b - a) * w


def drum(base, g, R=None, amp=1.0, path=None):
    """index and middle keep time: alternate on the beat while he runs, lift together while he is in the air, land when he lands"""
    st = None
    seg = None
    if R is not None and R.a <= g <= R.c:
        seg = [q for q in R.path if q[1] <= g + 1e-9][-1]
    p = base.copy()
    la = lb_ = 0.0
    if seg is not None and seg[0] == "leap":
        a, c = seg[1], seg[2]
        T = c - a
        D = min(0.22, 0.3 * T)
        u = (g - a - D) / (T - D)
        if u > 0:
            A = min(44, 12 + 15 * T) * amp
            v = math.sin(math.pi * min(1, u**1.35)) ** 0.75
            la = A * v
            lb_ = A * 0.82 * math.sin(math.pi * min(1, max(0, u * 1.04 - 0.04) ** 1.35)) ** 0.75
            p[1] += min(11, 3 + 4 * T) * v * amp
    else:
        for i in (0, 1):
            q = ((g - i) / 2.0) % 1.0
            v = (
                0 if q < 0.55 else math.sin(math.pi * ((q - 0.55) / 0.45) ** 1.5) ** 0.9
            )  # rests, lifts late, comes down on the beat
            k = (20 if i == 0 else 17) * amp * v
            if i == 0:
                la = k
            else:
                lb_ = k
    pr = math.exp(-((g % 1) * P) / 0.07) * amp
    p[1] -= 1.6 * pr
    return tap(p, la, lb_)


def shoulder(g, look=0, lean=0, bump=0, base=(300, 1080)):
    """the shoulder rides on the breathing body"""
    t = g * P
    br = 1.4 * math.sin(t * 1.7)
    a = math.radians(0.25 * math.sin(t * 1.1) + lean * 0.4)
    s_ = pj(SH)
    dx, dy = s_[0] - base[0], s_[1] - base[1]
    x = base[0] + dx * math.cos(a) - dy * math.sin(a)
    y = base[1] - br * 0.5 + bump + dx * math.sin(a) + dy * math.cos(a)
    return V(SH[0] + x - s_[0] + 5 * lean, SH[1] - (y - s_[1]) / CP + 4 * lean, SH[2] - 20 * lean)


def put_arm(img, g, p, pal, ct, sh=SH, sc=1.0, hint=None, light=1.0, op=1.0):
    d, n, t = frame(p)
    el = elbow(
        p[:3], d, V(sh[0] + 190 * sc, -60, sh[2] + 40 * sc) if hint is None else hint, sh, 290 * sc, 262 * sc
    )
    low = p[1] < 150
    if low:
        layer(
            img,
            lambda l, x, y: shadow(l, x, y, p, sc, el, sh),
            500,
            800,
            700,
            280,
            None,
            0,
            op * (1 - S((p[1] - 60) / 90.0)),
            4,
        )
    x0, y0, w, h = (470, 780, 700, 300) if low else (470, 230, 700, 850)
    l = L(w, h)
    draw_arm(l, x0, y0, pal, p, el, sc, sh, light)
    a = paint(l.arr(), PLV, jit=0.03, seed=5, thr=0.03)
    a[..., :3] *= np.asarray(ct, np.float32)
    lb.patch(img, W, H, np.ascontiguousarray(a), w, h, x0, y0, op)
