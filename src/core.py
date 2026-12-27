"""Beat grid, compositor bindings, the runner, particles, the passenger and the carriage."""

from painting import *
import ctypes as ct

P = 60 / 84.0
OFF = 0.051
FPS = 30
NF = 9058
G = lambda f: (f / FPS - OFF) / P  # frame -> beat
FR = lambda g: int(round((OFF + g * P) * FPS))
_a = np.load("audio.npz")
KICK, SNARE = _a["kick"], _a["snare"]


def pulse(arr, g, dec=0.16, thr=0.3):
    """decaying envelope of the latest hits (seconds)"""
    v = 0
    h = int(math.floor(g * 2 + 1e-6))
    for i in range(max(0, h - 3), h + 1):
        if i < len(arr) and arr[i] > thr:
            v = max(v, arr[i] * math.exp(-(g - i / 2) * P / dec))
    return v


S = lambda q: max(0, min(1, q)) ** 2 * (3 - 2 * max(0, min(1, q)))


def ramp(g, a, b):
    return S((g - a) / (b - a))


def lk(keys, u):
    if u <= keys[0][0]:
        return keys[0][1]
    for (a, p), (b, q) in zip(keys, keys[1:]):
        if u <= b:
            t = S((u - a) / (b - a))
            return tuple(x + (y - x) * t for x, y in zip(p, q))
    return keys[-1][1]


# ---- how far the train has gone (near-track pixels). one pole spacing = 1857 px
PER = 1857.0
_sl = [
    (0, 0),
    (7, 0),
    (24, 0.25),
    (72, 0.25),
    (76, 0.5),
    (107, 0.5),
    (113, 0.25),
    (125, 0.25),
    (130, 0.5),
    (191, 0.5),
    (194, 1.0),
    (252, 1.0),
    (257, 0.5),
    (284, 0.5),
    (290, 0.25),
    (344, 0.25),
    (350, 0.5),
    (376, 0.5),
    (383, 0.0),
    (391, 0),
    (408, 0.16),
    (430, 0.2),
]
_g = np.arange(0, 430, 0.02)
_v = np.interp(_g, [a for a, _ in _sl], [b for _, b in _sl]) * PER
_z = np.concatenate([[0], np.cumsum((_v[1:] + _v[:-1]) * 0.5 * 0.02)])
Z = lambda g: float(np.interp(g, _g, _z))
VN = lambda g: float(np.interp(g, _g, _v)) / P  # px, px/s
RL = 300 / 1300.0
RM = 52 / 1300.0
RF = 20 / 1300.0
# ---- compositor
lb = ct.CDLL("./libcomp.so")
f32 = np.ctypeslib.ndpointer(np.float32, flags="C")
u8 = np.ctypeslib.ndpointer(np.uint8, flags="C")
i8 = np.ctypeslib.ndpointer(np.int8, flags="C")
I, F_ = ct.c_int, ct.c_float
lb.strip.argtypes = [f32, I, I, u8, I, I, F_, I, F_, I]
lb.sprite.argtypes = [f32, I, I, u8, I, I, f32, F_, f32, I, I, I, I]
lb.patch.argtypes = [f32, I, I, f32, I, I, I, I, F_]
lb.interior.argtypes = [f32, I, I, u8, f32, f32, f32, f32, f32]
lb.finish.argtypes = [f32, f32, f32, i8, I, I, I, F_, F_, u8, I, I]


def pre(a):
    a = np.clip(a, 0, 1)
    o = np.empty(a.shape, np.uint8)
    o[..., :3] = a[..., :3] * a[..., 3:4] * 255 + 0.5
    o[..., 3] = a[..., 3] * 255 + 0.5
    return o


def ld(n):
    return np.ascontiguousarray(np.load(f"s_{n}.npy"))


def strip(img, s, xoff, y, op=1.0, wrap=0, xmax=None):
    if op <= 0.004:
        return
    if not wrap and (xoff > s.shape[1] or xoff < -W):
        return
    keep = None
    if xmax is not None:
        xm = int(xmax)
        if xm <= 0:
            return
        if xm < W:
            ya, yb = max(0, int(y)), min(H, int(y) + s.shape[0])
            keep = (slice(ya, yb), slice(xm, W))
            sv = img[keep].copy()
    lb.strip(img, W, H, s, s.shape[1], s.shape[0], xoff, int(round(y)), op, wrap)
    if keep:
        img[keep] = sv


ONE = np.ones(3, np.float32)


def sprite(img, s, x, y, rot=0, cx=0, cy=0, op=1, tint=ONE, sc=1, flip=False):
    if op <= 0.004:
        return
    a = math.radians(rot)
    ca, sa = math.cos(a) / sc, math.sin(a) / sc
    m = np.array([ca, sa, cx - ca * x - sa * y, -sa, ca, cy + (sa * x - ca * y)], np.float32)
    h, w = s.shape[:2]
    if flip:
        m[:3] = [-ca, -sa, cx + ca * x + sa * y]
    R = math.hypot(max(cx, w - cx), max(cy, h - cy)) * sc
    lb.sprite(
        img,
        W,
        H,
        s,
        w,
        h,
        m,
        op,
        np.asarray(tint, np.float32),
        int(x - R) - 1,
        int(y - R) - 1,
        int(x + R) + 2,
        int(y + R) + 2,
    )


def layer(img, fn, x0, y0, w, h, lv=None, sd=1, op=1, blur=0, thr=0.03):
    x0, y0 = int(x0), int(y0)
    l = L(w, h)
    if fn(l, x0, y0) == 0:
        return
    a = l.arr()
    if a[..., 3].max() <= 0:
        return
    p = paint(a, lv, jit=0.03, seed=sd, thr=thr) if lv else a
    if blur:
        q = p.copy()
        q[..., :3] *= q[..., 3:]
        q = cv2.GaussianBlur(q, (0, 0), blur)
        q[..., :3] /= np.maximum(q[..., 3:], 1e-4)
        p = q
    lb.patch(img, W, H, np.ascontiguousarray(p), w, h, x0, y0, op)


def periodic(a, ov):
    per = a.shape[1] - ov
    o = a[:, :per].copy()
    t = np.linspace(0, 1, ov, dtype=np.float32)[None, :, None]
    t = t * t * (3 - 2 * t)
    A = a[:, :ov].copy()
    B_ = a[:, per : per + ov]
    pa, pb = A.copy(), B_.copy()
    pa[..., :3] *= pa[..., 3:4]
    pb[..., :3] *= pb[..., 3:4]
    m = pa * t + pb * (1 - t)
    m[..., :3] /= np.maximum(m[..., 3:4], 1e-4)
    o[:, :ov] = m
    return o


def cap(l, p, q, r0, r1, col, al=1):
    a = math.atan2(q[1] - p[1], q[0] - p[0])
    n = (-math.sin(a), math.cos(a))
    l.poly(
        [
            (p[0] + n[0] * r0, p[1] + n[1] * r0),
            (q[0] + n[0] * r1, q[1] + n[1] * r1),
            (q[0] - n[0] * r1, q[1] - n[1] * r1),
            (p[0] - n[0] * r0, p[1] - n[1] * r0),
        ],
        col,
        al,
    )
    l.ell(p[0], p[1], r0, r0, col, al)
    l.ell(q[0], q[1], r1, r1, col, al)


def ik(h, f, l1, l2, bend=1):
    dx, dy = f[0] - h[0], f[1] - h[1]
    d = max(1e-3, min(l1 + l2 - 1e-3, math.hypot(dx, dy)))
    a = math.atan2(dy, dx)
    k = math.acos(max(-1, min(1, (l1 * l1 + d * d - l2 * l2) / (2 * l1 * d))))
    an = a - bend * k
    return (h[0] + math.cos(an) * l1, h[1] + math.sin(an) * l1), (
        h[0] + math.cos(a) * d,
        h[1] + math.sin(a) * d,
    )


# ---- the runner
L2 = lambda p, q, w: tuple(m + (n - m) * w for m, n in zip(p, q))


def hitat(g):
    i = int(round(g * 2))
    return max(KICK[i] if i < len(KICK) else 0, 0.8 * SNARE[i] if i < len(SNARE) else 0)


class Runner:
    """path: ('run'|'jog'|'walk'|'tip',a,c) and ('leap',a,c,A) in beats, contiguous. size(g), xs(g), ground(g,x), vel(g) px/s of the ground past him"""

    def __init__(s, path, size, xs, ground, vel, contact=None):
        s.path = []
        foot = 0
        s.size, s.xs, s.ground, s.vel = size, xs, ground, vel
        s.contact = contact or {}
        for q in path:
            k, a, c = q[:3]
            if k == "leap":
                s.path.append((k, a, c, q[3], foot))
                foot = 1 - foot
            else:
                st = 1.0 if k in ("walk", "tip") else 0.5
                s.path.append((k, a, c, st, foot))
                foot ^= int(round((c - a) / st)) & 1
        s.a, s.c = s.path[0][1], s.path[-1][2]

    def cy(s, g):
        return s.contact[g] if g in s.contact else s.ground(g, s.xs(g))

    def gait(s, g, seg):
        k, a, c, st, f0 = seg
        z = s.size(g)
        x = s.xs(g)
        v = s.vel(g) + (s.xs(g + 0.05) - s.xs(g - 0.05)) / (0.1 * P)
        T = 2 * st * P
        phi = ((g - a) / (2 * st) + 0.5 * f0) % 1
        sty = dict(
            run=(0.36, 0.235, 0.045, 13, 1.0),
            jog=(0.42, 0.15, 0.035, 8, 0.75),
            walk=(0.60, 0.075, 0.018, 3, 0.42),
            tip=(0.60, 0.12, 0.02, 2, 0.3),
        )[k]
        ds, lf, bo, lean, ar = sty
        a_ = min(v * T * ds / 2, 0.30 * z)
        hb = 0.5 + 0.5 * hitat(math.floor(g * 2 + 1e-6) / 2)
        beat = math.cos(2 * math.pi * g)
        hy = (
            s.ground(g, x)
            - z * (0.446 if ds < 0.5 else 0.452)
            - z * bo * math.cos(4 * math.pi * (phi - (0.43 if ds < 0.5 else 0.30)))
            + (z * 0.022 * beat if ds < 0.5 else 0)
        )
        feet = []
        for i in (0, 1):
            p = (phi + 0.5 * i) % 1
            if p < ds:
                fx = a_ * (1 - 2 * p / ds)
                fy = s.ground(g, x + fx)
                ta = 0
            else:
                q = (p - ds) / (1 - ds)
                fx = (
                    -a_
                    + 2 * a_ * q
                    - a_ * 0.30 * math.sin(math.pi * 2 * q)
                    + a_ * 0.12 * math.sin(math.pi * q)
                )
                fy = s.ground(g, x + fx) - z * (
                    lf * math.sin(math.pi * min(1, q * 1.25)) ** 1.2 * (q < 0.8)
                    + lf * 0.2 * math.sin(math.pi * q)
                )
                ta = (
                    60 * lf / 0.235 * math.sin(math.pi * min(1, q * 1.3))
                    if q < 0.77
                    else -12 * math.sin(math.pi * (q - 0.77) / 0.23)
                )
            feet.append((x + fx, fy, ta))
        sw = math.sin(2 * math.pi * (phi - 0.07))
        arms = [(-48 * ar * sw + 4, 78 if ar > 0.5 else 24), (48 * ar * sw + 4, 78 if ar > 0.5 else 24)]
        if k == "tip":
            w = 12 * math.sin(g * 2.2) + 6 * math.sin(g * 5.1)
            arms = [(-96 + w, -8), (96 + w, 8)]
            lean = 2 + 3 * math.sin(g * 1.7)
        return dict(g=g, s=z, hip=(x, hy), feet=feet, arms=arms, lean=lean, gr=s.ground(g, x), air=0, a=a_)

    def state(s, g):
        g = max(s.a, min(s.c, g))
        j = 0
        for i, q in enumerate(s.path):
            if q[1] <= g + 1e-9:
                j = i
        seg = s.path[j]
        if seg[0] != "leap":
            return s.gait(g, seg)
        _, a, c, A, pl = seg
        ldg = 1 - pl
        z = s.size(g)
        x = s.xs(g)
        prev = s.path[j - 1] if j else None
        nxt = s.path[j + 1] if j + 1 < len(s.path) else None
        t, T = (g - a) * P, (c - a) * P
        TOE = min(0.09 * s.vel(g), 0.2 * z)
        fr = prev is not None and prev[0] != "leap"
        to = nxt is not None and nxt[0] != "leap"
        short = T < 0.5
        D = 0.12 if short else (0.20 if fr else 0.19)
        ca, cb = s.cy(a), s.cy(c)
        ya, yb = ca - z * 0.468, cb - z * 0.46
        F0 = dict(free=(0.14, 0.17, 20), armL=(-50, 70), armP=(74, 65))
        G1 = dict(free=(-0.34, 0.16, 30), armL=(-10, 60), armP=(60, 60), px=TOE / z, lean=14)
        F1 = G1
        if to:
            R = s.gait(c, nxt)
            h = R["hip"]
            yb = h[1]
            f = R["feet"][pl]
            q = R["feet"][ldg]
            F1 = dict(
                free=((f[0] - h[0]) / z, (f[1] - h[1]) / z, f[2]),
                armL=R["arms"][ldg],
                armP=R["arms"][pl],
                px=(q[0] - h[0]) / z,
                lean=R["lean"],
            )
        if t < D:  # impact, sink, drive
            q = t / D
            w = S(q)
            if fr:
                R = s.gait(a, prev)
                h0 = R["hip"][1]
                f = R["feet"][ldg]
                f0 = ((f[0] - x) / z, (f[1] - h0) / z, f[2])
                aL, aP, le, st = R["arms"][ldg], R["arms"][pl], R["lean"], R["feet"][pl][0] - R["hip"][0]
            else:
                h0 = ca - z * 0.46
                f0 = G1["free"]
                aL, aP, le, st = G1["armP"], G1["armL"], 14, TOE
            sink = z * (0.085 if short else 0.15) * math.sin(math.pi * min(1, q) ** 0.62)
            hy = h0 + (ya - h0) * w + sink
            e = L2(f0, F0["free"], w)
            feet = [None, None]
            feet[pl] = (x + st - (st + TOE) * q, ca, 38 * S(q * 1.8 - 0.8))
            feet[ldg] = (
                x + e[0] * z,
                min(hy + (e[1] + 0.03 * math.sin(math.pi * q)) * z, ca - 0.02 * z),
                e[2],
            )
            arms = [None, None]
            arms[ldg] = L2(aL, F0["armL"], w)
            arms[pl] = L2(aP, F0["armP"], w)
            return dict(
                g=g,
                s=z,
                hip=(x, hy),
                feet=feet,
                arms=arms,
                lean=le + (16 - le) * w + 10 * math.sin(math.pi * q),
                gr=ca,
                air=0,
            )
        u = (t - D) / (T - D)
        big = T > 1.0
        pw = 2.5 if big else 2.1
        hy = ya + (yb - ya) * (u if yb < ya else u**1.5) - A * (1 - abs(2 * u - 1) ** pw)
        e1 = (F1["px"], (cb - yb) / z)
        T0 = (-TOE / z, 0.468)
        if big:
            lead = lk(
                [(0, F0["free"][:2]), (0.2, (0.34, 0.11)), (0.5, (0.43, 0.12)), (0.8, (0.33, 0.30)), (1, e1)],
                u,
            )
            trail = lk(
                [
                    (0, T0),
                    (0.2, (-0.40, 0.24)),
                    (0.5, (-0.45, 0.07)),
                    (0.8, (-0.40, 0.12)),
                    (1, F1["free"][:2]),
                ],
                u,
            )
        else:
            lead = lk([(0, F0["free"][:2]), (0.4, (0.29, 0.18)), (1, e1)], u)
            trail = lk([(0, T0), (0.45, (-0.35, 0.16)), (1, F1["free"][:2])], u)
        feet = [None, None]
        feet[ldg] = (x + lead[0] * z, hy + lead[1] * z, lk([(0, (20,)), (0.5, (-14,)), (1, (0,))], u)[0])
        feet[pl] = (
            x + trail[0] * z,
            hy + trail[1] * z,
            lk([(0, (38,)), (0.4, (70,)), (1, (F1["free"][2],))], u)[0],
        )
        m = 1 if big else 0.6
        arms = [None, None]
        arms[ldg] = lk(
            [(0, F0["armL"]), (0.3, (-60 - 34 * m, 36)), (0.65, (-60 - 42 * m, 30)), (1, F1["armL"])], u
        )
        arms[pl] = lk(
            [
                (0, F0["armP"]),
                (0.3, (74 + 58 * m, 20 + 20 * (1 - m))),
                (0.65, (72 + 48 * m, 28)),
                (1, F1["armP"]),
            ],
            u,
        )
        return dict(
            g=g,
            s=z,
            hip=(x, hy),
            feet=feet,
            arms=arms,
            lean=lk([(0, (14,)), (0.35, (5,)), (0.72, (20,)), (1, (F1["lean"],))], u)[0],
            gr=None,
            air=1,
            u=u,
            big=big,
        )


def neck_of(st):
    a = math.radians(st["lean"])
    h = st["hip"]
    return (h[0] + math.sin(a) * 0.30 * st["s"], h[1] - math.cos(a) * 0.30 * st["s"])


def sim_scarf(fn, f0, f1, wind=7200, N=10):
    """fn(frame)->state or None. returns {frame: pts}"""
    out = {}
    X = None
    r = np.random.RandomState(1)
    sub = 4
    dt = 1 / FPS / sub
    i = np.arange(N)
    for f in range(f0 - 14, f1):
        for k in range(sub):
            st = fn(max(f0, f + k / sub))
            if st is None:
                X = None
                break
            q = neck_of(st)
            z = st["s"]
            seg = 0.068 * z
            c = z / 170.0
            if X is None:
                X = np.array([[q[0] - j * seg, q[1]] for j in range(N)], float)
                prev = X.copy()
            tt = (f + k / sub) / FPS * 7
            Fc = np.zeros_like(X)
            Fc[:, 0] = -wind - 900 * np.sin(tt * 1.3 + i * 0.7)
            Fc[:, 1] = (
                500 + 2600 * np.sin(tt * 2.1 - i * 0.95) * (i / N) ** 0.6 + 500 * np.sin(tt * 3.7 - i * 1.7)
            )
            nx = X + (X - prev) * 0.90 + Fc * c * dt * dt
            prev = X
            X = nx
            X[0] = q
            for _ in range(8):
                d = X[1:] - X[:-1]
                n_ = np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
                e = d * (1 - seg / n_) * 0.5
                X[1:] -= e
                X[:-1] += e
                X[0] = q
        if f >= f0 and X is not None:
            out[f] = X.copy()
    return out


RCOL = dict(m=hx("dc3a2b"), d=hx("9e2420"), l=hx("f0644a"), s=hx("26396a"), sl=hx("5d74a8"))


def rcol(m, s=None):
    m = hx(m)
    return dict(
        m=m,
        d=mix(m, hx("1c1420"), 0.38),
        l=mix(m, hx("fff0d0"), 0.28),
        s=hx(s) if s else None,
        sl=mix(hx(s), hx("ffffff"), 0.3) if s else None,
    )


YCOL = rcol("f2b01e")


def draw_runner(l, st, scarf, ox, oy, C_=RCOL, rot=0, adult=False):
    s = st["s"]
    c = l.c
    c.save()
    if rot:
        hx_, hy_ = st["hip"][0] - ox, st["hip"][1] - oy - 0.1 * s
        c.translate(hx_, hy_)
        c.rotate(math.radians(rot))
        c.translate(-hx_, -hy_)
    O = lambda p: (p[0] - ox, p[1] - oy)
    hip = O(st["hip"])
    a = math.radians(st["lean"])
    up = (math.sin(a), -math.cos(a))
    at = lambda r: (hip[0] + up[0] * r * s, hip[1] + up[1] * r * s)
    neck = at(0.30)
    head = (at(0.42)[0] + 0.012 * s, at(0.42)[1])
    R, D, Lt = C_["m"], C_["d"], C_["l"]

    def leg(k, c1, c2):
        f = st["feet"][k]
        h = (hip[0] + (0.012 if k else -0.012) * s, hip[1])
        kn, an = ik(h, O((f[0], f[1] - 0.027 * s)), 0.235 * s, 0.235 * s, 1)
        cap(l, h, kn, 0.055 * s, 0.040 * s, c1)
        cap(l, kn, an, 0.039 * s, 0.026 * s, c1)
        ta = math.radians(f[2])
        d = (math.cos(ta), math.sin(ta))
        cap(
            l,
            (an[0] - d[0] * 0.018 * s, an[1] - d[1] * 0.018 * s + 0.012 * s),
            (an[0] + d[0] * 0.075 * s, an[1] + d[1] * 0.075 * s + 0.014 * s),
            0.026 * s,
            0.020 * s,
            c2,
        )

    def arm(k, c1):
        sh = (at(0.265)[0] + (0.01 if k else -0.01) * s, at(0.265)[1])
        A, E = st["arms"][k]
        A = math.radians(A - st["lean"] * 0.4)
        E = math.radians(E)
        el = (sh[0] + math.sin(A) * 0.145 * s, sh[1] + math.cos(A) * 0.145 * s)
        ha = (el[0] + math.sin(A + E) * 0.14 * s, el[1] + math.cos(A + E) * 0.14 * s)
        cap(l, sh, el, 0.036 * s, 0.028 * s, c1)
        cap(l, el, ha, 0.027 * s, 0.020 * s, c1)
        l.ell(ha[0], ha[1], 0.027 * s, 0.027 * s, hx("d9a27c") if adult else c1)

    arm(1, D)
    leg(1, D, D)
    leg(0, R, mix(R, D, 0.55))
    cap(l, at(0.02), at(0.25), 0.066 * s, 0.080 * s, R)
    cap(l, at(0.10), at(0.24), 0.03 * s, 0.034 * s, mix(R, Lt, 0.55))
    cap(l, at(0.28), at(0.33), 0.034 * s, 0.032 * s, R)
    if adult:
        b = at(0.16)
        l.curve(
            [
                (b[0] - 0.05 * s, b[1] - 0.12 * s),
                (b[0] - 0.16 * s, b[1] - 0.08 * s),
                (b[0] - 0.17 * s, b[1] + 0.09 * s),
                (b[0] - 0.05 * s, b[1] + 0.11 * s),
            ],
            hx("b08a4f"),
        )
        l.ell(head[0], head[1], 0.074 * s, 0.084 * s, hx("d29a72"))
        l.curve(
            [
                (head[0] + 0.05 * s, head[1] - 0.055 * s),
                (head[0], head[1] - 0.10 * s),
                (head[0] - 0.075 * s, head[1] - 0.05 * s),
                (head[0] - 0.07 * s, head[1] + 0.045 * s),
                (head[0] - 0.02 * s, head[1] - 0.01 * s),
            ],
            hx("6d6a6c"),
        )
    else:
        l.ell(head[0], head[1], 0.079 * s, 0.088 * s, R, rot=a)
        for i, (dx, dy, L_) in enumerate(
            ((-0.02, -0.075, 0.075), (-0.05, -0.05, 0.085), (-0.065, -0.015, 0.07), (0.015, -0.088, 0.055))
        ):
            p = (head[0] + dx * s, head[1] + dy * s)
            w = 0.03 * s
            l.poly(
                [
                    (p[0] + w * 0.5, p[1] - w * 0.7),
                    (p[0] + w * 0.4, p[1] + w * 0.9),
                    (p[0] - L_ * s, p[1] - 0.012 * s + math.sin(st["g"] * 9 + i) * 0.012 * s),
                ],
                R,
            )
        l.ell(head[0] + 0.03 * s, head[1] - 0.025 * s, 0.030 * s, 0.040 * s, mix(R, Lt, 0.6), 0.8)
    if scarf is not None and C_["s"]:
        X = [O(p) for p in scarf]
        pts = []
        pb = []
        for i, p in enumerate(X):
            q = X[min(len(X) - 1, i + 1)]
            o = X[max(0, i - 1)]
            d = (q[0] - o[0], q[1] - o[1])
            m = math.hypot(*d) + 1e-6
            w = (0.040 - 0.0016 * i) * s * (1 if i < len(X) - 1 else 0.7)
            pts.append((p[0] - d[1] / m * w, p[1] + d[0] / m * w))
            pb.append((p[0] + d[1] / m * w, p[1] - d[0] / m * w))
        l.poly(pts + pb[::-1], C_["s"])
        l.line(pb[1:-1], C_["sl"], 0.016 * s, 0.8)
        cap(
            l,
            (neck[0] - 0.05 * s, neck[1] - 0.004 * s),
            (neck[0] + 0.055 * s, neck[1] + 0.012 * s),
            0.034 * s,
            0.034 * s,
            C_["s"],
        )
    arm(0, mix(R, Lt, 0.18))
    c.restore()
    return 1


def put_runner(img, st, scarf, seed, C_=RCOL, op=1, rot=0, adult=False):
    s = st["s"]
    w, h = int(s * 2.9) + 20, int(s * 2.35) + 20
    x, y = st["hip"][0] - s * 1.47, st["hip"][1] - s * 1.12
    if x > W or x + w < 0 or y > H or y + h < 0:
        return
    k = max(0.5, min(1.6, s / 170))
    layer(
        img,
        lambda l, ox, oy: draw_runner(l, st, scarf, ox, oy, C_, rot, adult),
        x,
        y,
        w,
        h,
        ((6.5 * k, 1.9 * k, 1.4 * k**0.5), (3.4 * k, 1.1 * k**0.5, 0.9)),
        300 + seed,
        op,
    )


# ---- particles in the passing world
class FX:
    def __init__(s, seed=7):
        s.p = []
        s.rings = []
        s.r = np.random.RandomState(seed)

    def burst(s, g, x, y, n, vx, vy, size, cols, life, grav=900, spread=26):
        r = s.r
        for _ in range(int(n)):
            s.p.append(
                (
                    g,
                    x + (r.rand() - 0.5) * spread + 10,
                    y,
                    vx[0] + r.rand() * (vx[1] - vx[0]),
                    -(vy[0] + r.rand() * (vy[1] - vy[0])),
                    size * (0.5 + r.rand()),
                    hx(cols[r.randint(len(cols))]),
                    life * (0.6 + 0.6 * r.rand()),
                    grav,
                )
            )

    def draw(s, l, g, ox, oy, vel):
        n = 0
        for g0, x, y, vx, vy, z, c, Lf, gr in s.p:
            a = (g - g0) * P
            if 0 <= a < Lf:
                f = 1 - a / Lf
                l.ell(
                    x - vel * a + vx * a - ox,
                    y + vy * a + gr * a * a / 2 - oy,
                    z * (0.45 + 0.55 * f),
                    z * (0.45 + 0.55 * f) * 0.9,
                    c,
                    min(1, f * 1.6),
                )
                n += 1
        return n

    def drawrings(s, l, g, ox, oy, vel, col="f6fbf2"):
        n = 0
        for g0, x, k in s.rings:
            y = 690
            a = (g - g0) * P
            if 0 <= a < 2.4:
                f = 1 - a / 2.4
                for j in range(3):
                    q = a - j * 0.13
                    if q > 0:
                        R = (16 + 118 * q**0.75) * k**0.5
                        l.c.save()
                        l.c.translate(x - vel * a - ox, y + 2 - oy + j)
                        l.c.scale(1, 0.20)
                        l.c.arc(0, 0, R, 0, 6.3)
                        l.c.restore()
                        l.c.set_source_rgba(*hx(col), max(0, f - 0.2 * j))
                        l.c.set_line_width((6.2 - 1.4 * j) * (0.5 + 0.5 * f))
                        l.c.stroke()
                        n += 1
        return n


FXL = ((4, 1.7, 1.2),)


def bird(l, x, y, s, fl, c):
    w = math.sin(fl)
    l.curve([(x - s * 0.5, y), (x, y - s * 0.13), (x + s * 0.55, y - s * 0.02), (x, y + s * 0.13)], c)
    l.poly(
        [
            (x - s * 0.12, y - s * 0.03),
            (x + s * 0.2, y - s * 0.03),
            (x - s * 0.12 - s * 0.25, y - s * 0.95 * w),
        ],
        c,
    )
    l.poly(
        [(x - s * 0.16, y), (x + s * 0.14, y), (x - s * 0.3, y - s * 0.8 * w + s * 0.1)],
        mix(c, hx("5d6f86"), 0.35),
    )
    l.poly([(x - s * 0.45, y - s * 0.05), (x - s * 0.45, y + s * 0.06), (x - s * 0.8, y + s * 0.02)], c)


# ---- passenger at three ages
AGE = [
    dict(
        jac=hx("26374f"),
        jacD=hx("121b2b"),
        hair=hx("2b2225"),
        hairD=hx("151117"),
        skin=hx("c07f58"),
        rim=hx("ffe6b8"),
        h=0,
    ),
    dict(
        jac=hx("3d4148"),
        jacD=hx("1d2026"),
        hair=hx("2a2326"),
        hairD=hx("141116"),
        skin=hx("b97a55"),
        rim=hx("ffe6b8"),
        h=1,
        shirt=hx("e9e6dc"),
    ),
    dict(
        jac=hx("6b5442"),
        jacD=hx("33261f"),
        hair=hx("77726f"),
        hairD=hx("45403f"),
        skin=hx("ad7350"),
        rim=hx("fff0d0"),
        h=2,
        shirt=hx("8d9a92"),
    ),
]
HC = (420, 706)


def body_layer(p):
    """back and shoulders without the right arm, which is drawn on its own"""
    l = L()
    j, jd, rim = p["jac"], p["jacD"], p["rim"]
    l.curve(
        [
            (28, 1130),
            (60, 1000),
            (128, 930),
            (240, 886),
            (330, 852),
            (452, 850),
            (548, 880),
            (606, 908),
            (632, 960),
            (630, 1040),
            (612, 1130),
        ],
        j,
    )
    l.curve([(28, 1130), (60, 1000), (128, 930), (240, 886), (318, 870), (330, 990), (300, 1130)], jd)
    if "shirt" in p:
        l.curve(
            [(366, 892), (352, 858), (384, 820), (452, 836), (496, 822), (512, 850), (478, 884), (420, 900)],
            p["shirt"],
        )
        l.curve(
            [(330, 884), (352, 846), (400, 888), (480, 880), (520, 842), (548, 880), (490, 914), (400, 920)],
            mix(j, rim, 0.10),
        )
    else:
        l.curve(
            [(364, 900), (346, 868), (376, 832), (452, 846), (500, 830), (522, 860), (486, 896), (420, 912)],
            mix(j, rim, 0.13),
        )
    l.line([(500, 852), (548, 876), (598, 902)], rim, 5, 0.85)
    for a, b in (((250, 930), (300, 1080)), ((430, 930), (446, 1080)), ((556, 968), (530, 1080))):
        l.line([a, b], jd, 7, 0.5)
    return l


def head_layer(p):
    l = L()
    X = lambda pts: [(HC[0] + a, HC[1] + b) for a, b in pts]
    h, hd, sk, rim, jd = p["hair"], p["hairD"], p["skin"], p["rim"], p["jacD"]
    skd = mix(sk, jd, 0.5)
    age = p["h"]
    l.curve(X([(-56, 60), (-52, 120), (-60, 176), (48, 180), (46, 120), (44, 70)]), skd)
    l.curve(X([(10, 80), (22, 120), (18, 176), (48, 180), (47, 120), (46, 74)]), mix(sk, skd, 0.4))
    l.curve(
        X(
            [
                (60, -74),
                (86, -60),
                (95, -40),
                (91, -24),
                (98, -6),
                (110, 12),
                (107, 20),
                (97, 23),
                (100, 34),
                (96, 41),
                (98, 50),
                (91, 60),
                (90, 76),
                (74, 92),
                (40, 92),
                (8, 76),
                (4, 10),
                (30, -60),
            ]
        ),
        sk,
    )
    l.curve(X([(6, 10), (34, -10), (52, 30), (58, 64), (74, 90), (40, 92), (8, 76)]), skd, 0.75)
    l.line(X([(78, -36), (91, -33)]), hd, 3.6, 0.8)
    l.line(X([(85, -15), (95, -11)]), hd, 3.4, 0.95)
    if age == 2:
        for q in (
            [(70, -14), (64, -8), (62, 0)],
            [(74, -8), (68, 0)],
            [(82, 30), (76, 44), (74, 56)],
            [(60, 64), (66, 76)],
        ):
            l.line(X(q), skd, 2.6, 0.7)
        l.curve(X([(58, 84), (84, 70), (88, 80), (72, 95), (44, 95)]), mix(h, skd, 0.5), 0.5)
    HO = [
        [
            (90, -62),
            (70, -104),
            (20, -132),
            (-44, -132),
            (-100, -96),
            (-124, -28),
            (-112, 34),
            (-84, 80),
            (-46, 98),
            (-6, 90),
            (10, 60),
            (8, 34),
            (24, 2),
            (44, 6),
            (52, -22),
            (70, -34),
            (82, -44),
        ],
        [
            (84, -70),
            (74, -108),
            (24, -134),
            (-42, -130),
            (-96, -92),
            (-116, -26),
            (-102, 30),
            (-72, 64),
            (-36, 74),
            (0, 66),
            (8, 44),
            (8, 20),
            (22, 0),
            (36, 4),
            (42, -26),
            (58, -46),
            (74, -54),
        ],
        [
            (76, -78),
            (64, -106),
            (18, -126),
            (-42, -124),
            (-94, -88),
            (-112, -26),
            (-100, 28),
            (-72, 62),
            (-38, 74),
            (0, 66),
            (8, 44),
            (8, 20),
            (22, 2),
            (36, 8),
            (42, -24),
            (52, -50),
            (64, -66),
        ],
    ][age]
    l.curve(X(HO), h)
    r = np.random.RandomState(3)
    c = l.c
    c.save()
    l.curve(X(HO))
    c.clip()
    for i in range(210):
        a = r.rand() * math.pi * 1.25 + math.pi * 0.78
        q0 = 0.12 + 0.2 * r.rand()
        q1 = 0.72 + 0.3 * r.rand()
        cx, cy = -34, -74
        pt = lambda q, da: (
            cx + math.cos(a + da) * q * (140 if math.cos(a) > 0 else 96),
            cy + math.sin(a + da) * q * (64 if math.sin(a) < 0 else 176),
        )
        lit = max(0, math.cos(a + 0.6))
        l.curve(
            X([pt(q0, -0.25), pt((q0 + q1) / 2, -0.08), pt(q1, 0.06)]),
            mix(
                hd,
                mix(h, rim, 0.30 if age < 2 else 0.55),
                (lit**2) * r.rand() + (0.14 if age < 2 else 0.5) * r.rand(),
            ),
            close=False,
            lw=2.4 + 3.6 * r.rand(),
            al=0.55,
        )
    c.restore()
    l.curve(X([(8, 8), (20, -6), (36, 0), (38, 24), (28, 46), (14, 50), (8, 32)]), mix(sk, skd, 0.35))
    l.curve(X([(16, 8), (26, 2), (30, 18), (22, 36)]), skd, 0.8)
    if age >= 1:
        l.line(X([(30, -2), (62, -14), (90, -20)]), hx("2c2a2c"), 3.4, 0.9)
        l.curve(X([(90, -26), (103, -22), (103, -4), (92, -2)]), hx("2c2a2c"), 0.9, close=False, lw=3.2)
    l.line(X([HO[2], HO[1], HO[0]]), rim, 4.5, 0.9)
    l.line(X([(92, -46), (92, -26), (99, -6), (111, 12), (107, 20), (98, 24)]), rim, 3.6, 0.95)
    l.line(X([(101, 34), (97, 41), (99, 50), (92, 60), (91, 76), (76, 91)]), rim, 3.2, 0.8)
    return l


# ---- the carriage
PALI = dict(
    wallT=hx("3f6a5c"),
    wallB=hx("2f5248"),
    frame=hx("b9c3bb"),
    frameD=hx("56655f"),
    table=hx("b98a5a"),
    tableHi=hx("f3d9a6"),
    curt=hx("8fb4c4"),
    curtD=hx("52788c"),
    mug=hx("fbf6ea"),
)


class Cabin:
    def __init__(s, ages=(0,)):
        if not os.path.exists("s_cabin.npy"):
            inn, hole = interior(
                PALI,
                extra=lambda l, p: l.poly(
                    [(700, 893), (1400, 893), (1290, 1080), (560, 1080)], hx("ffe9b8"), 0.20
                ),
            )
            a = inn.copy()
            a[..., 3] = 1 - hole
            np.save("s_cabin.npy", pre(a))
            np.save("s_hole.npy", hole)
        s.inn = ld("cabin")
        hole = np.load("s_hole.npy")
        yy = np.mgrid[0:H, 0:W][0].astype(np.float32) / H
        s.hole = hole
        s.spill = (0.62 + 0.42 * np.clip((yy - 0.80) * 8, 0, 1) * np.clip(1.6 - yy, 0, 1)).astype(np.float32)
        xx = np.mgrid[0:H, 0:W][1]
        y2 = yy * H
        s.lamp = (
            0.42
            + 0.80 * np.exp(-(((xx - 880) / 820) ** 2) - ((y2 - 1010) / 220) ** 2)
            + 0.30 * np.exp(-(((xx - 40) / 280) ** 2))
        ).astype(np.float32)
        sd = cv2.GaussianBlur(hole, (0, 0), 10)
        s.edge = np.ascontiguousarray((0.62 + 0.38 * np.clip(sd * 2 - 1, 0, 1)).astype(np.float32))
        s.rowk = np.clip((np.arange(H) / H - 0.70) * 4, 0.25, 1).astype(np.float32)
        s.body = {}
        s.head = {}
        for a in ages:
            for n, fn, d, sd_ in (("body", body_layer, s.body, 21), ("head", head_layer, s.head, 22)):
                fp_ = f"s_{n}{a}.npy"
                if not os.path.exists(fp_):
                    np.save(fp_, pre(paint(fn(AGE[a]).arr(), PLV, jit=0.03, seed=sd_, thr=0.03)))
                d[a] = ld(f"{n}{a}")
        y, x = np.mgrid[0:H, 0:W]
        s.vig = (
            (1 - 0.26 * (((x / W - 0.5) * 1.25) ** 2 + ((y / H - 0.5) * 1.2) ** 2) * 2)
            * (1 + (noise2(W, H, 9, 40, 4) - 0.5) * 0.05)
        ).astype(np.float32)
        r = np.random.RandomState(5)
        s.gr = np.clip(cv2.GaussianBlur(r.randn(700, 700), (0, 0), 0.8) * 60, -127, 127).astype(np.int8)
        sh = L()
        [
            sh.poly([(a, 0), (b, 0), (b - 460, 900), (a - 460, 900)], (1, 1, 1), 0.045)
            for a, b in ((900, 1090), (1130, 1180))
        ]
        s.sheen = pre(sh.arr())
        s.items = items()

    def interior(s, img, tint, prof=None, lamp=0):
        lb.interior(
            img,
            W,
            H,
            s.inn,
            s.edge,
            np.ascontiguousarray(s.spill * (1 - lamp) + s.lamp * lamp) if lamp > 0 else s.spill,
            prof if prof is not None else np.zeros(W, np.float32),
            s.rowk,
            np.asarray(tint, np.float32),
        )

    def item(s, img, n, x, y, tint, op=1, hop=0, rot=0):
        im, cx, cy = s.items[n]
        if op <= 0:
            return
        if hop > 0.5:
            layer(
                img,
                lambda l, ox, oy: l.ell(cx, 16, cx * 0.62, 6, hx("3a2412"), 0.3) or 1,
                x - cx,
                y - 14,
                im.shape[1],
                32,
                None,
                0,
                op,
                2,
            )
        sprite(img, im, x, y - hop, rot, cx, cy, op, tint)

    def steam(s, img, g, x=1275, y=850, op=1):
        t = g * P

        def f(l, x0, y0):
            for i in range(26):
                q = (i / 26 + t * 0.22) % 1
                l.ell(
                    x - x0 + math.sin(q * 7 + t * 1.3) * 14 * q + q * 22,
                    y - y0 - q * 170,
                    8 + 20 * q,
                    10 + 14 * q,
                    (1, 1, 1),
                    0.085 * (1 - q) * min(1, q * 6),
                )
            return 1

        layer(img, f, x - 115, y - 210, 260, 230, None, 0, op, 6)

    def passenger(s, img, g, age, tint, look=0, dim=1, bump=0, op=1, lean=0):
        t = g * P
        br = 1.4 * math.sin(t * 1.7)
        tp = np.asarray(tint, np.float32) * dim
        sprite(
            img,
            s.body[age],
            300,
            1080 - br * 0.5 + bump,
            0.25 * math.sin(t * 1.1) + lean * 0.4,
            300,
            1080,
            op,
            tp,
        )
        sprite(
            img,
            s.head[age],
            HC[0] - 6 - look * 0.5 + lean * 3,
            HC[1] + 100 - br + bump,
            look + 0.5 * math.sin(t * 1.1) + lean,
            HC[0] - 6,
            HC[1] + 100,
            op,
            tp,
        )

    def finish(s, img, f, g, cam=(1.0, 1010, 430), fade=1, bloom=0.8, shake=0, gate=0.8):
        z, cx, cy = cam
        m = np.array(
            [[z, 0, (1 - z) * cx], [0, z, (1 - z) * cy + 0.5 * math.sin(g * P * 2.3) + shake]], np.float32
        )
        img = cv2.warpAffine(
            img,
            m,
            (W, H),
            flags=cv2.INTER_LINEAR if abs(z - 1) < 5e-4 else cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        bl = cv2.GaussianBlur(
            cv2.resize(np.clip(img - gate, 0, 1), (480, 270), interpolation=cv2.INTER_AREA), (0, 0), 9
        )
        bl = cv2.resize(bl, (W, H)) * bloom
        out = np.empty((H, W, 3), np.uint8)
        r = np.random.RandomState(f)
        lb.finish(
            img,
            np.ascontiguousarray(bl.astype(np.float32)),
            s.vig,
            s.gr,
            r.randint(700),
            r.randint(700),
            700,
            0.018 / 60,
            fade,
            out,
            W,
            H,
        )
        return out


def items():
    o = {}
    p = PALI

    def mk(n, w, h, cx, cy, fn):
        l = L(w, h)
        fn(l)
        o[n] = (
            pre(
                paint(
                    l.arr(), ((14, 4, 3), (7, 2.2, 1.7), (4, 1.3, 1.1)), jit=0.035, seed=len(o) + 5, thr=0.035
                )
            ),
            cx,
            cy,
        )

    mk("mug", 210, 170, 90, 150, lambda l: mug(l, 90, 150, 1.05, p))
    mk(
        "ticket",
        150,
        80,
        72,
        50,
        lambda l: (
            l.poly([(12, 28), (126, 10), (138, 47), (22, 67)], hx("f7d9cf")),
            l.poly([(15, 37), (127, 19), (129, 26), (17, 44)], hx("c9574a")),
            l.line([(32, 56), (66, 51)], hx("8a6a66"), 1.8, 0.6),
            l.line([(84, 48), (116, 43)], hx("8a6a66"), 1.8, 0.6),
        ),
    )

    def seeds(l):
        r = np.random.RandomState(4)
        [
            l.ell(
                20 + r.rand() * 110,
                14 + r.rand() * 50,
                8,
                3.6,
                hx("3b2e2a") if i % 3 else hx("efe6d2"),
                rot=r.rand() * 3,
            )
            for i in range(26)
        ]

    mk("seeds", 160, 80, 76, 60, seeds)
    mk(
        "photo",
        150,
        130,
        74,
        112,
        lambda l: (
            l.poly([(14, 22), (128, 10), (140, 104), (24, 120)], hx("fbf3e0")),
            l.poly([(24, 30), (120, 20), (128, 82), (32, 93)], hx("8fb0b8")),
            l.ell(62, 60, 11, 13, hx("d9a27c")),
            l.ell(92, 57, 11, 13, hx("c98a63")),
            l.curve([(46, 90), (50, 74), (76, 74), (80, 88)], hx("3f5484")),
            l.curve([(78, 88), (82, 71), (106, 70), (112, 85)], hx("c9574a")),
            l.curve([(51, 56), (62, 44), (74, 56)], hx("2c2224")),
            l.curve([(80, 58), (92, 41), (105, 60)], hx("2c2224")),
        ),
    )
    mk(
        "apple",
        90,
        100,
        44,
        84,
        lambda l: (
            l.ell(46, 86, 30, 6, hx("3a2412"), 0.4),
            l.curve(
                [(16, 52), (26, 32), (44, 36), (62, 31), (73, 52), (62, 80), (44, 85), (27, 80)], hx("c93b2e")
            ),
            l.curve([(48, 38), (62, 31), (73, 52), (62, 80), (48, 85)], hx("8e2424"), 0.7),
            l.ell(29, 46, 6, 8, hx("f6a48c"), 0.9),
            l.line([(44, 37), (47, 20)], hx("5a3b22"), 4),
            l.curve([(47, 26), (62, 14), (70, 20), (58, 30)], hx("6c9a4f")),
        ),
    )
    mk(
        "flower",
        110,
        190,
        52,
        176,
        lambda l: (
            l.ell(54, 178, 26, 6, hx("3a2412"), 0.4),
            l.poly([(36, 176), (70, 176), (66, 112), (42, 112)], hx("9cc3c4")),
            l.poly([(58, 176), (70, 176), (66, 112), (56, 112)], hx("5f8c96")),
            l.line([(54, 116), (48, 58)], hx("4f7d45"), 4),
            l.line([(54, 116), (74, 70)], hx("4f7d45"), 4),
            [
                l.ell(48 + 13 * math.cos(a), 48 + 13 * math.sin(a), 8, 8, hx("fff3dc"))
                for a in np.arange(0, 6.2, 0.9)
            ],
            l.ell(48, 48, 7, 7, hx("e9ae34")),
            [
                l.ell(76 + 11 * math.cos(a), 62 + 11 * math.sin(a), 7, 7, hx("f2b3a4"))
                for a in np.arange(0, 6.2, 0.9)
            ],
            l.ell(76, 62, 6, 6, hx("e9ae34")),
        ),
    )
    mk(
        "toy",
        160,
        90,
        78,
        74,
        lambda l: (
            l.ell(80, 76, 64, 6, hx("3a2412"), 0.4),
            l.poly(
                [(18, 62), (128, 62), (128, 40), (82, 40), (74, 20), (36, 20), (30, 40), (18, 44)],
                hx("e0a23c"),
            ),
            l.poly([(18, 62), (128, 62), (128, 52), (18, 52)], hx("b0702a")),
            l.poly([(42, 26), (70, 26), (76, 40), (38, 40)], hx("9cc3d0")),
            [l.ell(x, 64, 12, 12, hx("3a3436")) or l.ell(x, 64, 5, 5, hx("e9e0cc")) for x in (44, 104)],
        ),
    )
    mk(
        "letter",
        150,
        100,
        74,
        84,
        lambda l: (
            l.poly([(12, 30), (130, 14), (140, 76), (22, 92)], hx("f4ead2")),
            l.poly([(12, 30), (130, 14), (80, 58)], hx("dfcfa8")),
            l.ell(80, 54, 7, 7, hx("c9473a")),
            l.line([(12, 30), (80, 58), (130, 14)], hx("a8926a"), 2),
        ),
    )
    mk(
        "paper",
        190,
        110,
        92,
        92,
        lambda l: (
            [
                l.poly(
                    [
                        (14 + k * 5, 30 - k * 5),
                        (150 + k * 5, 18 - k * 5),
                        (168 + k * 4, 78 - k * 5),
                        (30 + k * 4, 92 - k * 5),
                    ],
                    mix(hx("f6f3ea"), hx("b9c2c6"), 0.3 * (2 - k) / 2),
                )
                for k in range(3)
            ],
            [
                l.line([(44, 34 + j * 11), (140 - 10 * (j % 2), 26 + j * 11)], hx("6a7a86"), 2.6, 0.7)
                for j in range(4)
            ],
        ),
    )
    mk(
        "phone",
        90,
        120,
        44,
        106,
        lambda l: (
            l.curve([(18, 20), (60, 12), (76, 96), (34, 106)], hx("22262c")),
            l.poly([(24, 26), (58, 20), (70, 90), (36, 97)], hx("7fb2c9")),
            l.poly([(24, 26), (58, 20), (63, 48), (29, 55)], hx("cfe6ea")),
        ),
    )
    mk(
        "bottle",
        80,
        170,
        38,
        156,
        lambda l: (
            l.ell(42, 158, 24, 5, hx("3a2412"), 0.4),
            l.curve(
                [(20, 156), (18, 84), (30, 58), (30, 24), (50, 24), (50, 58), (62, 84), (60, 156)],
                hx("3f6f4f"),
            ),
            l.poly([(20, 132), (60, 132), (60, 96), (20, 96)], hx("efe0b8")),
            l.line([(26, 86), (26, 150)], hx("9cc9a0"), 4, 0.7),
            l.poly([(31, 24), (49, 24), (49, 12), (31, 12)], hx("c9a24a")),
        ),
    )
    mk(
        "milk",
        80,
        150,
        38,
        136,
        lambda l: (
            l.ell(42, 138, 24, 5, hx("3a2412"), 0.4),
            l.curve([(20, 136), (18, 62), (28, 50), (52, 50), (62, 62), (60, 136)], hx("fbf6ea")),
            l.poly([(20, 136), (60, 136), (61, 92), (19, 92)], hx("fffdf6")),
            l.poly([(26, 50), (54, 50), (52, 34), (28, 34)], hx("e8a0a0")),
            l.curve([(32, 34), (34, 20), (40, 14), (46, 20), (48, 34)], hx("d9a27c")),
            [l.line([(22, 70 + j * 14), (32, 70 + j * 14)], hx("6a9ab0"), 2.4) for j in range(4)],
        ),
    )
    mk(
        "pills",
        110,
        100,
        52,
        86,
        lambda l: (
            l.ell(52, 88, 34, 5, hx("3a2412"), 0.4),
            l.poly([(28, 86), (70, 86), (70, 38), (28, 38)], hx("d8892e")),
            l.poly([(24, 38), (74, 38), (74, 24), (24, 24)], hx("f6f3ea")),
            l.poly([(28, 76), (70, 76), (70, 50), (28, 50)], hx("f6f3ea")),
            l.ell(88, 82, 7, 4, hx("f6f3ea")),
            l.ell(98, 88, 7, 4, hx("e88a7a")),
        ),
    )
    mk(
        "glasses",
        150,
        70,
        74,
        58,
        lambda l: (
            l.ell(44, 40, 22, 15, hx("cfe0e4"), 0.5),
            l.ell(96, 34, 22, 15, hx("cfe0e4"), 0.5),
            l.curve([(22, 40), (44, 25), (66, 40), (44, 55)], hx("2c2a2c"), 1, True, 4),
            l.curve([(74, 34), (96, 19), (118, 34), (96, 49)], hx("2c2a2c"), 1, True, 4),
            l.line([(66, 38), (74, 36)], hx("2c2a2c"), 4),
            l.line([(118, 32), (140, 44)], hx("2c2a2c"), 4),
        ),
    )
    mk(
        "cup",
        90,
        140,
        44,
        126,
        lambda l: (
            l.ell(46, 128, 28, 5, hx("3a2412"), 0.4),
            l.poly([(24, 126), (66, 126), (72, 34), (18, 34)], hx("f1ebdd")),
            l.poly([(52, 126), (66, 126), (72, 34), (56, 34)], hx("c0b8a8")),
            l.poly([(22, 96), (69, 96), (71, 60), (20, 60)], hx("8a5a3c")),
            l.poly([(14, 34), (76, 34), (72, 22), (18, 22)], hx("3a3436")),
        ),
    )
    return o
