"""beat grid (84.000 BPM, beat g at 0.051+g*P) and drum/energy envelopes at 30 fps"""

import numpy as np, scipy.io.wavfile as w, scipy.signal as s
import painting  # moves into build/

sr, x = w.read("song.wav")
x = x.astype(float) / 32768
P = 60 / 84.0
OFF = 0.051
N = int(301.95 * 30)


def env(lo, hi, win):
    y = s.sosfilt(s.butter(3, [lo, hi], "band", fs=sr, output="sos"), x)
    return np.convolve(y * y, np.ones(win) / win, "same") ** 0.5


def hits(e, ratio):
    d = []
    n = int(301 / P)
    for h in range(n * 2):
        t = OFF + h * P / 2
        i = int(t * sr)
        a = e[max(0, i - int(0.055 * sr)) : max(1, i - int(0.012 * sr))].mean() if i > 1500 else 1e-4
        b = e[max(0, i - 60) : i + int(0.05 * sr)].max()
        d.append(max(0, b - a * ratio))
    return np.array(d)


k = hits(env(45, 120, 260), 1.25)
sn = hits(env(1500, 5000, 130), 1.5)
ha = hits(env(6000, 10500, 90), 1.6)
k /= np.percentile(k, 97)
sn /= np.percentile(sn, 97)
ha /= np.percentile(ha, 97)
rm = np.convolve(x * x, np.ones(int(sr * 0.4)) / int(sr * 0.4), "same") ** 0.5
t = np.arange(N) / 30
rms = rm[np.minimum((t * sr).astype(int), len(rm) - 1)]
vo = env(300, 2500, int(sr * 0.12))[np.minimum((t * sr).astype(int), len(x) - 1)]
np.savez(
    "audio.npz",
    kick=np.clip(k, 0, 1.2),
    snare=np.clip(sn, 0, 1.2),
    hat=np.clip(ha, 0, 1.2),
    rms=rms / np.percentile(rms, 98),
    voc=vo / np.percentile(vo, 98),
)
if __name__ == "__main__":
    c = lambda v: " .:-=+*#%@"[int(min(0.999, v) * 10)]
    for b in range(0, 420, 16):
        i = slice(b * 2, b * 2 + 32)
        f = slice(int((OFF + b * P) * 30), int((OFF + (b + 16) * P) * 30))
        print(
            f"g{b:3d} {OFF+b*P:6.1f}s K|"
            + "".join(c(v) for v in k[i])
            + "| S|"
            + "".join(c(v) for v in sn[i])
            + "| H|"
            + "".join(c(v) for v in ha[i])
            + f"| rms {rms[f].mean()/np.percentile(rms,98):.2f}"
        )
