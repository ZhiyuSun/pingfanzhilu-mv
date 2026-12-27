"""Platform covers, cropped from one frame of the film."""

from PIL import Image, ImageDraw, ImageFont, ImageFilter
from core import *
from scenes_b import SEA

B = Image.fromarray(SEA().frame(FR(362.0)))
FB, IB = font("Black")
FS, IS = font("Bold")
DST = ROOT / "out" / "covers"
DST.mkdir(parents=True, exist_ok=True)
BIG = "平凡之路"
SUB = "自制动画 MV"
CREAM = (255, 247, 228)
RED = (222, 50, 36)
NAVY = (16, 30, 58)
OUT = {
    "cover_bilibili_1920x1080": (1920, 1080),
    "cover_bilibili_1440x1080": (1440, 1080),
    "cover_wechat_1080x1260": (1080, 1260),
    "cover_wechat_1920x1080": (1920, 1080),
    "cover_xiaohongshu_1080x1440": (1080, 1440),
    "cover_douyin_1080x1440": (1080, 1440),
    "cover_douyin_1920x1080": (1920, 1080),
}


def make(w, h):
    s = max(w / 1920, h / 1080)
    cw, ch = w / s, h / s
    im = B.crop(
        (round((1920 - cw) / 2), round((1080 - ch) / 2), round((1920 + cw) / 2), round((1080 + ch) / 2))
    ).resize((w, h), Image.LANCZOS)
    if s > 1:
        im = im.filter(ImageFilter.UnsharpMask(1.6, 60, 2))
    top = 350 * s
    size = int(min(w * 0.84 / 4.3, (top - 92 * s) * 0.66))
    sp = int(size * 0.10)
    F1 = ImageFont.truetype(FB, size, index=IB)
    ss = int(size * 0.27)
    F2 = ImageFont.truetype(FS, ss, index=IS)
    bb = F1.getbbox(BIG)
    hb = bb[3] - bb[1]
    b2 = F2.getbbox(SUB)
    h2 = b2[3] - b2[1]
    gap = int(size * 0.17)
    pad = int(ss * 0.34)
    tot = hb + gap + h2 + 2 * pad
    y0 = int(max(40 * s, (top - 18 * s - tot) * 0.72))
    ws = [F1.getlength(c) for c in BIG]
    W1 = sum(ws) + sp * 3
    x0 = (w - W1) / 2
    sp2 = int(ss * 0.16)
    w2 = [F2.getlength(c) for c in SUB]
    W2 = sum(w2) + sp2 * (len(SUB) - 1)
    yb = y0 + hb + gap

    def big(d, fill, **k):
        x = x0
        for c, q in zip(BIG, ws):
            d.text((x, y0 - bb[1]), c, font=F1, fill=fill, **k)
            x += q + sp

    im = im.convert("RGBA")
    sh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(sh)
    big(d, NAVY + (255,), stroke_width=max(3, size // 26), stroke_fill=NAVY + (255,))
    bl = sh.filter(ImageFilter.GaussianBlur(size * 0.07))
    im.alpha_composite(bl)
    im.alpha_composite(bl)
    big(ImageDraw.Draw(im), CREAM)
    t = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(t)
    bx = ((w - W2) / 2 - pad * 1.7, yb, (w + W2) / 2 + pad * 1.7, yb + h2 + 2 * pad)
    d.rounded_rectangle(bx, radius=int(ss * 0.22), fill=RED + (255,))
    x = (w - W2) / 2
    for c, q in zip(SUB, w2):
        d.text((x, yb + pad - b2[1]), c, font=F2, fill=CREAM)
        x += q + sp2
    im.alpha_composite(t)
    print(w, h, "big", size, "sub", ss, "text y", y0, "-", int(bx[3]), "runner top", round(top))
    return im.convert("RGB")


for n, (w, h) in OUT.items():
    make(w, h).save(DST / f"{n}.jpg", quality=94, subsampling=0)
