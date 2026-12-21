import base64
import io
import math
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = [
    "Liberation Sans",
    "Arial",
    "Helvetica",
    "DejaVu Sans",
    "sans-serif",
]

# Sources: the physioex logo files (docs/assets/images/logo.svg and logo_bar.svg of physioex),
# copied unchanged into source/. Each holds one PNG raster, used here byte for byte.
HERE = Path(__file__).resolve().parent


def embedded_png(name):
    svg = (HERE / "source" / name).read_text()
    b64 = re.search(r'href="data:image/png;base64,([^"]+)"', svg).group(1)
    return Image.open(io.BytesIO(base64.b64decode(b64)))


SRC = embedded_png("logo.svg").convert("RGBA")
BAR = embedded_png("logo_bar.svg").convert("RGBA")
S = 4  # supersampling of the ribbon layer only (never of the bird)
BROWN = (92, 58, 40, 255)
WHITE = (255, 255, 255, 255)
TEXT = "MODEL ZOO"
FONT = font_manager.findfont(
    font_manager.FontProperties(family=["Liberation Sans", "Arial", "DejaVu Sans"], weight="bold")
)


def crest_green(img):
    """Median colour of the most saturated green pixels of the kiwi raster (the crest)."""
    a = np.asarray(img).reshape(-1, 4).astype(int)
    a = a[a[:, 3] > 250]
    r, g, b = a[:, 0], a[:, 1], a[:, 2]
    sat = g - np.maximum(r, b)
    ok = (g > r) & (g > b) & (sat > 25)
    if ok.sum() < 20:
        return (110, 160, 60, 255)
    cand = a[ok]
    s = sat[ok]
    top = cand[s >= np.percentile(s, 60)]
    return tuple(int(v) for v in np.median(top[:, :3], axis=0)) + (255,)


GREEN = crest_green(SRC)


def disc_geometry(img):
    al = np.asarray(img)[:, :, 3] > 0
    widths = al.sum(axis=1)
    rows = np.where(widths >= widths.max() * 0.98)[0]
    cy = float(rows.mean())
    xs = np.where(al[int(cy)])[0]
    cx = (xs.min() + xs.max()) / 2.0
    R = (xs.max() - xs.min() + 1) / 2.0
    return cx, cy, R


def composite_under(src, layer, ox, oy, size):
    """Place src 1:1 at (ox, oy); ribbon only where src alpha == 0."""
    out = np.asarray(layer).copy()
    s = np.asarray(src)
    h, w = s.shape[:2]
    reg = out[oy : oy + h, ox : ox + w]
    m = s[:, :, 3] > 0
    reg[m] = s[m]
    out[oy : oy + h, ox : ox + w] = reg
    return Image.fromarray(out, "RGBA")


def check(src, out, ox, oy, name):
    s = np.asarray(src)
    o = np.asarray(out)[oy : oy + s.shape[0], ox : ox + s.shape[1]]
    m = s[:, :, 3] > 0
    diff = int((s[m] != o[m]).any(axis=1).sum())
    print(f"{name}: differing bird/disc pixels = {diff} of {int(m.sum())}")
    assert diff == 0


def arc_text(layer, cx, cy, r, fs, span_center=90.0):
    font = ImageFont.truetype(FONT, fs)
    sw = max(2, int(fs * 0.09))
    advs = [font.getlength(c) + fs * 0.04 for c in TEXT]
    total = sum(advs)
    pos = 0.0
    for c, adv in zip(TEXT, advs):
        mid = pos + adv / 2
        pos += adv
        t = span_center + math.degrees((total / 2 - mid) / r)
        if c == " ":
            continue
        tile = Image.new("RGBA", (fs * 3, fs * 3), (0, 0, 0, 0))
        d = ImageDraw.Draw(tile)
        d.text(
            (fs * 1.5, fs * 1.5),
            c,
            font=font,
            anchor="mm",
            fill=WHITE,
            stroke_width=sw,
            stroke_fill=BROWN,
        )
        tile = tile.rotate(90.0 - t, resample=Image.BICUBIC)
        x = cx + r * math.cos(math.radians(t))
        y = cy + r * math.sin(math.radians(t))
        layer.alpha_composite(tile, (int(round(x - fs * 1.5)), int(round(y - fs * 1.5))))


def round_logo():
    w, h = SRC.size
    cx, cy, R = disc_geometry(SRC)
    a0, a1 = 22.0, 158.0  # ~136 degrees of the bottom, concentric with the disc
    al = np.asarray(SRC)[:, :, 3] > 0
    yy, xx = np.nonzero(al)
    ang = np.degrees(np.arctan2(yy - cy, xx - cx))
    rad = np.hypot(xx - cx, yy - cy)
    sel = (ang > a0 - 3) & (ang < a1 + 3)
    ri = max(R, rad[sel].max() if sel.any() else R) + 2
    t = 0.26 * R
    ro = ri + t
    m = 8
    xmin = int(math.floor(min(0, cx - ro - m)))
    xmax = int(math.ceil(max(w, cx + ro + m)))
    ymax = int(math.ceil(max(h, cy + ro + m)))
    pad = 36
    ox, oy = -xmin + pad, pad
    W, H = xmax - xmin + 2 * pad, ymax + 2 * pad
    lay = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    ccx, ccy = (cx + ox) * S, (cy + oy) * S
    steps = 200

    def band(r0, r1, b0, b1):
        pts = []
        for i in range(steps + 1):
            th = math.radians(b0 + (b1 - b0) * i / steps)
            pts.append((ccx + r1 * S * math.cos(th), ccy + r1 * S * math.sin(th)))
        for i in range(steps, -1, -1):
            th = math.radians(b0 + (b1 - b0) * i / steps)
            pts.append((ccx + r0 * S * math.cos(th), ccy + r0 * S * math.sin(th)))
        return pts

    ow = 5  # outline width, px
    # outline = same shape grown by the outline width (radial cut ends), then solid fill
    d.polygon(band(ri - ow, ro + ow, a0 - 0.0, a1 + 0.0), fill=BROWN)
    d.polygon(band(ri, ro, a0 + math.degrees(ow / ro), a1 - math.degrees(ow / ro)), fill=GREEN)
    arc_text(lay, ccx, ccy, (ri + t / 2) * S, int(t * 0.64 * S))
    lay = lay.resize((W, H), Image.LANCZOS)
    out = composite_under(SRC, lay, ox, oy, (W, H))
    check(SRC, out, ox, oy, "logo")
    return out


def bar_logo():
    w, h = BAR.size
    al = np.asarray(BAR)[:, :, 3] > 0
    ys, xs = np.nonzero(al)
    x0, x1, yb = xs.min(), xs.max() + 1, ys.max() + 1
    bh = 150
    top = yb - 6
    H = top + bh + 6
    W = w
    lay = Image.new("RGBA", (W * S, H * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    box = [x0 * S, top * S, x1 * S, (top + bh) * S]
    d.rounded_rectangle(box, radius=bh * S // 2, fill=GREEN, outline=BROWN, width=5 * S)
    fs = int(bh * 0.62 * S)
    font = ImageFont.truetype(FONT, fs)
    while font.getlength(TEXT) > (x1 - x0) * S * 0.78 and fs > 10:
        fs -= 2
        font = ImageFont.truetype(FONT, fs)
    d.text(
        ((x0 + x1) / 2 * S, (top + bh / 2) * S),
        TEXT,
        font=font,
        anchor="mm",
        fill=WHITE,
        stroke_width=max(2, int(fs * 0.09)),
        stroke_fill=BROWN,
    )
    lay = lay.resize((W, H), Image.LANCZOS)
    out = composite_under(BAR, lay, 0, 0, (W, H))
    check(BAR, out, 0, 0, "logo-bar")
    return out


def favicon():
    w, h = SRC.size
    s = int(max(w, h) * 1.08)
    sq = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    sq.paste(SRC, ((s - w) // 2, (s - h) // 2))
    return sq.resize((64, 64), Image.LANCZOS)  # unavoidable downscale, favicon only


def svg(img, name):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    w, h = img.size
    with open(name, "w") as f:
        f.write(
            f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
            f'<image width="{w}" height="{h}" xlink:href="data:image/png;base64,{b64}"/></svg>\n'
        )


logo = round_logo()
logo.save("fig.png")
logo.save("logo.png")
svg(logo, "logo.svg")
bar = bar_logo()
bar.save("logo-bar.png")
svg(bar, "logo-bar.svg")
fav = favicon()
fav.save("favicon.png")
svg(fav, "favicon.svg")

fig = plt.figure(figsize=(254 / 25.4, 143 / 25.4))
ax = fig.add_axes([0, 0, 1, 1])
ax.imshow(np.asarray(logo), interpolation="nearest")
ax.axis("off")
fig.savefig("fig.pdf", transparent=True)
