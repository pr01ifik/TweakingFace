#!/usr/bin/env python3
"""TweakingFace app icon: a "hugging face" emoji turned demon (original artwork).

Purple devil face with horns, angled brows and a wicked grin, with two open
hands held up in front like the hugging emoji. Glossy emoji-style shading.

Run from the repository root:
    ~/.local/bin/uv run --with pillow --with numpy python assets/icon/make_icon.py
"""
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT = Path(__file__).resolve().parent / "icon_1024.png"
S = 2048
FINAL = 1024
CX, CY, R = S * 0.5, S * 0.47, S * 0.31

import os
VARIANT = os.environ.get("VARIANT", "purple")
PAL = {
    "gold":   dict(face=((255, 228, 110), (240, 170, 0)), outline=(150, 92, 0, 255),
                   horn=((255, 90, 96), (170, 18, 30)), hand=((255, 232, 120), (238, 172, 10))),
    "purple": dict(face=((196, 120, 250), (108, 42, 172)), outline=(60, 16, 96, 255),
                   horn=((255, 90, 96), (170, 18, 30)), hand=((204, 130, 252), (116, 48, 180))),
}[VARIANT]
OUTLINE = PAL["outline"]
INK = (58, 30, 8, 255) if VARIANT == "gold" else (40, 6, 52, 255)

ys, xs = np.mgrid[0:S, 0:S].astype(np.float32)


def layer():
    return Image.new("RGBA", (S, S), (0, 0, 0, 0))


def radial(center, radius, c_in, c_out, mask):
    d = np.sqrt((xs - center[0]) ** 2 + (ys - center[1]) ** 2) / radius
    t = np.clip(d, 0, 1)[..., None]
    rgb = np.array(c_in, np.float32) * (1 - t) + np.array(c_out, np.float32) * t
    return Image.fromarray(np.dstack([rgb, np.asarray(mask, np.float32)]).astype(np.uint8), "RGBA")


def bez(p0, p1, p2, n=200):
    return [((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0],
             (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1])
            for t in (i / n for i in range(n + 1))]


def stroke(d, pts, w, col):
    r = w / 2
    for x, y in pts:
        d.ellipse([x - r, y - r, x + r, y + r], fill=col)


def capsule(d, a, b, w, col):
    n = max(2, int(math.dist(a, b) / (w * 0.15)))
    stroke(d, [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n + 1)], w, col)


def shaded(mask, light_c, dark_c, hl_center, hl_radius, outline_px=0):
    out = layer()
    if outline_px:
        rim = mask.filter(ImageFilter.MaxFilter(outline_px | 1))
        out.paste(Image.new("RGBA", (S, S), OUTLINE), (0, 0), rim)
    out.alpha_composite(radial(hl_center, hl_radius, light_c, dark_c, mask))
    return out


def background():
    m = Image.new("L", (S, S), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, S - 1, S - 1], radius=int(S * 0.225), fill=255)
    bg = radial((S * 0.25, S * 0.15), S * 1.2, (88, 40, 150), (18, 8, 36), m)
    glow = Image.new("L", (S, S), 0)
    ImageDraw.Draw(glow).ellipse([CX - R * 1.3, CY - R * 1.3, CX + R * 1.3, CY + R * 1.3], fill=70)
    glow = glow.filter(ImageFilter.GaussianBlur(R * 0.35))
    red = Image.new("RGBA", (S, S), (255, 120, 60, 0))
    red.putalpha(Image.fromarray((np.asarray(glow, np.float32) * np.asarray(m) / 255).astype(np.uint8)))
    bg.alpha_composite(red)
    return bg


def horns():
    lay = layer()
    for side in (-1, 1):
        m = Image.new("L", (S, S), 0)
        base_l = (CX + side * R * 0.30, CY - R * 0.80)
        base_r = (CX + side * R * 0.82, CY - R * 0.42)
        tip = (CX + side * R * 0.98, CY - R * 1.30)
        outer = bez(base_r, (CX + side * R * 1.10, CY - R * 0.85), tip, 120)
        inner = bez(tip, (CX + side * R * 0.62, CY - R * 1.05), base_l, 120)
        ImageDraw.Draw(m).polygon(outer + inner, fill=255)
        lay.alpha_composite(shaded(m, *PAL["horn"],
                                   (CX + side * R * 0.70, CY - R * 1.05), R * 0.55, outline_px=31))
    return lay


def face():
    m = Image.new("L", (S, S), 0)
    ImageDraw.Draw(m).ellipse([CX - R, CY - R, CX + R, CY + R], fill=255)
    f = shaded(m, *PAL["face"], (CX - R * 0.30, CY - R * 0.40), R * 1.55, outline_px=31)
    hl = Image.new("L", (S, S), 0)
    ImageDraw.Draw(hl).ellipse([CX - R * 0.62, CY - R * 0.90, CX + R * 0.30, CY - R * 0.42], fill=90)
    hl = hl.filter(ImageFilter.GaussianBlur(R * 0.10))
    white = Image.new("RGBA", (S, S), (255, 255, 255, 0))
    white.putalpha(hl)
    f.alpha_composite(white)
    return f


def features(img):
    """Mischievous (not scary): arched brows, one raised, big shiny eyes, cheeks."""
    d = ImageDraw.Draw(img)
    left = bez((CX - R * 0.62, CY - R * 0.40), (CX - R * 0.42, CY - R * 0.80), (CX - R * 0.14, CY - R * 0.46), 140)
    right = bez((CX + R * 0.14, CY - R * 0.40), (CX + R * 0.40, CY - R * 0.56), (CX + R * 0.64, CY - R * 0.50), 140)
    stroke(d, left, R * 0.085, INK)
    stroke(d, right, R * 0.085, INK)
    for side in (-1, 1):
        ex, ey = CX + side * R * 0.34, CY - R * 0.16
        d.ellipse([ex - R * 0.10, ey - R * 0.15, ex + R * 0.10, ey + R * 0.15], fill=INK)
        d.ellipse([ex + R * 0.0, ey - R * 0.10, ex + R * 0.07, ey - R * 0.03], fill=(255, 255, 255, 255))
        d.ellipse([ex - R * 0.06, ey + R * 0.03, ex - R * 0.025, ey + R * 0.065], fill=(255, 255, 255, 200))
    for side in (-1, 1):
        ch = Image.new("L", (S, S), 0)
        ImageDraw.Draw(ch).ellipse([CX + side * R * 0.64 - R * 0.16, CY + R * 0.14,
                                    CX + side * R * 0.64 + R * 0.16, CY + R * 0.32], fill=120)
        ch = ch.filter(ImageFilter.GaussianBlur(R * 0.04))
        pink = Image.new("RGBA", (S, S), (255, 110, 120, 0))
        pink.putalpha(ch)
        img.alpha_composite(pink)
    lc, rc = (CX - R * 0.62, CY + R * 0.14), (CX + R * 0.62, CY + R * 0.14)
    top = bez(lc, (CX, CY + R * 0.36), rc, 200)
    bot = bez(rc, (CX, CY + R * 1.02), lc, 200)
    mouth = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mouth).polygon(top + bot, fill=255)
    inner = Image.new("RGBA", (S, S), (58, 6, 30, 255))
    tongue = Image.new("L", (S, S), 0)
    ImageDraw.Draw(tongue).ellipse([CX - R * 0.28, CY + R * 0.52, CX + R * 0.28, CY + R * 0.92], fill=255)
    inner.paste(Image.new("RGBA", (S, S), (214, 52, 82, 255)), (0, 0), tongue)
    teeth = Image.new("L", (S, S), 0)
    td = ImageDraw.Draw(teeth)
    td.polygon(top + [(x, y + R * 0.13) for x, y in reversed(top)], fill=255)
    for side in (-1, 1):
        fx, fy = CX + side * R * 0.30, CY + R * 0.30
        td.polygon([(fx - R * 0.07, fy), (fx + R * 0.07, fy), (fx, fy + R * 0.22)], fill=255)
    inner.paste(Image.new("RGBA", (S, S), (250, 246, 240, 255)), (0, 0), teeth)
    inner.putalpha(mouth)
    img.paste(Image.new("RGBA", (S, S), INK), (0, 0), mouth.filter(ImageFilter.MaxFilter(21)))
    img.alpha_composite(inner)


def hand(side):
    """Open hand raised in a hug, palm toward viewer, fingers fanned up and out."""
    m = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(m)
    px, py = CX + side * R * 0.72, CY + R * 0.84
    pr = R * 0.30
    d.ellipse([px - pr, py - pr * 0.85, px + pr, py + pr * 0.85], fill=255)
    fw = R * 0.15
    for i, ang in enumerate((-40, -15, 10, 34)):
        a = math.radians((ang + 12) * side)
        length = R * (0.36 if i in (1, 2) else 0.30)
        bx, by = px + math.sin(a) * pr * 0.55, py - math.cos(a) * pr * 0.55
        capsule(d, (bx, by), (bx + math.sin(a) * length, by - math.cos(a) * length), fw, 255)
    tb = (px - side * pr * 0.60, py + pr * 0.10)
    capsule(d, tb, (tb[0] - side * R * 0.26, tb[1] - R * 0.12), fw * 1.05, 255)
    h = shaded(m, *PAL["hand"], (px - side * R * 0.05, py - R * 0.30), R * 0.70, outline_px=27)
    return h


def shadow_of(img, blur, alpha=150, dy=0):
    a = np.asarray(img.split()[3], np.float32) * alpha / 255
    sh = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    sh.putalpha(Image.fromarray(a.astype(np.uint8)).filter(ImageFilter.GaussianBlur(blur)))
    return sh.transform(sh.size, Image.AFFINE, (1, 0, 0, 0, 1, -dy))


def build():
    img = background()
    fc = face()
    features(fc)
    body = layer()
    body.alpha_composite(horns())
    body.alpha_composite(fc)
    hands = layer()
    hands.alpha_composite(hand(-1))
    hands.alpha_composite(hand(1))
    img.alpha_composite(shadow_of(body, 30, 170, dy=int(R * 0.06)))
    img.alpha_composite(body)
    img.alpha_composite(shadow_of(hands, 18, 150, dy=int(R * 0.04)))
    img.alpha_composite(hands)
    return img


if __name__ == "__main__":
    out = OUT if VARIANT == "purple" else OUT.with_name(f"icon_1024_{VARIANT}.png")
    build().resize((FINAL, FINAL), Image.LANCZOS).save(out)
    OUT = out
    print("wrote", OUT)
