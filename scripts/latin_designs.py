"""Latin letters as glyph designs (`GlyphDesign`, one SVG per stroke), for the stroke network and the agent tools.

Usage (repository root):
  .venv/bin/python scripts/latin_designs.py skeleton CHARS --out DIR
  .venv/bin/python scripts/latin_designs.py hershey CHARS --out DIR [--font futural] [--width 0.1]

Writes one design directory per character, `DIR/<name>/` with `design.json`, `stroke_NN.svg` and `preview.png`
(`DesignPreview`); `<name>` is the letter with `_up` / `_lo` for capitals / small letters (macOS folders ignore case),
otherwise its Unicode code point (`u0026` for &). Each design goes to `scripts/stroke_net_eval.py --design` and to
`scripts/glyph_design.py preview / edit / order` like the hanzi designs.

- `skeleton` (the baseline, as the evaluation set "other" of `eval_sets.py`): the LXGW WenKai outline of the letter
  filled over the em box and split into strokes by `SkeletonGlyph`. Stroke count, order and direction come from the
  skeleton, not from handwriting, and a letter often falls into several short strokes.
- `hershey`: the letter of a Hershey single-line font (the `Hershey-Fonts` package; `futural` simplex sans by
  default, `scripts` / `scriptc` cursive, `rowmans` roman). Each pen-down polyline of the font is one stroke, in the
  font's drawing order and direction; its median is the polyline, its outline the polyline swept by a round pen of
  `--width` times the letter's longer side (so the width is the same for every letter once `StrokeSequence` scales the
  letter to the em box). A stroke whose swept region has holes (o, closed bowls) keeps them: each hole is joined to the
  outer contour by a zero-width cut, so the single ring of `StrokeSvg` fills to the ring with the nonzero rule.
  The Hershey order and direction are a plotter's; check and fix them with `glyph_design.py edit --reverse` and
  `order`.
"""

import argparse
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from skimage.measure import find_contours

from glyph_sources.font_catalog import FontCatalog
from glyph_sources.ring_raster import RingRasterizer
from ur3_draw.brush_learning.norm_mask import CANVAS_MM, EM_MM, PX_PER_MM
from ur3_draw.brush_learning.skeleton_glyph import SkeletonGlyph
from ur3_draw.glyph_design.design_preview import DesignPreview
from ur3_draw.glyph_design.glyph_design import GlyphDesign
from ur3_draw.glyph_design.stroke_svg import StrokeSvg

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data/glyph_sources"
ORIGIN_MM: float = (CANVAS_MM - EM_MM) / 2.0
SWEEP_PX: int = 1000  # raster side of the swept stroke region
PREVIEW_PX: int = 600
MEDIAN_STEP_EM: float = 0.01


def folder_name(c: str) -> str:
    if c.isascii() and c.isalpha():
        return f"{c}_{'up' if c.isupper() else 'lo'}"
    if c.isascii() and c.isdigit():
        return c
    return f"u{ord(c):04x}"


def skeleton_design(c: str, reader, skeleton: SkeletonGlyph) -> GlyphDesign:
    side = int(round(CANVAS_MM * PX_PER_MM))
    em_px, o = int(round(EM_MM * PX_PER_MM)), int(round(ORIGIN_MM * PX_PER_MM))
    mask = np.zeros((side, side), dtype=bool)
    mask[o:o + em_px, o:o + em_px] = RingRasterizer(em_px).mask(reader.outline(c).rings)
    glyph = skeleton.glyph(c, mask)
    return GlyphDesign(char=c, source="skeleton:lxgw_wenkai", strokes=tuple(
        StrokeSvg(outline=s.outline, median=s.median, label=f"skeleton:{c}#{k}") for k, s in enumerate(glyph.strokes)))


def resample(points: np.ndarray, step: float) -> np.ndarray:
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-9])
    points = points[keep]
    if len(points) < 2:
        return np.repeat(points, 2, axis=0) + np.array([[0.0, 0.0], [step, 0.0]])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    t = np.linspace(0.0, s[-1], max(2, int(np.ceil(s[-1] / step)) + 1))
    return np.stack([np.interp(t, s, points[:, 0]), np.interp(t, s, points[:, 1])], axis=1)


def keyhole(contours: list[np.ndarray]) -> np.ndarray:
    """One ring: the longest contour with every other contour spliced in through a zero-width cut at their nearest
    points; the inner contour is walked in the other sense, so the nonzero rule leaves it empty."""
    contours = sorted(contours, key=len, reverse=True)
    ring = contours[0][:-1]
    for hole in contours[1:]:
        hole = hole[:-1]
        d = np.linalg.norm(ring[:, None, :] - hole[None, :, :], axis=2)
        i, j = np.unravel_index(int(np.argmin(d)), d.shape)
        loop = np.concatenate([hole[j:], hole[:j + 1]])
        ring = np.concatenate([ring[:i + 1], loop, ring[i:]])
    return ring


def swept_outline(median: np.ndarray, width: float) -> np.ndarray:
    """The region a round pen of diameter `width` sweeps along `median` (em), as one ring in em."""
    margin = width
    low = median.min(axis=0) - margin
    span = float((median.max(axis=0) + margin - low).max())
    scale = SWEEP_PX / span
    image = Image.new("L", (SWEEP_PX + 2, SWEEP_PX + 2), 0)
    draw = ImageDraw.Draw(image)
    px = (median - low) * scale + 1.0
    r = width * scale / 2.0
    draw.line([tuple(p) for p in px], fill=255, width=max(1, int(round(2 * r))), joint="curve")
    for x, y in px:
        draw.ellipse([x - r, y - r, x + r, y + r], fill=255)
    region = np.asarray(image) > 127
    contours = [c for c in find_contours(np.pad(region, 1).astype(float), 0.5) if len(c) >= 4]
    ring = keyhole(contours) - 1.0  # undo the padding
    return (ring[:, ::-1] - 1.0) / scale + low  # (row, col) -> (x, y), undo the 1 px border


def hershey_design(c: str, font, font_name: str, width: float, y_range: tuple[float, float]) -> GlyphDesign:
    polylines = [np.asarray(s, dtype=float) for s in font.strokes_for_text(c) if len(s) >= 1]
    if not polylines:
        raise ValueError(f"no strokes for {c!r} in {font_name}")
    points = np.concatenate(polylines)
    y0, y1 = y_range
    em = y1 - y0
    x_mid = (points[:, 0].min() + points[:, 0].max()) / 2.0
    strokes_em = [np.stack([(p[:, 0] - x_mid) / em + 0.5, (p[:, 1] - y0) / em], axis=1) for p in polylines]
    all_em = np.concatenate(strokes_em)
    w = width * float((all_em.max(axis=0) - all_em.min(axis=0)).max())
    strokes = []
    for k, m in enumerate(strokes_em):
        median = resample(m, MEDIAN_STEP_EM)
        strokes.append(StrokeSvg(outline=swept_outline(median, w), median=median, label=f"hershey:{font_name}:{c}#{k}"))
    return GlyphDesign(char=c, source=f"hershey:{font_name}", strokes=tuple(strokes))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("skeleton")
    q.add_argument("chars")
    q.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("hershey")
    q.add_argument("chars")
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--font", default="futural")
    q.add_argument("--width", type=float, default=0.1, help="pen diameter over the letter's longer side")
    a = p.parse_args()
    if a.command == "skeleton":
        reader = FontCatalog(DATA).reader("lxgw_wenkai")
        skeleton = SkeletonGlyph(EM_MM, ORIGIN_MM, PX_PER_MM)
        make = lambda c: skeleton_design(c, reader, skeleton)  # noqa: E731
    else:
        from HersheyFonts import HersheyFonts
        font = HersheyFonts()
        font.load_default_font(a.font)
        ys = [y for ch in "AZaz0gjpqyb" for s in font.strokes_for_text(ch) for _, y in s]
        y_range = (float(min(ys)), float(max(ys)))
        make = lambda c: hershey_design(c, font, a.font, a.width, y_range)  # noqa: E731
    preview = DesignPreview(PREVIEW_PX)
    for c in a.chars:
        if c.isspace():
            continue
        design = make(c)
        directory = a.out / folder_name(c)
        design.save(directory)
        preview.render(design, None)[0].save(directory / "preview.png")
        name = unicodedata.name(c, c)
        print(f"{directory.name:8s} {len(design.strokes):2d} strokes  ({name})")


if __name__ == "__main__":
    main()
