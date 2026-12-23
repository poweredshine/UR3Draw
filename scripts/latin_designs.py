"""Latin letters as glyph designs (`GlyphDesign`, one SVG per stroke), for the stroke network and the agent tools.

Usage (repository root):
  .venv/bin/python scripts/latin_designs.py skeleton CHARS --out DIR
  .venv/bin/python scripts/latin_designs.py hershey CHARS --out DIR [--font futural] [--width 0.1]
  .venv/bin/python scripts/latin_designs.py text "Hello|world" --out DIR [--font futural] [--width 0.12] [--line-gap 1.8]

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
- `text`: words and lines as one design written to DIR itself: the Hershey strokes of each line placed by the font's
  advance widths on one baseline (so capitals, x-height letters and descenders keep their sizes), lines `--line-gap`
  cap heights apart, the pen `--width` cap heights wide, every stroke in reading order. `stroke_net_eval.py
  --em-mm` sets the design's longer side on the 100 mm canvas, so a longer text gets smaller letters.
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


def polyline_design(polylines: list[np.ndarray], width_units: float, char: str, source: str) -> GlyphDesign:
    """A design from pen-down polylines in font units (y down): the union's bounding box, grown by the pen, mapped to
    the em box (longer side 1, centred); each polyline one stroke, swept by a round pen of `width_units`."""
    points = np.concatenate(polylines)
    low = points.min(axis=0) - width_units
    high = points.max(axis=0) + width_units
    em = float((high - low).max())
    centre = (low + high) / 2.0
    strokes = []
    for k, p in enumerate(polylines):
        median = resample((p - centre) / em + 0.5, MEDIAN_STEP_EM)
        strokes.append(StrokeSvg(outline=swept_outline(median, width_units / em), median=median,
                                 label=f"{source}:{char}#{k}"))
    return GlyphDesign(char=char, source=source, strokes=tuple(strokes))


def hershey_polylines(font, text: str) -> list[np.ndarray]:
    return [np.asarray(s, dtype=float) for s in font.strokes_for_text(text) if len(s) >= 1]


def hershey_design(c: str, font, font_name: str, width: float) -> GlyphDesign:
    polylines = hershey_polylines(font, c)
    if not polylines:
        raise ValueError(f"no strokes for {c!r} in {font_name}")
    points = np.concatenate(polylines)
    w = width * float((points.max(axis=0) - points.min(axis=0)).max())
    return polyline_design(polylines, w, c, f"hershey:{font_name}")


def text_design(text: str, font, font_name: str, width: float, line_gap: float) -> GlyphDesign:
    """Words and lines on one shared baseline: the font's own advance widths within a line, `|` or a newline starts
    the next line `line_gap` cap heights lower; the pen is `width` cap heights wide. Strokes in reading order."""
    cap = float(font.render_options["base_line"] - font.render_options["cap_line"])
    polylines = []
    for i, line in enumerate(text.replace("|", "\n").split("\n")):
        for p in hershey_polylines(font, line):
            polylines.append(p + np.array([0.0, i * line_gap * cap]))
    if not polylines:
        raise ValueError(f"no strokes for {text!r} in {font_name}")
    return polyline_design(polylines, width * cap, text.replace("\n", "|"), f"hershey:{font_name}")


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
    q = sub.add_parser("text")
    q.add_argument("text", help="words; | or a newline starts a new line")
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--font", default="futural")
    q.add_argument("--width", type=float, default=0.12, help="pen diameter over the cap height")
    q.add_argument("--line-gap", type=float, default=1.8, help="baseline to baseline, cap heights")
    a = p.parse_args()
    preview = DesignPreview(PREVIEW_PX)
    if a.command == "text":
        from HersheyFonts import HersheyFonts
        font = HersheyFonts()
        font.load_default_font(a.font)
        design = text_design(a.text, font, a.font, a.width, a.line_gap)
        design.save(a.out)
        preview.render(design, None)[0].save(a.out / "preview.png")
        print(f"{a.out}  {len(design.strokes)} strokes  ({design.char})")
        return
    if a.command == "skeleton":
        reader = FontCatalog(DATA).reader("lxgw_wenkai")
        skeleton = SkeletonGlyph(EM_MM, ORIGIN_MM, PX_PER_MM)
        make = lambda c: skeleton_design(c, reader, skeleton)  # noqa: E731
    else:
        from HersheyFonts import HersheyFonts
        font = HersheyFonts()
        font.load_default_font(a.font)
        make = lambda c: hershey_design(c, font, a.font, a.width)  # noqa: E731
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
