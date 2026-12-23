"""The UR3 in MuJoCo writing one row file of the stroke network (a Latin text design) on the sheet, with a video and
the arm's reach and limit report.

Usage (repository root):
  MUJOCO_GL=egl .venv/bin/python scripts/latin_arm_run.py --rows runs/latin/eval_text/rows/Hello_net.npy \
      --out runs/latin/arm/Hello [--frame-every 3] [--weight 1.0] [--initial 0 0 0]

- Rows: the 6-axis rows `scripts/stroke_net_eval.py` writes (`<out>/rows/<design>_net.npy`: canvas mm on the 100 mm
  canvas, depth mm below the paper top, twist and lean), the strokes and the air moves between them in order.
  Pressed depths are scaled by `--weight`, as in `brush_sheet_run.py`. The network's rows turn the twist up to 45° a
  row in the air between strokes (`GlyphWriter`), faster than the real rig's 2.5 rad/s joint speed at 20 Hz; rows are
  inserted where the twist changes by more than `--max-twist-step-deg` (5°: 1.75 rad/s).
- `--twist fixed` (default): the handle keeps one angle for the whole text (twist 0, the canvas's pen yaw), as the
  real-arm plans do by default; the network's twist turns the handle before every stroke to bring the bristle tip
  back to a fresh brush's and adds up over a text (Hello|world: 857°), more than the real wrist's cables allow. On the
  brush model alone (`GpuBrushStepper`, whole-text IoU): Hello 0.954 -> 0.893, Hello|world 0.945 -> 0.850, cursive
  Hello 0.938 -> 0.911. `--twist net` keeps the network's twist.
- Scene: the sheet pipeline's workcell (`SheetSession`: `configs/brush_dragged_lean.json`, the ink station,
  `configs/canvas_sheet.json`), the paper at `--initial` (dx mm, dy mm, dtheta deg) from its nominal pose and kept
  still. The controller is given the paper's true pose (no camera survey): this run asks whether the arm reaches and
  follows the rows, not whether the cameras locate the paper (`brush_sheet_run.py` does that).
- Placement: `--place center` (default) puts the 100 mm canvas in the middle of the paper, `--place corner` in the
  first cell of the sheet layout (`SheetLayout`, 70 mm em); mapped to the world by `GlyphFrame` (canvas x along paper
  u). The text is centred on the canvas (`StrokeSequence`), so on the paper too.
- Speed: `--slow N` splits every row-to-row move into N equal moves (the same path, N times the rows at 20 Hz, so N
  times the robot time); the video shows every `--frame-every`-th row at `--fps`.
- Motion: `SheetWriter.start` 12 cm above the first row, then every row as one IK target and servo step
  (`SheetWriter.run`), the rows' own air moves between strokes; finally a lift.

Writes to `--out`:
- `run.mp4`: three views side by side, every `--frame-every` rows at `--fps`: `cam_high` (640 x 360), the wrist
  camera (640 x 360) and the ink on the paper seen from above (the 100 mm canvas and `CROP_MM` around it, 360 x 360, as the top-down panel of
  `brush_episode_video.py`);
- `paper_raster.png`: the ink on the paper;
- `summary.json`: rows, IK rows that did not converge, the tip error on pressed rows (simulated tool-tip site against
  the IK target, mm: mean, p95, max), and the rig limits over the run (`LimitMonitor.measure` at `CONTROL_DT`: joint
  and tip speed, elbow bend, wrist axis; counts of steps below the real rig's minimum and in its warning band).
The video is encoded by the ffmpeg of the BURGER LeRobot export when present, else by `ffmpeg` on the PATH.
"""

import argparse
import json
import math
import shutil
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ur3_draw.brush_pipeline.glyph_frame import GlyphFrame
from ur3_draw.brush_pipeline.sheet_layout import VERTICAL_RL, LayoutSpec, SheetLayout
from ur3_draw.brush_pipeline.sheet_session import SheetSession
from ur3_draw.brush_pipeline.sheet_writer import WRITE
from ur3_draw.runtime.drawing_env import CAM_HIGH, WRIST_CAMERA
from ur3_draw.runtime.paper_sheet import SheetPose
from ur3_draw.scene.workcell_layout import REPOSITORY_ROOT as REPO

BRUSH: str = "configs/brush_dragged_lean.json"
STATION: str = "configs/ink_station.json"
CANVAS: str = "configs/canvas_sheet.json"
EM_MM: float = 70.0
CANVAS_MM: float = 100.0
CONTROL_DT: float = 0.05  # s, 20 Hz control
START_HEIGHT: float = 0.12  # m above the paper top


def slow_down(rows: np.ndarray, factor: int) -> np.ndarray:
    """Every row-to-row move split into `factor` equal moves: the same path at 1 / `factor` of the speed."""
    if factor <= 1:
        return rows
    out = [rows[0]]
    for a, b in zip(rows[:-1], rows[1:]):
        out.extend(a + (b - a) * k / factor for k in range(1, factor + 1))
    return np.array(out)


def limit_twist_steps(rows: np.ndarray, max_step: float) -> np.ndarray:
    """Rows with linearly interpolated rows inserted wherever the twist (column 3, rad) changes by more than
    `max_step` from one row to the next, so that the wrist's last joint stays below the rig's joint speed."""
    out = [rows[0]]
    for a, b in zip(rows[:-1], rows[1:]):
        n = max(1, int(np.ceil(abs(b[3] - a[3]) / max_step)))
        out.extend(a + (b - a) * k / n for k in range(1, n + 1))
    return np.array(out)
PAPER_RGB: np.ndarray = np.array([247, 243, 232], dtype=np.uint8)  # as brush_episode_video.py
INK_RGB: np.ndarray = np.array([24, 22, 20], dtype=np.uint8)
PANEL: int = 360  # px, the top-down panel's side (the video height)
CROP_MM: float = 5.0  # margin of the top-down panel around the canvas
FFMPEG: Path = REPO / ("third_party/BURGER/.venv-lerobot-export/lib/python3.10/site-packages/imageio_ffmpeg/"
                       "binaries/ffmpeg-linux-x86_64-v9.0.2")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rows", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--frame-every", type=int, default=3)
    p.add_argument("--weight", type=float, default=1.0, help="scale of the pressed rows' depth")
    p.add_argument("--twist", choices=("fixed", "net"), default="fixed",
                   help="fixed: one handle angle for the whole text (twist 0); net: the network's twist")
    p.add_argument("--max-twist-step-deg", type=float, default=5.0,
                   help="twist change per row above which rows are inserted (0: rows as given)")
    p.add_argument("--title", default=None, help="the video caption's name (the rows file's name by default)")
    p.add_argument("--slow", type=int, default=1, help="write N times slower: each row move split into N")
    p.add_argument("--fps", type=int, default=30, help="video frame rate")
    p.add_argument("--place", choices=("center", "corner"), default="center",
                   help="center: the 100 mm canvas in the middle of the paper; corner: the sheet layout's first cell")
    p.add_argument("--initial", type=float, nargs=3, default=(0.0, 0.0, 0.0), help="mm, mm, deg")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    frames_dir = a.out / "frames"
    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir()
    t0 = time.perf_counter()
    rows = np.load(a.rows).astype(float)
    rows[:, 2] = np.where(rows[:, 2] > 0.0, rows[:, 2] * a.weight, rows[:, 2])
    given = len(rows)
    if a.twist == "fixed":
        rows[:, 3] = 0.0
    if a.max_twist_step_deg > 0.0:
        rows = limit_twist_steps(rows, math.radians(a.max_twist_step_deg))
    rows = slow_down(rows, a.slow)
    title = a.title if a.title is not None else a.rows.stem.removesuffix("_net")
    frame_count = [0]

    crop: list[tuple[int, int, int]] = []  # (row, col, side) of the canvas on the paper raster, set once placed

    def top_down() -> np.ndarray:
        mask = session.rig.ink.raster.mask()
        r0, c0, side = crop[0]
        cut = np.zeros((side, side), dtype=mask.dtype)
        a0, b0 = max(r0, 0), max(c0, 0)
        a1, b1 = min(r0 + side, mask.shape[0]), min(c0 + side, mask.shape[1])
        cut[a0 - r0:a1 - r0, b0 - c0:b1 - c0] = mask[a0:a1, b0:b1]
        rgb = np.where(cut[..., None] > 127, INK_RGB, PAPER_RGB).astype(np.uint8)
        return np.asarray(Image.fromarray(rgb).resize((PANEL, PANEL), Image.LANCZOS))

    def on_frame(row: int) -> None:
        cam = session.rig.renderer.render(session.data, CAM_HIGH)
        wrist = session.rig.renderer.render(session.data, WRIST_CAMERA)
        panels = [cam, wrist] + ([top_down()] if crop and cam.shape[0] == PANEL else [])
        image = Image.fromarray(np.concatenate(panels, axis=1))
        draw = ImageDraw.Draw(image)
        draw.rectangle([0, 0, 640, 22], fill=(0, 0, 0))
        draw.text((6, 5), f"UR3 brush (sim): {title}   step {row}   t = {row * CONTROL_DT:.1f} s", fill=(255, 255, 255))
        image.save(frames_dir / f"{frame_count[0]:06d}.png")
        frame_count[0] += 1

    initial = SheetPose(a.initial[0] / 1000.0, a.initial[1] / 1000.0, math.radians(a.initial[2]))
    session = SheetSession(REPO, BRUSH, STATION, CANVAS, 0.0, initial, a.frame_every, on_frame)
    rig, writer, cell = session.rig, session.writer, session.cell
    layout = SheetLayout(LayoutSpec(VERTICAL_RL, CANVAS_MM, EM_MM, (CANVAS_MM - EM_MM) / 2.0, 1.3 * EM_MM,
                                    1.25 * EM_MM, 1, (2.0, 2.0)),
                         (session.size_xy[1] * 1000.0, session.size_xy[0] * 1000.0))
    if a.place == "center":
        cell_uv = np.asarray(session.paper_size_uv, dtype=float) / 2.0 - CANVAS_MM / 2.0
    else:
        cell_uv = layout.cell(0)
    frame = GlyphFrame(cell_uv, session.sheet.pose, cell.paper_centre, session.size_xy, session.paper_top,
                       cell.canvas.pen_yaw, session.brush.max_depth * 1000.0)
    raster = session.rig.ink.raster
    corners = np.array([raster.world_to_px(frame.world_xy(np.array(c, dtype=float)))
                        for c in ((-CROP_MM, -CROP_MM), (CANVAS_MM + CROP_MM, -CROP_MM), (-CROP_MM, CANVAS_MM + CROP_MM),
                                  (CANVAS_MM + CROP_MM, CANVAS_MM + CROP_MM))])
    lo, hi = np.floor(corners.min(0)).astype(int), np.ceil(corners.max(0)).astype(int)
    crop.append((int(lo[0]), int(lo[1]), int(max(hi - lo))))
    targets = np.array([frame.tip(r) for r in rows])
    orientations = [frame.orientation(r) for r in rows]
    writer.phase = WRITE
    writer.start(np.array([targets[0][0], targets[0][1], cell.paper_top + START_HEIGHT]), orientations[0])
    writer.transit(targets[0], orientations[0])
    qadr = rig.scene.arm_scene.right.qpos_adr
    qs, tips, errors = [], [], []
    for k, (target, orientation) in enumerate(zip(targets, orientations)):
        writer.run(target[None], [orientation])
        tip = writer.tip()
        qs.append(rig.env.data.qpos[qadr].copy())
        tips.append(tip)
        if rows[k, 2] > 0.0:
            errors.append(float(np.linalg.norm(tip - target)) * 1000.0)
    writer.transit(np.array([targets[-1][0], targets[-1][1], cell.paper_top + START_HEIGHT]), orientations[-1])
    limits = rig.monitor.measure(np.array(qs), np.array(tips), CONTROL_DT)
    Image.fromarray(255 - rig.ink.raster.mask()).save(a.out / "paper_raster.png")
    e = np.array(errors) if errors else np.zeros(1)
    summary = {"rows_file": str(a.rows), "twist": a.twist, "slow": a.slow, "place": a.place,
               "robot_time_s": len(rows) * CONTROL_DT, "video_s": frame_count[0] / a.fps,
               "rows_given": given, "rows": len(rows), "pressed_rows": len(errors),
               "ik_unconverged": writer.unconverged,
               "tip_error_pressed_mm": {"mean": float(e.mean()), "p95": float(np.percentile(e, 95)),
                                        "max": float(e.max())},
               "limits": asdict(limits), "text_extent_mm": (rows[rows[:, 2] > 0, :2].max(0)
                                                            - rows[rows[:, 2] > 0, :2].min(0)).tolist(),
               "video_frames": frame_count[0], "wall_s": time.perf_counter() - t0}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    ffmpeg = str(FFMPEG) if FFMPEG.exists() else (shutil.which("ffmpeg") or "ffmpeg")
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", str(frames_dir / "%06d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(a.out / "run.mp4")],
                   check=True)
    shutil.rmtree(frames_dir)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
