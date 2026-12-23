"""Text to a video of the simulated UR3 writing it, in one command: the three steps of the Latin writing pipeline.

Usage (repository root):
  MUJOCO_GL=egl .venv/bin/python scripts/latin_write.py "Hello world" --out runs/latin/write/hello_world \
      [--font futural] [--em-mm 90] [--slow 2] [--frame-every 1] [--twist fixed] [--net models/stroke_net_smp3c/net_best.pt]

1. `latin_designs.py text`: the text as one glyph design (Hershey single-line strokes on one baseline; `|` starts a
   new line) in `<out>/design/`;
2. `stroke_net_eval.py`: the stroke network's brush rows for the design, the text's longer side `--em-mm` on the
   100 mm canvas, in `<out>/eval/` (`eval.json`, `sheet.png`, `rows/design_net.npy`);
3. `latin_arm_run.py`: the rows on the simulated UR3, centred on the paper, in `<out>/arm/` (`run.mp4`,
   `paper_raster.png`, `summary.json`).
Each step runs as its own process with this interpreter (`MUJOCO_GL` passed to step 3 only); any extra arguments after `--` go to `latin_arm_run.py`.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NET = "models/stroke_net_smp3c/net_best.pt"


def run(args: list[str], render: bool = False) -> None:
    """One step as its own process; `MUJOCO_GL` only for the step that renders (the arm run): the design and network
    steps load no renderer."""
    env = dict(os.environ)
    if not render:
        env.pop("MUJOCO_GL", None)
    print("$", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=REPO, env=env, check=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("text", help="words; | starts a new line")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--font", default="futural", help="Hershey font: futural (sans), scripts (cursive), rowmans, ...")
    p.add_argument("--width", type=float, default=0.12, help="pen diameter over the cap height")
    p.add_argument("--em-mm", type=float, default=90.0, help="the text's longer side on the paper, mm (at most ~95)")
    p.add_argument("--net", default=NET)
    p.add_argument("--slow", type=int, default=1, help="write N times slower")
    p.add_argument("--frame-every", type=int, default=3, help="video: one frame every N rows")
    p.add_argument("--device", default="cuda", help="the stroke network's device (cuda, or cpu without a GPU)")
    p.add_argument("--twist", choices=("fixed", "net"), default="fixed")
    a, extra = p.parse_known_args()
    extra = [x for x in extra if x != "--"]
    out = a.out.resolve()
    design = out / "design"
    run(["scripts/latin_designs.py", "text", a.text, "--out", str(design), "--font", a.font,
         "--width", str(a.width)])
    run(["scripts/stroke_net_eval.py", "--net", a.net, "--out", str(out / "eval"), "--design", str(design),
         "--em-mm", str(a.em_mm), "--device", a.device])
    run(["scripts/latin_arm_run.py", "--rows", str(out / "eval/rows/design_net.npy"), "--out", str(out / "arm"),
         "--slow", str(a.slow), "--frame-every", str(a.frame_every), "--twist", a.twist, "--title", a.text.replace("|", " / "), *extra], render=True)
    print(f"video: {out / 'arm/run.mp4'}")


if __name__ == "__main__":
    main()
