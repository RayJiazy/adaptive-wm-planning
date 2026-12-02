"""Compact framework and recorded-trajectory animations for the README.

The scheduling animation illustrates execution order, not measured wall time.
The control replay advances both backends by control step, not wall time.
"""
import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BG, PANEL, LINE = "#101a28", "#19293b", "#34475e"
TEXT, MUTED, GREEN, GOLD = "#edf3fc", "#9bafc8", "#50dfc7", "#f2bd72"
COLORS = ["#50dfc7", "#80a6ff", "#f2bd72", "#bd9afa", "#f18da6", "#7ac7ed", "#bbd87c", "#e4b6ef"]
parser = argparse.ArgumentParser()
parser.add_argument("--results", type=Path, default=ROOT / "results/parallel")
parser.add_argument("--out", type=Path, default=ROOT / "assets")
parser.add_argument("--font", default="DejaVuSans.ttf", help="Pillow font name or font file")
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)


def font(size):
    return ImageFont.truetype(args.font, size)


def text(draw, xy, value, size=20, color=TEXT, anchor=None):
    draw.text(xy, value, font=font(size), fill=color, anchor=anchor)


def arrow(draw, points, color=GREEN):
    draw.line(points, fill=color, width=3)
    x, y = points[-1]
    px, py = points[-2]
    angle = math.atan2(y-py, x-px)
    draw.polygon([(x, y), (x-12*math.cos(angle-.45), y-12*math.sin(angle-.45)),
                  (x-12*math.cos(angle+.45), y-12*math.sin(angle+.45))], fill=color)


def framework():
    im = Image.new("RGB", (1200, 580), BG)
    d = ImageDraw.Draw(im)
    text(d, (40, 26), "PARALLEL PLANNING / FRAMEWORK", 18, GREEN)
    text(d, (40, 62), "Many candidate futures. One next action.", 32)
    boxes = [
        (40, 145, "01  OBSERVE", ["Current state", "and target goal"]),
        (440, 145, "02  SAMPLE", ["Draw N candidate", "action sequences"]),
        (840, 145, "03  ROLL OUT", ["Evaluate candidates together", "Steps stay sequential"]),
        (840, 350, "04  REFINE", ["Rank costs; select elites", "Update the distribution"]),
        (440, 350, "05  CHECK", ["More search or", "ready to act?"]),
        (40, 350, "06  ACT", ["Execute the first action", "Observe the next state"]),
    ]
    for x, y, title, lines in boxes:
        d.rounded_rectangle((x, y, x+320, y+125), radius=14, fill=PANEL, outline=LINE, width=2)
        text(d, (x+20, y+17), title, 21, GREEN)
        for i, line in enumerate(lines):
            text(d, (x+20, y+57+i*27), line, 18, MUTED)
    for points in [[(365, 207), (433, 207)], [(765, 207), (833, 207)],
                   [(1000, 277), (1000, 343)], [(833, 412), (766, 412)],
                   [(433, 412), (366, 412)]]:
        arrow(d, points)
    arrow(d, [(600, 343), (600, 277)], GOLD)
    text(d, (619, 300), "continue", 17, GOLD)
    arrow(d, [(200, 343), (200, 277)])
    text(d, (218, 300), "replan", 17, MUTED)
    text(d, (40, 518), "Parallel across candidates  /  Sequential across horizon steps and CEM rounds", 21, MUTED)
    im.save(args.out / "parallel-framework.png")


def read_trace(backend, scenario="clutter"):
    traces = json.loads((args.results / f"planning-{backend}/trajectories.json").read_text())
    return next(t for t in traces if t["scenario"] == scenario and t["method"] == "adaptive")


def canvas(title, subtitle):
    im = Image.new("RGB", (1120, 700), BG)
    d = ImageDraw.Draw(im)
    text(d, (36, 20), title, 29)
    text(d, (36, 63), subtitle, 17, MUTED)
    return im, d


def scene_panel(draw, scene, side, title):
    x0, y0, size = 50+side*560, 158, 440
    text(draw, (x0, 110), title, 24, GREEN if side else GOLD)
    draw.rounded_rectangle((x0, y0, x0+size, y0+size), radius=12, fill=PANEL, outline=LINE, width=2)

    def xy(p):
        return x0+p[0]*size, y0+(1-p[1])*size

    for o in scene["obstacles"]:
        x, y = xy([o["x"], o["y"]]); r = o["r"]*size
        draw.ellipse((x-r, y-r, x+r, y+r), fill="#2c4057", outline="#5a718c", width=2)
    x, y = xy(scene["goal"]); r = .075*size
    draw.ellipse((x-r, y-r, x+r, y+r), outline=GREEN, width=3)
    text(draw, (x, y-r-9), "goal", 15, GREEN, "ms")
    return xy


def dot(draw, p, color, radius=5):
    x, y = p
    draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color)


def save_gif(frames, name, duration):
    # A shared palette keeps colors steady across frames and GIF decoders.
    palette = frames[len(frames)//2].quantize(colors=128)
    converted = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in frames]
    converted[0].save(args.out / name, save_all=True, append_images=converted[1:],
                      duration=duration, loop=0, optimize=False, disposal=2)


def scheduling():
    trace = read_trace("cuda")
    # Eight of the recorded first-round candidates, spaced through the saved elite set.
    paths = trace["calls"][0]["candidates"][::4]
    count, horizon = len(paths), len(paths[0])-1
    frames = []
    for tick in range(count*horizon+19):
        progress = max(0, min(count*horizon, tick-6))
        im, d = canvas("Serial vs parallel trajectory evaluation",
                       "Same recorded candidates and objective. Animation illustrates scheduling, not measured speed.")
        for side in range(2):
            xy = scene_panel(d, trace["scene"], side, "SERIAL / one candidate at a time" if side == 0
                             else "PARALLEL / candidates together")
            complete = 0
            for i, path in enumerate(paths):
                steps = min(horizon, max(0, progress-i*horizon)) if side == 0 else min(horizon, progress)
                if steps == horizon:
                    complete += 1
                if steps:
                    points = [xy(p) for p in path[:steps+1]]
                    d.line(points, fill=COLORS[i], width=3)
                    dot(d, points[-1], COLORS[i])
                left = 50+side*560+i*55
                d.rounded_rectangle((left, 620, left+46, 630), radius=4, fill=LINE)
                if steps:
                    d.rounded_rectangle((left, 620, left+max(8, 46*steps/horizon), 630), radius=4, fill=COLORS[i])
            dot(d, xy(trace["scene"]["start"]), TEXT, 6)
            text(d, (50+side*560, 647), f"{complete}/{count} candidates evaluated", 18, MUTED)
        frames.append(im)
    frames[24].save(args.out / "serial-parallel-preview.png")
    save_gif(frames, "serial-parallel.gif", 75)


def control_replay():
    traces = [read_trace("cpu"), read_trace("cuda")]
    frames = []
    for tick in range(max(len(t["positions"]) for t in traces)*3+9):
        im, d = canvas("Planning in action / recorded navigation",
                       "Serial and parallel backends replayed at the same control step; playback is not a latency comparison.")
        for side, trace in enumerate(traces):
            step = min(tick//3, len(trace["positions"])-1)
            xy = scene_panel(d, trace["scene"], side, "SERIAL / native CPU" if side == 0 else "PARALLEL / CUDA")
            if step < len(trace["calls"]):
                call = trace["calls"][step]
                for path in call["candidates"]:
                    d.line([xy(p) for p in path], fill="#2b665e", width=1)
                d.line([xy(p) for p in call["path"]], fill=GOLD, width=3)
            points = [xy(p) for p in trace["positions"][:step+1]]
            if len(points)>1:
                d.line(points, fill=TEXT, width=3)
            dot(d, points[-1], GREEN, 7)
            text(d, (50+side*560, 620), f"Control step {step:02d}" + (" / goal reached" if step == len(trace["positions"])-1 else " / replanning"), 19, MUTED)
        text(d, (36, 665), "Teal: candidate futures    Gold: selected plan    White: executed path", 17, MUTED)
        frames.append(im)
    save_gif(frames, "parallel-planning.gif", 100)


framework()
scheduling()
control_replay()
print("Created compact framework, scheduling comparison, and recorded control replay.")
