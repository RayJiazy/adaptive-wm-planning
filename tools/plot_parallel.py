"""Render the parallel scaling measurements; no hard-coded experiment values."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--results", type=Path, default=ROOT / "results/parallel")
parser.add_argument("--out", type=Path, default=ROOT / "assets/parallel-scaling")
args = parser.parse_args()
rows = json.loads((args.results / "summary.json").read_text())
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
for ax, horizon in zip(axes, sorted({row["horizon"] for row in rows})):
    subset = sorted((r for r in rows if r["horizon"] == horizon), key=lambda r: r["population"])
    x = [r["population"] for r in subset]
    for key, label, color, style in [
        ("cpu_wallMs", "Serial CPU: full scoring call", "#49566d", "-"),
        ("cuda_wallMs", "CUDA: full scoring call", "#007f86", "-"),
        ("cuda_computeMs", "CUDA: kernel only", "#d58122", "--"),
    ]:
        ax.plot(x, [r[key] for r in subset], style, marker="o", color=color, label=label)
    ax.set(xscale="log", yscale="log", xlabel="Candidate trajectories", ylabel="Median latency (ms)",
           title=f"Sequential horizon: {horizon} steps")
    ax.set_xticks(x, [f"{n:,}" for n in x])
    ax.grid(alpha=0.18, which="both")
axes[0].legend(fontsize=9)
fig.suptitle("Parallel rollout scaling on a shared NVIDIA H200", fontsize=15)
args.out.parent.mkdir(parents=True, exist_ok=True)
for suffix in (".png", ".svg", ".pdf"):
    fig.savefig(args.out.with_suffix(suffix), dpi=180)
# Matplotlib emits spaces at SVG path line endings; keep generated files diff-clean.
svg = args.out.with_suffix(".svg")
svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
