"""Vẽ heatmap accuracy (T × alpha) từ results/grid.json.

    python plot_heatmap.py results/grid.json
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_heatmap(json_path, out_path, metric="final_acc"):
    with open(json_path) as f:
        store = json.load(f)
    runs = store["runs"]
    kd = [r["config"] for r in runs.values() if r["config"]["mode"] == "kd"]
    Ts = sorted({c["T"] for c in kd})
    alphas = sorted({c["alpha"] for c in kd})
    grid = np.full((len(Ts), len(alphas)), np.nan)
    for i, T in enumerate(Ts):
        for j, a in enumerate(alphas):
            r = runs.get(f"KD_T{T:g}_a{a:g}")
            if r:
                grid[i, j] = r[metric]
    base = runs["CE_baseline"][metric] if "CE_baseline" in runs else None

    fig, ax = plt.subplots(figsize=(6, 5))
    # màu theo độ lệch so với baseline nếu có (diverging, tâm = baseline), không thì sequential
    if base is not None:
        d = np.nanmax(np.abs(grid - base)) or 1.0
        im = ax.imshow(grid, cmap="RdBu", vmin=base - d, vmax=base + d)
    else:
        im = ax.imshow(grid, cmap="viridis")
    ax.set_xticks(range(len(alphas)), [f"{a:g}" for a in alphas])
    ax.set_yticks(range(len(Ts)), [f"{t:g}" for t in Ts])
    ax.set_xlabel("alpha (trọng số soft loss)")
    ax.set_ylabel("Temperature T")
    for i in range(len(Ts)):
        for j in range(len(alphas)):
            if not np.isnan(grid[i, j]):
                txt = f"{grid[i, j]:.2f}"
                if base is not None:
                    txt += f"\n({grid[i, j] - base:+.2f})"
                ax.text(j, i, txt, ha="center", va="center", fontsize=9)
    title = "Student accuracy với KD (%)"
    if base is not None:
        title += f"\nbaseline không KD = {base:.2f}%"
    if "teacher_acc" in store:
        title += f", teacher = {store['teacher_acc']:.2f}%"
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, label="Test accuracy (%)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    print("Saved", out_path)


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else "results/grid.json"
    plot_heatmap(p, p.replace(".json", "_heatmap.png"))
