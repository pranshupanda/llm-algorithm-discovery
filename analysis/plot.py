"""Plot the held-out comparison, with pointwise standard errors across seeds."""
from math import sqrt
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from report import PRESETS, RESULTS, ROOT, check_files, read_pairs


def main():
    check_files()
    pairs = read_pairs(RESULTS / "heldout.jsonl", 10, check_hashes=True)
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.95), sharex=True, sharey=True)
    calls = [128 * i for i in range(33)]
    styles = [("Single-site mutation", "0.32", "--"), ("Astra", "#22619b", "-")]
    for ax, preset in zip(axes, PRESETS):
        for index, (name, color, style) in enumerate(styles):
            curves = [pairs[i, preset][index]["regret_by_round"] for i in range(1, 11)]
            rounds = list(zip(*curves, strict=True))
            avg = [mean(batch) for batch in rounds]
            se = [stdev(batch) / sqrt(len(batch)) for batch in rounds]
            ax.plot(calls, avg, style, color=color, label=name, lw=1.6, drawstyle="steps-post")
            ax.fill_between(calls, [m - e for m, e in zip(avg, se)],
                            [m + e for m, e in zip(avg, se)], step="post",
                            color=color, alpha=0.12, lw=0)
        motifs = 8 if preset == "m64" else 2
        ax.set_title(f"L = {preset[1:]}, {motifs} motifs", fontsize=10)
        ax.set(xlim=(0, 4096), ylim=(0, 1), xticks=[0, 2048, 4096])
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    axes[0].set_ylabel("Mean simple regret", fontsize=10)
    axes[1].set_xlabel("Objective evaluations after initialization", fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
               frameon=False, ncol=2, fontsize=10)
    fig.subplots_adjust(left=.08, bottom=.21, top=.76, right=.97, wspace=.18)
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"convergence.{ext}", dpi=220, bbox_inches="tight")


if __name__ == "__main__":
    main()
