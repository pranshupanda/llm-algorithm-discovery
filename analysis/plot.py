"""Draw both figures from the saved results."""
from math import sqrt
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from history import check_archive, disclosure_data
from report import PRESETS, RESULTS, ROOT, check_files, read_pairs


def save(fig, name):
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def specialization():
    check_archive()
    groups, transfer = disclosure_data()
    fig, (access, rule) = plt.subplots(
        1, 2, figsize=(8.2, 3.15), sharey=True, gridspec_kw={"width_ratios": [3, 2]})
    for ax in (access, rule):
        ax.set_ylim(0, 45)
        ax.set_yticks(range(0, 41, 10))
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=.55, color=".87")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, labelsize=9, pad=6)
    access.set_ylabel("Optima found out of 40", fontsize=10)
    access.set_title("a   Information given to Astra", loc="left", fontsize=11, pad=8)
    access.set_xlim(-.5, 2.5)
    access.set_xticks(range(3), ["Interface\nonly", "Add paper\nand formula", "Also add\ngenerator code"])
    for i, entries in enumerate(groups.values()):
        values = [r["reached_ceiling"] for r in entries]
        # Offset the five observations horizontally so ties remain visible.
        access.scatter([i + .09 * (j - 2) for j in range(5)], values, s=24,
                       color="#22619b", edgecolor="white", lw=.5, zorder=3, clip_on=False)
        access.hlines(mean(values), i - .27, i + .27, lw=1.6, color=".15", zorder=2)
        access.text(i, max(values) + 2.9, f"{mean(values):.1f}", ha="center", fontsize=10)
    rule.set_title("b   One fixed solver", loc="left", fontsize=11, pad=8)
    rule.set_xlim(-.5, 1.5)
    rule.set_xticks([0, 1], ["Product", "Arithmetic\nmean"])
    for i, name in enumerate(("product", "mean")):
        count = transfer[name]["reached_ceiling"]
        rule.vlines(i, 0, count, color=".5", lw=1.1)
        rule.scatter(i, count, marker="D", color=".18", s=33, clip_on=False, zorder=3)
        rule.text(i, count + 2.9, str(count), ha="center", fontsize=10)
    fig.subplots_adjust(left=.08, bottom=.20, top=.85, right=.99, wspace=.22)
    save(fig, "specialization")


def convergence():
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
    save(fig, "convergence")


if __name__ == "__main__":
    plt.rcParams["pdf.fonttype"] = 42
    specialization()
    convergence()
