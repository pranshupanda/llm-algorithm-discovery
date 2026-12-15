"""Draw the disclosure and transfer figure from archived scores."""
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from report import ROOT, check_archive, disclosure_data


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


if __name__ == "__main__":
    plt.rcParams["pdf.fonttype"] = 42
    specialization()
