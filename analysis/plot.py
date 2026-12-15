"""Compare mean gain under the original product rule using only archived results."""
import csv
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from report import RESULTS, ROOT, check_archive, disclosure_data


def read_rows(name):
    with (RESULTS / name).open() as file:
        return list(csv.DictReader(file))


def summary(label, values):
    return label, mean(values), stdev(values)


def comparisons():
    check_archive()
    fixed = {row["program"]: row for row in read_rows("baselines.csv")}
    runs = read_rows("runs.csv")
    groups, transfer = disclosure_data()

    def baseline(label, filename):
        row = fixed[filename]
        sd = float(row["sd"]) if int(row["n"]) > 1 else None
        return label, float(row["mean_heldout_gain"]), sd

    def model(label, name):
        return summary(label, [float(r["heldout_gain"]) for r in runs if r["model"] == name])

    def disclosure(label, name):
        return summary(label, [entry["mean_gain"] for entry in groups[name]])

    return [
        ("Reference methods", [
            baseline("Genetic algorithm", "genetic.py"),
            baseline("Hill climbing", "hill_climb.py"),
            summary("Random tuning of constants",
                    [float(r["heldout_gain"]) for r in read_rows("random_constants.csv")]),
            baseline("Original Bayesian optimizer", "starter.py"),
        ]),
        ("Model searches (40 proposals)", [
            model("GPT-OSS 20B", "gptoss"),
            model("Qwen3.8-Flash-Next", "qwen"),
            model("GPT-6 Astra", "astra"),
        ]),
        ("GPT-6.2 Astra (9 proposals)", [
            disclosure("Interface only", "interface"),
            disclosure("+ Paper and formula", "paper"),
            disclosure("+ Generator code", "generator"),
        ]),
        # Only the product arm of the paired test shares this objective.
        ("Separate test (one program)", [
            ("Astra with full disclosure", transfer["product"]["mean_gain"], None),
        ]),
    ]


def plot():
    groups = comparisons()
    fig, ax = plt.subplots(figsize=(9.6, 5.7))
    fig.subplots_adjust(left=.285, right=.84, top=.91, bottom=.04)
    ink, muted, blue = "#19232b", "#525b61", "#7295ad"
    ax.set_xlim(-.025, .88)
    ax.set_ylim(sum(len(rows) + 1.35 for _, rows in groups) - .3, -.6)
    ax.spines[:].set_visible(False)
    ax.set_yticks([])
    ax.xaxis.tick_top()
    ax.set_xticks([0, .2, .4, .6, .8], ["0", "0.2", "0.4", "0.6", "0.8"])
    ax.tick_params(length=0, colors=muted, pad=6, labelsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=".9", linewidth=.65)
    ax.axvline(0, color=".65", linewidth=.8)

    def text(x, y, label, **kwargs):
        ax.text(x, y, label, transform=ax.get_yaxis_transform(), va="center",
                fontsize=10.5, color=ink, **kwargs)

    text(-.50, -1.12, "Gain over random search", fontweight="bold")
    text(1.105, -1.12, "Mean", ha="right", fontweight="bold")
    text(1.255, -1.12, "SD", ha="right", fontweight="bold")
    y = 0
    for heading, rows in groups:
        text(-.50, y, heading, fontweight="bold")
        for label, gain, sd in rows:
            y += 1
            text(-.478, y, label)
            ax.barh(y, gain, height=.48, color=blue)
            if sd is not None:
                ax.errorbar(gain, y, xerr=sd, fmt="none", color=ink, lw=1.1, capsize=3)
            text(1.105, y, f"{gain:.4f}", ha="right")
            text(1.255, y, f"{sd:.4f}" if sd is not None else "—", ha="right")
        y += 1.35

    output = ROOT / "figures"
    output.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"performance.{ext}", dpi=200, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams["pdf.fonttype"] = 42
    plot()
