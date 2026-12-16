"""Plot retained practice gains and list final test gains from archived searches."""
import csv
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from report import GROUPS, RESULTS, ROOT, check_archive, disclosure_data, practice_curves

# Color and marker identify the same search in the graph and the test results.
STYLES = {
    "astra": ("GPT-6 Astra", "#165e9a", "o"),
    "qwen": ("Qwen3.8-Flash-Next", "#a94a0b", "s"),
    "gptoss": ("GPT-OSS 20B", "#52565e", "^"),
    "interface": ("Interface only", "#0d8673", "D"),
    "paper": ("+ Paper and formula", "#b5345b", "o"),
    "generator": ("+ Generator code", "#50449b", "s"),
}


def read_rows(name):
    with (RESULTS / name).open() as file:
        return list(csv.DictReader(file))


def test_scores():
    runs = read_rows("runs.csv")
    groups, transfer = disclosure_data()
    scores = {}
    for key in STYLES:
        if key in groups:
            values = [r["mean_gain"] for r in groups[key]]
        else:
            values = [float(r["heldout_gain"]) for r in runs if r["model"] == key]
        scores[key] = mean(values), stdev(values)
    scores["full"] = transfer["product"]["mean_gain"], None
    tuning = [float(r["heldout_gain"]) for r in read_rows("random_constants.csv")]
    scores["tuning"] = mean(tuning), stdev(tuning)
    for row in read_rows("baselines.csv"):
        sd = float(row["sd"]) if int(row["n"]) > 1 else None
        scores[row["program"]] = float(row["mean_heldout_gain"]), sd
    return scores


def test_key(ax, scores):
    """Use the empty area above the 40-proposal curves for the legend."""
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 16)

    def label(x, y, s, **kwargs):
        ax.text(x, y, s, fontsize=10.5, va="center", color="#242628", **kwargs)

    def heading(y, title):
        label(0, y, title, fontweight="bold")

    def row(y, key, name=None):
        if key in STYLES:
            name, color, marker = STYLES[key]
            ax.plot([.005, .045, .085], [y] * 3, color=color, marker=marker,
                    markevery=[1], lw=1.9, ms=5,
                    linestyle="--" if key in GROUPS else "-")
        label(.11, y, name)
        gain, sd = scores[key]
        label(.82, y, f"{gain:.4f}", ha="right")
        label(.99, y, f"{sd:.4f}" if sd is not None else "—", ha="right")

    heading(15.3, "Model searches (40 proposals)")
    label(.82, 15.3, "Test gain", ha="right", fontweight="bold")
    label(.99, 15.3, "SD", ha="right", fontweight="bold")
    for i, key in enumerate(("astra", "qwen", "gptoss")):
        row(14.3 - i, key)
    heading(11, "GPT-6.2 Astra (9 proposals)")
    for i, key in enumerate(("interface", "paper", "generator")):
        row(10 - i, key)
    heading(6.7, "Reference methods")
    row(5.7, "starter.py", "Original Bayesian optimizer")
    row(4.7, "tuning", "Random tuning of constants")
    row(3.7, "hill_climb.py", "Hill climbing")
    row(2.7, "genetic.py", "Genetic algorithm")
    heading(1.4, "Separate test (one program)")
    row(.4, "full", "Astra with full disclosure")


def plot():
    check_archive()
    curves = practice_curves()
    fig, ax = plt.subplots(figsize=(10, 6.15))
    ax.set_xlim(-.35, 40.5)
    ax.set_ylim(-.012, .92)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(".72")
    ax.set_xticks(range(0, 41, 5))
    ax.set_yticks([i / 10 for i in range(10)])
    ax.hlines([.1, .2], 0, 40, colors=".89", linewidth=.6, zorder=0)
    ax.tick_params(colors=".28", labelsize=10, length=0, pad=7)
    ax.set_ylabel("Mean practice gain over random search", fontsize=11, labelpad=10)
    ax.set_xlabel("Proposal number", fontsize=11, labelpad=10)

    for key, values in curves.items():
        _, color, marker = STYLES[key]
        end = len(values) - 1
        ax.plot(range(end + 1), values, color=color, lw=1.9, marker=marker,
                ms=4.8, markevery=1 if key in GROUPS else 5, markeredgewidth=.45,
                linestyle="--" if key in GROUPS else "-",
                markeredgecolor="white")
    test_key(ax.inset_axes([.37, .28, .625, .72]), test_scores())
    output = ROOT / "figures"
    output.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"performance.{ext}", dpi=200, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams["pdf.fonttype"] = 42
    plot()
