"""Compare simple regret on development and held-out test problems."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from report import (GROUPS, ROOT, check_archive, heldout_regrets,
                    heldout_starters, practice_regrets, reference_results)

# Colors, markers and dashes are shared by the two panels and the legend.
METHODS = {
    "gptoss": ("GPT-OSS 20B", "#3b4653", "s"),
    "qwen": ("Qwen3.8-Flash-Next", "#a94a0b", "^"),
    "astra": ("GPT-6 Astra", "#145b9e", "o"),
    "interface": ("Interface only", "#00796b", "D"),
    "paper": ("Paper and formula", "#b52c46", "P"),
    "generator": ("Paper, formula and generator", "#593da6", "v"),
}

# Ordered from highest to lowest held-out regret. Patterns keep the key legible in print.
REFERENCES = {
    "random": ("Random search", "#252525", (0, (1.2, 1.9))),
    "genetic": ("Genetic algorithm", "#b43f9c", (0, (6, 2, 1.3, 2))),
    "hill_climb": ("Hill climbing", "#138544", (0, (4, 2))),
    "tuning": ("Random tuning", "#d47d00", (0, (8, 5))),
    "starter": ("GP-UCB", "#068bc0", (0, (2.4, 1.6, 2.4, 3.3))),
}


def draw(ax, title, series, checkpoints, references, split):
    ax.set_title(title, pad=5, fontsize=9.5)
    ax.set_xlim(-1, 41)
    ax.set_xticks([0, 2, 9, 20, 30, 40])
    ax.set_ylim(-.022, .92)
    ax.set_yticks([0, .2, .4, .6, .8])
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set(color=".45", linewidth=.5)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=".91", linewidth=.4)
    ax.tick_params(colors=".2", length=2, width=.5, pad=3, labelleft=True)
    ax.set_xlabel("Program proposals", labelpad=3)

    for key, (_, color, pattern) in REFERENCES.items():
        value = references[key][split]
        if value is not None:
            ax.hlines(value, 0, 40, lw=.76, linestyles=pattern, color=color, zorder=1)

    for key, (_, color, marker) in METHODS.items():
        values = series[key]
        x, y = zip(*sorted(values.items()))
        ax.plot(x, y, lw=1.18, color=color)
        turns = sorted(checkpoints[key])
        ax.scatter(turns, [values[t] for t in turns], marker=marker,
                   s=21 if key in ("generator", "paper") else 16,
                   lw=.4, edgecolor="white", color=color, zorder=3)

    for key in ("astra", "interface"):
        ax.scatter(0, series[key][0], s=10, edgecolor="white", linewidth=.5,
                   color=".2", zorder=4)


def draw_legend(fig):
    """Keep one row per experiment, with a third row for fixed references."""
    for row, (title, keys) in enumerate([
        ("Model searches", ("gptoss", "qwen", "astra")),
        ("Astra disclosure", ("interface", "paper", "generator")),
        ("References", tuple(REFERENCES)),
    ]):
        y = .972 - row * .052
        fig.text(.023, y, title, weight="bold", ha="left", va="center", fontsize=8.2)
        for idx, key in enumerate(keys):
            if key in REFERENCES:
                x = (.158, .33, .519, .677, .847)[idx]
                label, color, style = REFERENCES[key]
                marker = None
            else:
                x = (.158, .399, .677)[idx]
                label, color, marker = METHODS[key]
                style = "-"
            line = Line2D([x, x+.021, x+.042], [y]*3, lw=1.15, color=color,
                          linestyle=style, marker=marker, markersize=4.6, markevery=[1],
                          markeredgecolor="white", markeredgewidth=.4,
                          transform=fig.transFigure)
            fig.add_artist(line)
            fig.text(x+.05, y, label, ha="left", va="center", fontsize=8.2)


def plot():
    check_archive()
    practice = {k: dict(enumerate(v)) for k, v in practice_regrets().items()}
    checkpoints = heldout_regrets()
    model, disclosure = heldout_starters()
    heldout = {k: {0: disclosure if k in GROUPS else model, **points}
               for k, points in checkpoints.items()}
    references = reference_results()

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 4.12), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=.16, left=.074, right=.985, bottom=.135, top=.775)
    axes[0].set_ylabel("Mean simple regret", labelpad=5)
    draw(axes[0], "(a) Development problems", practice, checkpoints, references, "practice")
    draw(axes[1], "(b) Held-out test problems", heldout, checkpoints, references, "heldout")

    draw_legend(fig)

    output = ROOT / "figures"
    output.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"simple_regret.{ext}", dpi=300, bbox_inches="tight", pad_inches=.07)
    plt.close(fig)


if __name__ == "__main__":
    with plt.rc_context({"pdf.fonttype": 42, "font.family": "STIXGeneral", "font.size": 8.5}):
        plot()
