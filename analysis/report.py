"""Summarize archived searches without importing or executing any solver."""
import ast
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SOLVERS = ROOT / "solvers"
GROUPS = ("interface", "paper", "generator")
PRESETS = {"s128_easy", "s128_med", "s128_hard", "s128_xhard"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def check_archive():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        check(sha256((ROOT / name).read_bytes()).hexdigest() == expected, f"Changed file: {name}")


def uses_sampler(path):
    """Look for calls outside the initial data loader. This counts code paths, not draws."""
    tree = ast.parse(path.read_text())
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef) or fn.name == "initialize_dataset":
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "sample_initial":
                return True
    return False


def print_gains(name, gains):
    print(f"{name:15s} {len(gains):2d} {mean(gains):8.4f} {stdev(gains):8.4f} "
          f"{min(gains):8.4f} {max(gains):8.4f}")


def selection_history(turns, proposals):
    """Return the retained program after each proposal, starting with the seed."""
    check([int(t["turn"]) for t in turns] == list(range(proposals + 1)),
          "Missing or repeated proposal")
    kept = [turns[0]]
    for turn in turns[1:]:
        score = turn["practice_gain"]
        eligible = bool(score) and int(turn.get("failures", 0)) == 0
        improved = eligible and float(score) > float(kept[-1]["practice_gain"]) + 1e-9
        if "selected" in turn:
            check(int(turn["selected"]) == improved, "Disclosure selection mismatch")
        kept.append(turn if improved else kept[-1])
    return kept


def select(turns):
    """Apply the original keep rule in order. Held-out scores are absent."""
    best = selection_history(turns, 40)[-1]
    return int(best["turn"]), float(best["practice_gain"])


def practice_curves():
    """Average the practice score of the retained program over five searches."""
    with (RESULTS / "practice.csv").open() as file:
        practice = list(csv.DictReader(file))
    with (RESULTS / "disclosure_practice.csv").open() as file:
        disclosure = list(csv.DictReader(file))
    with (RESULTS / "runs.csv").open() as file:
        winners = {(r["model"], int(r["replicate"])): int(r["selected_turn"])
                   for r in csv.DictReader(file)}
    selected = json.loads((RESULTS / "disclosure.json").read_text())["selected_turn"]
    curves = {}
    for name in ("astra", "qwen", "gptoss", *GROUPS):
        paths = []
        if name in GROUPS:
            rows, key, seeds, budget = disclosure, "group", range(1, 6), 9
        else:
            rows, key, seeds, budget = practice, "model", range(42, 47), 40
        for seed in seeds:
            turns = [r for r in rows if r[key] == name and int(r["replicate"]) == seed]
            history = selection_history(turns, budget)
            expected = selected[f"{name}-{seed:02}"] if name in GROUPS else winners[name, seed]
            check(int(history[-1]["turn"]) == expected, f"Wrong winner for {name} {seed}")
            paths.append([float(r["practice_gain"]) for r in history])
        curves[name] = [mean(scores) for scores in zip(*paths, strict=True)]
    return curves


def search():
    with (RESULTS / "practice.csv").open() as file:
        practice = list(csv.DictReader(file))
    with (RESULTS / "runs.csv").open() as file:
        runs = list(csv.DictReader(file))
    with (RESULTS / "baselines.csv").open() as file:
        baselines = list(csv.DictReader(file))

    print("1. Archived 40-proposal searches, length 128 (higher gain is better)")
    print("Program          n     Mean       SD      Min      Max")
    check(len(runs) == 15 and len(practice) == 15 * 41, "Expected five searches per model")
    for model in ("astra", "qwen", "gptoss"):
        group = [r for r in runs if r["model"] == model]
        check({int(r["replicate"]) for r in group} == set(range(42, 47)), model)
        gains = []
        for row in group:
            turns = [t for t in practice if t["model"] == model and t["replicate"] == row["replicate"]]
            turn, gain = select(turns)
            check(int(row["proposals"]) == 40 and turn == int(row["selected_turn"])
                  and isclose(gain, float(row["practice_gain"])), f"Selection mismatch: {row}")
            expected = f"{model}_{row['replicate']}.py" if turn else "starter.py"
            check(row["program"] == expected, row)
            gains.append(float(row["heldout_gain"]))
        print_gains(model, gains)
    with (RESULTS / "random_constants.csv").open() as file:
        tuning = list(csv.DictReader(file))
    check(len(tuning) == 5 and {int(r["search_seed"]) for r in tuning} == set(range(42, 47)),
          "Random search repeats")
    print_gains("constant search", [float(r["heldout_gain"]) for r in tuning])
    print("Fixed programs (archived summaries only)")
    for row in baselines:
        name = Path(row["program"]).stem
        print(f"{name:15s} {row['n']:>2} {row['mean_heldout_gain']:>8} {row['sd']:>8}")
    print("Practice scores reproduce all 15 selections across 600 proposals.")
    for label, rows in (("selected programs", runs), ("conventional programs", baselines)):
        count = sum(uses_sampler(SOLVERS / "search" / r["program"]) for r in rows)
        print(f"{count}/{len(rows)} {label} contain sampler calls outside initialization.")


def check_presets(entry):
    parts = entry["per_preset"]
    check(set(parts) == PRESETS and entry["instances"] == 40 and entry["failures"] == 0,
          "Expected four presets and 40 successful instances")
    check(all(r["instances"] == 10 and r["failures"] == 0 for r in parts.values()),
          "Expected ten instances per preset")
    for metric in ("mean_gain", "mean_best_successful"):
        check(isclose(mean(r[metric] for r in parts.values()), entry[metric]), metric)


def disclosure_data():
    folder = SOLVERS / "disclosure"
    saved = json.loads((RESULTS / "disclosure.json").read_text())
    check(saved["checkpoint"] == 9 and len(saved["entries"]) == 15, "Disclosure checkpoint")
    examples = ("interface_search", "paper_factorization", "generator_spacing")
    groups = {}
    for group, example in zip(GROUPS, examples, strict=True):
        keys = [f"{group}-{i:02}" for i in range(1, 6)]
        groups[group] = [saved["entries"][k] for k in keys]
        for key in keys:
            check_presets(saved["entries"][key])
            check(1 <= saved["selected_turn"][key] <= 9, key)
        gains = [e["mean_gain"] for e in groups[group]]
        stats = saved["across_conditions"][group]
        check(isclose(mean(gains), stats["mean_gain"]) and
              isclose(stdev(gains), stats["sample_sd"]), group)
        # The examples illustrate one program per group. All five enter the mean.
        best = keys[gains.index(max(gains))]
        digest = sha256((folder / f"{example}.py").read_bytes()).hexdigest()
        check(digest == saved["source_sha256"][best], example)

    transfer = json.loads((RESULTS / "transfer.json").read_text())
    check(sha256((folder / "full_disclosure.py").read_bytes()).hexdigest() ==
          transfer["frozen_sha256"], "Full disclosure source changed")
    for rule in ("product", "mean"):
        entry = transfer["results"][rule]
        check_presets(entry)
        check(0 <= entry["reached_ceiling"] <= entry["instances"], rule)
        check(isclose(entry["mean_best_successful"] - entry["mean_random_best"],
                      entry["mean_gain"]), rule)
    return groups, transfer["results"]


def disclosure():
    groups, transfer = disclosure_data()
    print("\n2. Information given to Astra, nine proposals per search")
    print("Group        Mean gain   SD      Min      Max    Mean optima / 40")
    for group, entries in groups.items():
        gains = [e["mean_gain"] for e in entries]
        solved = mean(e["reached_ceiling"] for e in entries)
        print(f"{group:10s} {mean(gains):9.4f} {stdev(gains):7.4f} {min(gains):8.4f} "
              f"{max(gains):8.4f} {solved:8.1f}")

    print("\n3. Separate transfer test, one frozen solver on 40 paired instances")
    print("Rule        Program   Random   Gain       Optima")
    for rule, r in transfer.items():
        best, random = r["mean_best_successful"], r["mean_random_best"]
        print(f"{rule:10s}  {best:.4f}    {random:.4f}   {best-random:.5f}    {r['reached_ceiling']}/40")


if __name__ == "__main__":
    check_archive()
    practice_curves()
    print("Practice histories match all 15 model and 15 disclosure selections.")
    search()
    disclosure()
