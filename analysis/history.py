"""Summarize archived searches without importing or executing any solver."""
import ast
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev

HISTORY = Path(__file__).resolve().parents[1] / "history"
GROUPS = ("interface", "paper", "generator")
PRESETS = {"s128_easy", "s128_med", "s128_hard", "s128_xhard"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def check_archive():
    for line in (HISTORY / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        check(sha256((HISTORY / name).read_bytes()).hexdigest() == expected, name)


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


def search():
    folder = HISTORY / "search"
    with (folder / "runs.csv").open() as file:
        runs = list(csv.DictReader(file))
    with (folder / "baselines.csv").open() as file:
        baselines = list(csv.DictReader(file))

    print("1. Archived 40-proposal searches, length 128 (higher gain is better)")
    print("Program          n     Mean       SD      Min      Max")
    check(len(runs) == 15, "Expected five searches per model")
    for model in ("astra", "qwen", "gptoss"):
        group = [r for r in runs if r["model"] == model]
        check({int(r["replicate"]) for r in group} == set(range(42, 47)), model)
        gains = []
        for row in group:
            turn = int(row["selected_turn"])
            check(int(row["proposals"]) == 40 and 0 <= turn <= 40, row)
            expected = f"{model}_{row['replicate']}.py" if turn else "starter.py"
            check(row["program"] == expected, row)
            gains.append(float(row["heldout_gain"]))
        print_gains(model, gains)
    with (folder / "random_constants.csv").open() as file:
        tuning = list(csv.DictReader(file))
    check(len(tuning) == 5 and {int(r["search_seed"]) for r in tuning} == set(range(42, 47)),
          "Random search repeats")
    print_gains("constant search", [float(r["heldout_gain"]) for r in tuning])
    print("Conventional baselines (archived summaries only)")
    for row in baselines:
        name = Path(row["program"]).stem
        print(f"{name:15s} {row['n']:>2} {row['mean_heldout_gain']:>8} {row['sd']:>8}")
    for label, rows in (("selected programs", runs), ("conventional programs", baselines)):
        count = sum(uses_sampler(folder / "programs" / r["program"]) for r in rows)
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
    folder = HISTORY / "disclosure"
    saved = json.loads((folder / "proposal-9-results.json").read_text())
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

    transfer = json.loads((folder / "transfer.json").read_text())
    check(sha256((folder / "full_disclosure.py").read_bytes()).hexdigest() ==
          transfer["frozen_sha256"], "Full disclosure source changed")
    for rule in ("product", "mean"):
        entry = transfer["results"][rule]
        check_presets(entry)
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
        print(f"{rule:10s}  {best:.4f}    {random:.4f}   {best-random:.5f}    {r['reached_ceiling']}")


def feedback():
    folder = HISTORY / "feedback"
    turns = json.loads((folder / "selection.json").read_text())
    chosen = min(turns, key=lambda t: t["mean_simple_regret"])
    check([t["turn"] for t in turns] == list(range(6)) and
          chosen["turn"] == 3 and chosen["selected"], "Selection mismatch")
    print("\n4. Five proposals with feedback, practice regret starting with the starter")
    print(" ".join(f"{t['mean_simple_regret']:.4f}" for t in turns))
    records = [json.loads(s) for s in (folder / "released.jsonl").read_text().splitlines()]
    presets = ("m15", "m32", "m64")
    print("\nReleased seeds, simple regret by length")
    print("Program        L=15    L=32    L=64   Optima")
    initial = {}
    for method in ("astra", "hill_climb", "genetic"):
        rows = [r for r in records if r["method"] == method]
        keys = {(r["preset"], r["seed"]) for r in rows}
        check(len(rows) == 15 and keys == {(p, s) for p in presets for s in (42, 666, 121, 11, 391)}, method)
        for r in rows:
            c = r["regret_by_round"]
            key = r["preset"], r["seed"]
            check(r["used"] == 4096 and not r["failure"] and len(c) == 33 and
                  c == sorted(c, reverse=True) and 0 <= c[-1] <= c[0] <= 1, key)
            check(c[0] == initial.setdefault(key, c[0]) and c[-1] == 1 - r["best"] == r["simple_regret"], key)
        means = [mean(r["simple_regret"] for r in rows if r["preset"] == p) for p in presets]
        solved = sum(r["simple_regret"] == 0 for r in rows)
        print(f"{method:12s}" + "".join(f"{x:8.4f}" for x in means) + f"   {solved}/15")


def main():
    check_archive()
    search()
    disclosure()
    feedback()


if __name__ == "__main__":
    main()
