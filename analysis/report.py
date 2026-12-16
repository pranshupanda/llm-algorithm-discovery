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


def simple_regret(gain, random_best):
    """For a completed run, gain = best - random_best and the optimum is 1."""
    best = random_best + gain
    check(0 <= best <= 1, "A penalty or invalid score cannot be converted to regret")
    return 1 - best


def print_comparison(name, n, gain, sd, random_best):
    regret = simple_regret(gain, random_best)
    spread = f"{sd:.4f}" if sd is not None else "n/a"
    print(f"{name:15s} {n:2d} {regret:8.4f} {spread:>8} {gain:8.4f}")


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


def practice_regrets():
    """Convert only retained scores, using the fixed practice set for each experiment."""
    random_best = json.loads((RESULTS / "random_best.json").read_text())
    curves = {}
    for name, gains in practice_curves().items():
        split = "disclosure_practice" if name in GROUPS else "model_practice"
        curves[name] = [simple_regret(g, random_best[split]) for g in gains]
    return curves


def reference_results():
    """Reference scores on the model-search problems, separate from disclosure."""
    random_best = json.loads((RESULTS / "random_best.json").read_text())
    with (RESULTS / "baselines.csv").open() as file:
        fixed = {Path(r["program"]).stem: r for r in csv.DictReader(file)}
    with (RESULTS / "random_constants.csv").open() as file:
        tuning = list(csv.DictReader(file))
    check(sorted(int(r["search_seed"]) for r in tuning) == list(range(42, 47)),
          "Random search repeats")
    gains = [float(r["heldout_gain"]) for r in tuning]
    with (RESULTS / "practice.csv").open() as file:
        starts = [r for r in csv.DictReader(file) if r["turn"] == "0"]
    # The local model logs round the common starter score to four places.
    check(len(starts) == 15 and len({round(float(r["practice_gain"]), 4) for r in starts}) == 1,
          "Starter mismatch")
    starter_gain = next(float(r["practice_gain"]) for r in starts if r["model"] == "astra")

    results = {}
    for name in ("starter", "hill_climb", "genetic"):
        row = fixed[name]
        n = int(row["n"])
        results[name] = (n, float(row["mean_heldout_gain"]), float(row["sd"]) if n > 1 else None)
    results["tuning"] = (len(gains), mean(gains), stdev(gains))
    results["random"] = (1, 0.0, None)
    practice = {"starter": simple_regret(starter_gain, random_best["model_practice"]),
                "random": 1 - random_best["model_practice"]}
    return {name: dict(n=n, practice=practice.get(name), gain=gain, sd=sd,
                       heldout=simple_regret(gain, random_best["model_test"]))
            for name, (n, gain, sd) in results.items()}


def search():
    with (RESULTS / "practice.csv").open() as file:
        practice = list(csv.DictReader(file))
    with (RESULTS / "runs.csv").open() as file:
        runs = list(csv.DictReader(file))
    with (RESULTS / "baselines.csv").open() as file:
        baselines = list(csv.DictReader(file))

    random_best = json.loads((RESULTS / "random_best.json").read_text())["model_test"]
    print("1. Held-out test regret for model searches and references (lower is better)")
    print("Program          n   Regret       SD     Gain")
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
        print_comparison(model, len(gains), mean(gains), stdev(gains), random_best)
    for name, row in reference_results().items():
        print_comparison(name, row["n"], row["gain"], row["sd"], random_best)
    print("Development scores reproduce all 15 selections across 600 proposals.")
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


def heldout_starters():
    """Return each experiment's shared reference at proposal zero."""
    model_regret = reference_results()["starter"]["heldout"]

    # The disclosure starter evaluated the same feasible random draws as the reference.
    groups, _ = disclosure_data()
    random_scores = [r["mean_best_successful"] - r["mean_gain"]
                     for entries in groups.values() for r in entries]
    check(all(isclose(v, random_scores[0]) for v in random_scores),
          "Disclosure runs do not share the same random reference")
    return model_regret, 1 - mean(random_scores)


def heldout_regrets():
    """Average only measured checkpoints, after selection on practice scores."""
    with (RESULTS / "runs.csv").open() as file:
        runs = list(csv.DictReader(file))
    random_best = json.loads((RESULTS / "random_best.json").read_text())["model_test"]
    points = {}
    for model in ("astra", "qwen", "gptoss"):
        rows = [r for r in runs if r["model"] == model]
        check(len(rows) == 5 and all(int(r["proposals"]) == 40 for r in rows), model)
        gains = [float(r["heldout_gain"]) for r in rows]
        points[model] = {40: simple_regret(mean(gains), random_best)}

    groups, _ = disclosure_data()
    with (RESULTS / "disclosure_checkpoint2.csv").open() as file:
        early = list(csv.DictReader(file))
    with (RESULTS / "disclosure_practice.csv").open() as file:
        practice = list(csv.DictReader(file))
    for group, final in groups.items():
        rows = [r for r in early if r["group"] == group]
        check(sorted(int(r["replicate"]) for r in rows) == list(range(1, 6)), group)
        for r in rows:
            turns = [t for t in practice if t["group"] == group
                     and t["replicate"] == r["replicate"] and int(t["turn"]) <= 2]
            kept = selection_history(turns, 2)[-1]
            check(kept["turn"] == r["selected_turn"] and int(r["instances"]) == 40
                  and 0 <= float(r["mean_best"]) <= 1, "Invalid proposal 2 checkpoint")
        points[group] = {
            2: 1 - mean(float(r["mean_best"]) for r in rows),
            9: 1 - mean(r["mean_best_successful"] for r in final),
        }
    return points


def disclosure():
    groups, transfer = disclosure_data()
    print("\n2. Information given to Astra at the shared checkpoint of nine proposals")
    print("Group          Regret       SD     Gain    Mean optima / 40")
    for group, entries in groups.items():
        gains = [e["mean_gain"] for e in entries]
        regrets = [1 - e["mean_best_successful"] for e in entries]
        solved = mean(e["reached_ceiling"] for e in entries)
        print(f"{group:12s} {mean(regrets):8.4f} {stdev(regrets):8.4f} "
              f"{mean(gains):8.4f} {solved:12.1f}")

    print("\n3. Separate transfer test, one frozen solver on 40 paired instances")
    print("Rule        Program   Random    Regret    Gain      Optima")
    for rule, r in transfer.items():
        best, random = r["mean_best_successful"], r["mean_random_best"]
        print(f"{rule:10s}  {best:.4f}    {random:.4f}    {1-best:.4f}   "
              f"{best-random:.5f}    {r['reached_ceiling']}/40")


if __name__ == "__main__":
    check_archive()
    practice = practice_regrets()
    heldout = heldout_regrets()
    model_start, disclosure_start = heldout_starters()
    print("Development histories match all 15 model and 15 disclosure selections.")
    search()
    disclosure()
    print("\n4. Mean simple regret at measured checkpoints")
    print("Search        Proposal  Development  Held-out test")
    for label, key, baseline in [("model start", "astra", model_start),
                                 ("discl. start", "interface", disclosure_start)]:
        print(f"{label:12s}  {0:8d}  {practice[key][0]:11.4f}  {baseline:13.4f}")
    for name, measurements in heldout.items():
        for turn, regret in measurements.items():
            print(f"{name:12s}  {turn:8d}  {practice[name][turn]:11.4f}  {regret:13.4f}")

    print("\n5. Reference methods on the model-search problems")
    print("Method         Development  Held-out test")
    for name, row in reference_results().items():
        score = row["practice"]
        value = "n/a" if score is None else f"{score:.4f}"
        print(f"{name:13s}  {value:>11s}  {row['heldout']:13.4f}")
