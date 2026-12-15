"""Check the frozen comparison and reproduce the reported statistics without dependencies."""
import argparse
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PRESETS = ("m15", "m32", "m64")
METHODS = ("starter", "astra")
COMPARISON = ("starter", "hill_climb", "genetic", "astra", "gpt_oss")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_files():
    meta = json.loads((RESULTS / "selection.json").read_text())
    require(meta["order"] == list(METHODS), "Expected starter and Astra")
    for method, expected in zip(METHODS, meta["sha256"], strict=True):
        source = ROOT / "solvers" / (method + ".py")
        require(sha256(source.read_bytes()).hexdigest() == expected, f"Changed {source.name}")
    for name in ("score.py", "genbo.py", "worker.py"):
        path = ROOT / "benchmark" / name
        require(sha256(path.read_bytes()).hexdigest() == meta["inputs"][name], f"Changed {name}")
    return meta


def read_pairs(path, count, *, check_hashes, methods=METHODS):
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = row["pair"], row["preset"], row["method"]
        require(key not in rows, f"Duplicate record {key}")
        curve = row["regret_by_round"]
        require(row["failure"] is None and row["used"] == 4096, f"Incomplete run {key}")
        require(len(curve) == 33 and 1 >= curve[0] >= curve[-1] >= 0 and
                curve == sorted(curve, reverse=True), f"Invalid trajectory {key}")
        require(row["simple_regret"] == 1 - row["best"] == curve[-1], f"Wrong regret {key}")
        require(0 <= row["infeasible"] <= 4096 and row["wall_seconds"] > 0, f"Bad counts {key}")
        rows[key] = row

    pairs = {}
    for pair in range(1, count + 1):
        for preset in PRESETS:
            keys = [(pair, preset, m) for m in methods]
            require(all(k in rows for k in keys), f"Missing program for {pair}, {preset}")
            group = tuple(rows.pop(k) for k in keys)
            require(len({r["regret_by_round"][0] for r in group}) == 1, "Unmatched initial regret")
            if check_hashes:
                require(len({r["initial_sha256"] for r in group}) == 1, "Unmatched initial data")
            pairs[pair, preset] = group
    require(not rows, "Unexpected extra records")
    return pairs


def load_replay(directory, methods):
    metadata = json.loads((directory / "setup.json").read_text())
    require(metadata["split"] == "practice", "Expected a practice replay")
    programs = {m: sha256((ROOT / "solvers" / f"{m}.py").read_bytes()).hexdigest() for m in methods}
    require(metadata["programs"] == programs, "Program mismatch")
    meta = check_files()
    require(metadata["protocol"] == meta["protocol"] and metadata["timeout"] == meta["timeout"],
            "Practice settings changed")
    for name in ("worker.py", "genbo.py", "score.py"):
        require(metadata["evaluator"][name] == meta["inputs"][name], f"Changed {name}")
    return read_pairs(directory / "records.jsonl", 3, check_hashes=True, methods=methods)


def compare_replay(reference, replay):
    for key, group in reference.items():
        by_name = {r["method"]: r for r in replay[key]}
        for orig in group:
            rerun = by_name[orig["method"]]
            for field in ("regret_by_round", "infeasible"):
                require(orig[field] == rerun[field], f"{orig['method']} {key} differs in {field}")


def practice_table(comparison):
    print("Practice (three seeds at each length)")
    print("Program          L=15     L=32     L=64     Mean")
    for i, name in enumerate(COMPARISON):
        values = [mean(group[i]["simple_regret"] for (_, preset), group in comparison.items()
                       if preset == length) for length in PRESETS]
        print(f"{name:<13}" + "".join(f"{v:9.4f}" for v in [*values, mean(values)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-practice", type=Path, help="Output from a two-method replay")
    parser.add_argument("--check-comparison", type=Path, help="Output from all five practice programs")
    args = parser.parse_args()
    if not (args.check_practice or args.check_comparison):
        if __package__:
            from .history import main as historical_report
        else:
            from history import main as historical_report
        historical_report()
        print("\n5. Restricted interface, one proposal per model")
    meta = check_files()
    practice = read_pairs(RESULTS / "practice.jsonl", 3, check_hashes=False)
    held = read_pairs(RESULTS / "heldout.jsonl", 10, check_hashes=True)
    print("Mean final simple regret (lower is better)")
    comparison = load_replay(RESULTS / "comparison", COMPARISON)
    compare_replay(practice, comparison)
    practice_table(comparison)
    scores = {m: mean(group[i]["simple_regret"] for group in practice.values())
              for i, m in enumerate(METHODS)}
    require(scores == meta["practice"], "Practice mismatch")
    require(scores["astra"] < scores["starter"] - 1e-9 and meta["selected"] == "astra",
            "Selection mismatch")

    print("\nHeld-out test (ten seeds at each length)")
    print("Length   Starter    Astra    Astra wins/ties/losses")
    for preset in (*PRESETS, "All"):
        group = [p for (_, length), p in held.items() if preset in (length, "All")]
        starter, astra = [mean(r["simple_regret"] for r in records) for records in zip(*group)]
        diff = [a["simple_regret"] - b["simple_regret"] for a, b in group]
        wins = sum(d > 0 for d in diff)
        losses = sum(d < 0 for d in diff)
        print(f"{preset:>5}   {starter:7.4f}  {astra:7.4f}    {wins}/{diff.count(0)}/{losses}")

    # The same ten seed IDs recur across lengths. Each contributes one paired difference.
    delta = [mean(held[i, p][0]["simple_regret"] - held[i, p][1]["simple_regret"]
                  for p in PRESETS) for i in range(1, 11)]
    margin = 2.262157163 * stdev(delta) / sqrt(len(delta))  # t(0.975, df=9)
    d = mean(delta)
    print(f"\nHeld-out improvement: {d:.4f} (95% paired t interval {d-margin:.4f} to {d+margin:.4f})")
    baseline = mean(a["simple_regret"] for a, _ in held.values())
    print(f"Relative reduction in mean regret: {d/baseline:.1%}")
    for name, rows in zip(METHODS, zip(*held.values())):
        seconds = mean(r["wall_seconds"] for r in rows)
        invalid = mean(r["infeasible"] for r in rows) / 4096
        solved = sum(r["simple_regret"] == 0 for r in rows)
        print(f"{name:8} {seconds:.2f} s/instance, {invalid:.1%} infeasible, {solved}/30 optimal")
    if args.check_practice:
        compare_replay(practice, load_replay(args.check_practice, METHODS))
        print("All 18 practice curves and infeasible counts match the archive.")
    if args.check_comparison:
        compare_replay(comparison, load_replay(args.check_comparison, COMPARISON))
        print("All 45 practice curves and infeasible counts match the archive.")


if __name__ == "__main__":
    main()
