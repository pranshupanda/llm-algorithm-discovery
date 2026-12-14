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


def read_pairs(path, count, *, check_hashes):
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
            a, b = (rows.pop((pair, preset, m)) for m in METHODS)
            require(a["regret_by_round"][0] == b["regret_by_round"][0], "Unmatched initial regret")
            if check_hashes:
                require(a["initial_sha256"] == b["initial_sha256"], "Unmatched initial data")
            pairs[pair, preset] = a, b
    require(not rows, "Unexpected extra records")
    return pairs


def compare_replay(directory, practice):
    metadata = json.loads((directory / "setup.json").read_text())
    require(metadata["split"] == "practice", "Expected a practice replay")
    require(metadata["programs"] == dict(zip(METHODS, check_files()["sha256"])), "Program mismatch")
    replay = read_pairs(directory / "records.jsonl", 3, check_hashes=True)
    for key, pair in practice.items():
        for orig, rerun in zip(pair, replay[key]):
            for field in ("regret_by_round", "infeasible"):
                require(orig[field] == rerun[field], f"{orig['method']} {key} differs in {field}")
    print("All 18 practice curves and infeasible counts match the archive.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-practice", type=Path, help="Output from a two-method replay")
    args = parser.parse_args()
    meta = check_files()
    practice = read_pairs(RESULTS / "practice.jsonl", 3, check_hashes=False)
    held = read_pairs(RESULTS / "heldout.jsonl", 10, check_hashes=True)
    print("Mean final simple regret (lower is better)")
    print("Split      Length   Starter    Astra    Astra W/T/L")
    for split, pairs in (("Practice", practice), ("Held-out", held)):
        for preset in (*PRESETS, "All"):
            group = [p for (_, length), p in pairs.items() if preset in (length, "All")]
            starter, astra = [mean(r["simple_regret"] for r in records) for records in zip(*group)]
            diff = [a["simple_regret"] - b["simple_regret"] for a, b in group]
            wins = sum(d > 0 for d in diff)
            losses = sum(d < 0 for d in diff)
            print(f"{split:<10} {preset:>5}   {starter:7.4f}  {astra:7.4f}    "
                  f"{wins}/{diff.count(0)}/{losses}")
            if split == "Practice" and preset == "All":
                require(meta["practice"] == dict(starter=starter, astra=astra), "Practice mismatch")
                require(astra < starter - 1e-9 and meta["selected"] == "astra", "Selection mismatch")

    # The same ten seed IDs recur across lengths. Each contributes one paired difference.
    delta = [mean(held[i, p][0]["simple_regret"] - held[i, p][1]["simple_regret"]
                  for p in PRESETS) for i in range(1, 11)]
    margin = 2.262157163 * stdev(delta) / sqrt(len(delta))  # t(0.975, df=9)
    d = mean(delta)
    print(f"\nHeld-out improvement: {d:.4f} (95% paired t interval {d-margin:.4f} to {d+margin:.4f})")
    for name, rows in zip(METHODS, zip(*held.values())):
        seconds = mean(r["wall_seconds"] for r in rows)
        invalid = mean(r["infeasible"] for r in rows) / 4096
        solved = sum(r["simple_regret"] == 0 for r in rows)
        print(f"{name:8} {seconds:.2f} s/instance, {invalid:.1%} infeasible, {solved}/30 optimal")
    if args.check_practice:
        compare_replay(args.check_practice, practice)


if __name__ == "__main__":
    main()
