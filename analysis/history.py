"""Read earlier results without importing any archived solver."""
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev

HISTORY = Path(__file__).resolve().parents[1] / "history"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def disclosure():
    folder = HISTORY / "disclosure"
    saved = json.loads((folder / "proposal-9-results.json").read_text())
    print("Length 128, mean gain over random search and sample SD across searches")
    for group in ("interface", "paper", "generator"):
        entries = [saved["entries"][f"{group}-{i:02}"] for i in range(1, 6)]
        check(all(e["instances"] == 40 and e["failures"] == 0 for e in entries), group)
        gains = [e["mean_gain"] for e in entries]
        stats = saved["across_conditions"][group]
        check(isclose(mean(gains), stats["mean_gain"]) and
              isclose(stdev(gains), stats["sample_sd"]), group)
        print(f"{group:10s} {mean(gains):.4f}  SD {stdev(gains):.4f}")

    transfer = json.loads((folder / "transfer.json").read_text())
    check(sha256((folder / "full_disclosure.py").read_bytes()).hexdigest() ==
          transfer["frozen_sha256"], "Full disclosure source changed")
    print("\nSeparate transfer test, 40 instances per scoring rule")
    print("Rule        Program   Random   Gain       Optima")
    for rule, r in transfer["results"].items():
        best, random = r["mean_best_successful"], r["mean_random_best"]
        check(r["failures"] == 0 and r["instances"] == 40, rule)
        check(isclose(best - random, r["mean_gain"]), rule)
        print(f"{rule:10s}  {best:.4f}    {random:.4f}   {best-random:.5f}    {r['reached_ceiling']}")


def feedback():
    folder = HISTORY / "feedback"
    turns = json.loads((folder / "selection.json").read_text())
    chosen = min(turns, key=lambda t: t["mean_simple_regret"])
    check(len(turns) == 6 and chosen["turn"] == 3 and chosen["selected"], "Selection mismatch")
    print("\nEarlier five-proposal search, practice regret starting with the starter")
    print(" ".join(f"{t['mean_simple_regret']:.4f}" for t in turns))
    records = [json.loads(s) for s in (folder / "released.jsonl").read_text().splitlines()]
    presets = ("m15", "m32", "m64")
    print("\nReleased seeds, simple regret by length")
    print("Program        L=15    L=32    L=64")
    initial = {}
    for method in ("astra", "hill_climb", "genetic"):
        rows = [r for r in records if r["method"] == method]
        keys = {(r["preset"], r["seed"]) for r in rows}
        check(len(rows) == 15 and keys == {(p, s) for p in presets for s in (42, 666, 121, 11, 391)}, method)
        for r in rows:
            c = r["regret_by_round"]
            key = r["preset"], r["seed"]
            check(r["used"] == 4096 and not r["failure"] and len(c) == 33, key)
            check(c[0] == initial.setdefault(key, c[0]) and c[-1] == 1 - r["best"] == r["simple_regret"], key)
        means = [mean(r["simple_regret"] for r in rows if r["preset"] == p) for p in presets]
        print(f"{method:12s}" + "".join(f"{x:8.4f}" for x in means))


if __name__ == "__main__":
    for line in (HISTORY / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        check(sha256((HISTORY / name).read_bytes()).hexdigest() == expected, name)
    disclosure()
    feedback()
