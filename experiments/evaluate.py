"""Replay frozen programs on a shared split. No model calls."""
import argparse
import asyncio
import json
from pathlib import Path
import secrets
import time

from controls import CONTROLS, variant
from policy import check_source
from runtime import ROOT, PUBLIC, digest, evaluate, image_id
from genbo import BATCH, PRESETS, PROTOCOL, ROUNDS
from score import TIME_LIMIT, summary

PRACTICE = (1, 2, 3)
METHODS = ("starter", "astra", "gpt_oss", "hill_climb", "genetic")


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def selection(rows, candidate="astra"):
    """Compare one proposal with the starter on all nine practice instances."""
    expected = {(i, p) for i in PRACTICE for p in PRESETS}
    scores = {}
    for name in ("starter", candidate):
        group = [r for r in rows if r["method"] == name]
        if len(group) != len(expected) or {(r["pair"], r["preset"]) for r in group} != expected:
            raise ValueError("Expected nine distinct practice instances per method")
        if any(r["failure"] or r["used"] != ROUNDS * BATCH for r in group):
            return None
        scores[name] = summary(group)["mean_simple_regret"]
    return candidate if scores[candidate] < scores["starter"] - 1e-9 else "starter"


def verify_practice(folder, setup, candidate="astra"):
    saved = json.loads((folder / "setup.json").read_text())
    if saved != dict(setup, split="practice"):
        raise ValueError("Practice must use the same programs, image and evaluator")
    records = (folder / "records.jsonl").read_text().splitlines()
    if selection([json.loads(line) for line in records], candidate) != candidate:
        raise ValueError(f"{candidate} did not qualify on practice")


async def run(out, sources, tag, split="practice", practice=None, *, candidate=None):
    proposals = [name for name in ("astra", "gpt_oss", "local") if name in sources]
    if candidate is not None and proposals != [candidate]:
        raise ValueError("The requested proposal does not match the submitted programs")
    for source in sources.values():
        check_source(source)
    image = image_id(tag)
    setup = dict(protocol=PROTOCOL, image=image, timeout=TIME_LIMIT, split=split,
                 programs={k: digest(v.encode()) for k, v in sources.items()},
                 evaluator={p.name: digest(p.read_bytes()) for p in sorted(PUBLIC.glob("*.py"))})
    if split != "practice":
        if not proposals or "starter" not in sources:
            raise ValueError("Final evaluation requires the starter and a qualified proposal")
        for proposal in proposals:
            verify_practice(practice, setup, proposal)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    write(out / "setup.json", setup)
    frozen = out / "frozen"
    frozen.mkdir(mode=0o700)
    for name, source in sources.items():
        (frozen / f"{name}.py").write_text(source)

    # Draw one common split only after the programs have been fixed.
    if split == "fresh":
        seeds = secrets.SystemRandom().sample(range(2**31, 2**32), 10)
    elif split == "paper":
        seeds = (42, 666, 121, 11, 391)
    else:
        seeds = PRACTICE
    write(frozen / "seeds.json", seeds)

    rows = []
    with (out / "records.jsonl").open("x") as records:
        for pair, seed in enumerate(seeds, 1):
            for preset in PRESETS:
                first = None
                for method, source in sources.items():
                    start = time.monotonic()
                    row = await evaluate(source, preset, seed, image)
                    row.update(method=method, preset=preset, pair=pair,
                               wall_seconds=time.monotonic() - start)
                    if first is not None and first != row["initial_sha256"]:
                        raise ValueError("Different starting observations in one pair")
                    first = row["initial_sha256"]
                    print(json.dumps(row, allow_nan=False), file=records, flush=True)
                    print(method, pair, preset, row["failure"] or row["simple_regret"], flush=True)
                    rows.append(row)
    report = {m: summary([r for r in rows if r["method"] == m]) for m in sources}
    for name, stats in report.items():
        print(name, "mean final regret", stats["mean_simple_regret"], "failures", stats["failures"])
    if split == "practice" and "starter" in sources and proposals:
        decisions = []
        for proposal in proposals:
            winner = selection(rows, proposal)
            decisions.append({"candidate": proposal, "selected": winner})
            print(f"Practice selection ({proposal} vs starter):", winner)
        # Keep the original record format for runs with just one proposal.
        write(out / "selection.json", decisions[0] if len(decisions) == 1 else decisions)
    write(out / "summary.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="New directory for this evaluation")
    p.add_argument("--image", default="llm-worker:local")
    p.add_argument("--methods", nargs="+", choices=METHODS + CONTROLS, default=["starter", "astra"])
    p.add_argument("--split", choices=["practice", "paper", "fresh"], default="practice")
    p.add_argument("--practice", type=Path, help="Matching practice directory for final splits")
    args = p.parse_args()
    if args.split != "practice" and not args.practice:
        p.error("Pass --practice with a completed practice run")
    if args.split == "fresh" and args.output.resolve().is_relative_to(ROOT):
        p.error("Keep the fresh split in a private directory outside this repository")
    sources = {}
    for method in args.methods:
        base = "astra" if method in CONTROLS else method
        source = (ROOT / "solvers" / f"{base}.py").read_text()
        sources[method] = variant(source, method) if method in CONTROLS else source
    report = asyncio.run(run(args.output, sources, args.image, args.split, args.practice))
    if any(r["failures"] for r in report.values()):
        raise SystemExit("Incomplete evaluation. See records.jsonl for failures.")


if __name__ == "__main__":
    main()
