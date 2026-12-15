"""Replay an archived optimizer on the CPU. No model is called."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from analysis.report import PRESETS, ROOT, SOLVERS, check_archive

BENCHMARK = ROOT / "benchmark"
sys.path.insert(0, str(BENCHMARK))  # The original evaluator imports ehrlich by name.


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    names = [Path(line.split()[1]) for line in (ROOT / "SHA256SUMS").read_text().splitlines()
             if line.split()[1].startswith("solvers/")]
    paths = {path.stem: ROOT / path for path in names}
    parser.add_argument("program", choices=sorted(paths))
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--seed", type=int, help="Public problem seed (default 1)")
    split.add_argument("--heldout", action="store_true", help="Search programs only, problem seeds 4 to 13")
    split.add_argument("--smoke", action="store_true", help="Run the 20-query starter reference check")
    parser.add_argument("--preset", choices=sorted(PRESETS), help="Default is all four problem types")
    parser.add_argument("--rule", choices=("product", "mean", "both"), default="product",
                        help="Disclosure programs only (default product)")
    parser.add_argument("--internal-seed", type=int, choices=range(5),
                        help="Random seed for hill_climb or genetic, independent of the problem seed")
    args = parser.parse_args(argv)
    args.path = paths[args.program]
    args.is_search = args.path.parent == SOLVERS / "search"
    if args.seed is not None and not 0 <= args.seed < 2**31:
        parser.error("Public seeds must be in [0, 2^31)")
    if args.smoke and (args.program != "starter" or args.preset):
        parser.error("Use starter --smoke without a preset")
    if args.heldout and not args.is_search:
        parser.error("Disclosure test seeds are private. Use --seed for a public replay.")
    if args.is_search and args.rule != "product":
        parser.error("The search evaluator uses the product rule")
    if args.internal_seed is not None and args.program not in ("hill_climb", "genetic"):
        parser.error("--internal-seed applies to hill_climb and genetic")
    if args.seed is None:
        args.seed = 1
    return args


def replay_search(args):
    # These settings are read at import time by the original evaluator.
    seeds = range(4, 14) if args.heldout else [args.seed]
    os.environ.update(EHRLICH_PRESET_SET="small128", SCORE_MODE="gain", INSTANCE_TIME_LIMIT="60",
                      QUERY_BUDGET="20" if args.smoke else "100",
                      PROBLEM_SEEDS=" ".join(map(str, seeds)))
    import evaluator

    preset = "s128_med" if args.smoke else args.preset
    if preset:
        evaluator.PRESETS = {preset: evaluator.PRESETS[preset]}
    with TemporaryDirectory() as temp:
        path = args.path
        if args.internal_seed is not None:
            # Match the baseline launcher without rewriting the archived file.
            source = path.read_text()
            if source.count("manual_seed(0)") != 1:
                raise ValueError("Expected exactly one baseline seed")
            path = Path(temp) / path.name
            path.write_text(source.replace("manual_seed(0)", f"manual_seed({args.internal_seed})"))
        result = evaluator.evaluate(str(path))
    print(result.artifacts["feedback"])
    print(json.dumps(result.metrics, indent=2, allow_nan=False))
    if "Penalized instances:" in result.artifacts["feedback"] or "raw_best" not in result.metrics:
        raise SystemExit("Replay had failures")
    if args.smoke:
        if result.metrics["combined_score"] != 0.015625 or result.metrics["raw_best"] != 0.140625:
            raise SystemExit("Starter differs from the reference result")
        print("Starter matches the reference result.")


async def replay_disclosure(args):
    import disclosure

    source = args.path.read_text()
    command = [sys.executable, "-I", "-u", str(BENCHMARK / "worker.py")]
    rules = ("product", "mean") if args.rule == "both" else (args.rule,)
    failed = False
    for rule in rules:
        rows = []
        for preset in ([args.preset] if args.preset else disclosure.PRESETS):
            row = await disclosure.run_instance(source, preset, args.seed, command, rule)
            rows.append(row)
            print(json.dumps(dict(preset=preset, seed=args.seed, rule=rule, **row)), flush=True)
        stats = disclosure.summary(rows)
        print(json.dumps(dict(rule=rule, **stats)))
        failed |= bool(stats["failures"])
    if failed:
        raise SystemExit("Replay had failures")


if __name__ == "__main__":
    args = arguments()
    check_archive()
    if args.is_search:
        replay_search(args)
    else:
        asyncio.run(replay_disclosure(args))
