"""Replay the saved Astra program or request one local Python optimizer."""
import argparse
import asyncio
import math
from pathlib import Path
import subprocess
import sys

from agent import local_model

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "experiments"))
from policy import check_source


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("replay", "vllm"), default="replay")
    p.add_argument("--output", type=Path, help="New run directory (default runs/<backend>)")
    p.add_argument("--image", default="llm-worker:local", help="Local Docker worker image")
    p.add_argument("--from-run", type=Path, help="Replay a saved vLLM run instead of Astra")
    p.add_argument("--split", choices=("practice", "paper", "fresh"), default="practice")
    p.add_argument("--practice", type=Path, help="Matching practice run directory for a final split")
    group = p.add_argument_group("one local generation")
    group.add_argument("--model", help="Model ID served by vLLM")
    group.add_argument("--port", type=int, default=8000, help="Server port on 127.0.0.1")
    group.add_argument("--revision", help="Record the model revision loaded on the server")
    group.add_argument("--seed", type=int, default=42, help="Generation seed only")
    group.add_argument("--temperature", type=float, default=0.7)
    group.add_argument("--max-tokens", type=int, default=16384)
    group.add_argument("--reasoning-effort", choices=("low", "medium", "high"))
    group.add_argument("--generate-only", action="store_true", help="Save the program without Docker")
    args = p.parse_args(argv)
    if args.backend == "vllm":
        if not args.model or not args.model.strip():
            p.error("--backend vllm requires --model")
        if args.from_run or args.split != "practice":
            p.error("Generate once on practice. Use replay for saved programs and final splits.")
        if not 1 <= args.port <= 65535 or args.max_tokens <= 0:
            p.error("Invalid port or token limit")
        if not math.isfinite(args.temperature) or args.temperature < 0:
            p.error("Temperature must be finite and nonnegative")
    elif args.model or args.generate_only or args.revision or args.reasoning_effort:
        p.error("Use --backend vllm for generation options")
    if (args.split != "practice") != bool(args.practice):
        p.error("Use --practice RUN_DIR only with --split paper or --split fresh")
    if args.split != "practice" and not args.output:
        p.error("Choose a new --output for the final split")
    args.output = args.output or ROOT / "runs" / args.backend
    if args.split == "fresh" and args.output.resolve().is_relative_to(ROOT):
        p.error("Keep the fresh split outside this repository")
    if args.output.exists():
        p.error(f"{args.output} already exists. Choose a new --output.")
    return args


def main(argv=None):
    args = arguments(argv)
    if not args.generate_only:
        # Check scorer dependencies and resolve the image before spending a model call.
        from evaluate import run
        from runtime import image_id
        image = image_id(args.image)

    starter = (ROOT / "solvers/starter.py").read_text()
    candidate = "local" if args.backend == "vllm" or args.from_run else "astra"
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    if args.backend == "vllm":
        source = local_model.generate(
            args.output / "generation", args.model, args.port, seed=args.seed,
            temperature=args.temperature, max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort, revision=args.revision)
    elif args.from_run:
        source = local_model.saved_source(args.from_run / "generation")
    else:
        source = (ROOT / "solvers/astra.py").read_text()
        receipt = local_model.read(ROOT / "agent/generation.json")
        if local_model.digest(source.encode()) != receipt["source_sha256"]:
            raise ValueError("Frozen Astra source changed")
        local_model.messages()  # also check the starter against the archived prompt

    check_source(source)
    if args.generate_only:
        print("Saved", args.output / "generation/submission.py")
        return
    practice = args.practice / "practice" if args.practice else None
    dest = args.output / args.split
    report = asyncio.run(run(dest, {"starter": starter, candidate: source}, image,
                             args.split, practice, candidate=candidate))
    print("Results:", dest)
    if any(r["failures"] for r in report.values()):
        raise SystemExit("Incomplete evaluation. See records.jsonl for failures.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, SyntaxError, subprocess.CalledProcessError) as exc:
        raise SystemExit(str(exc)) from exc
