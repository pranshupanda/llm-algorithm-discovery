"""GenBO Ehrlich scorer shared by public practice and frozen evaluations."""
import argparse
import asyncio
import json
import math
import os
import signal
import sys
from pathlib import Path

import torch
from holo.test_functions.closed_form._ehrlich import Ehrlich
from genbo import ALPHABET_SIZE, BATCH, MOTIF_LENGTH, N_INIT, PRESETS, QUANTIZATION, ROUNDS, PROTOCOL

HERE = Path(__file__).resolve().parent
TIME_LIMIT = 300  # Operational backstop, independent of the query budget.
STARTUP_TIMEOUT = 60
torch.set_num_threads(8)


def objective(preset, seed):
    length, motifs = PRESETS[preset]
    return Ehrlich(num_states=ALPHABET_SIZE, dim=length, num_motifs=motifs,
                   motif_length=MOTIF_LENGTH, quantization=QUANTIZATION,
                   noise_std=0.0, random_seed=seed)


class Instance:
    def __init__(self, preset, seed, *, objective_factory=objective):
        self.fn = objective_factory(preset, seed)
        self.length = PRESETS[preset][0]
        # Holo's draws depend on n. GenBO makes a separate initial_solution(128) call.
        x = self.fn.initial_solution(N_INIT)
        y = self.fn(x).reshape(-1).tolist()
        self.initial = dict(preset=preset, x=x.tolist(), y=y)
        self.best = max(y)
        self.regret_curve = [1.0 - self.best]
        self.used = self.infeasible = 0

    def handle(self, request):
        if type(request) is not dict or set(request) != {"evaluate"}:
            raise ValueError("expected one batch evaluation")
        rows = request["evaluate"]
        if type(rows) is not list or len(rows) != BATCH or self.used >= BATCH * ROUNDS:
            raise ValueError("expected one full batch within the round budget")
        if any(type(row) is not list or len(row) != self.length or
               any(type(x) is not int or not 0 <= x < ALPHABET_SIZE for x in row) for row in rows):
            raise ValueError("invalid candidate shape or symbol")
        scores = self.fn(torch.tensor(rows)).reshape(-1).tolist()
        scores = [-1.0 if x == -math.inf else x for x in scores]
        self.used += BATCH
        self.infeasible += scores.count(-1.0)
        self.best = max(self.best, max(scores))
        self.regret_curve.append(1.0 - self.best)
        return scores

    def result(self, failure=None):
        if failure is None and self.used != ROUNDS * BATCH:
            failure = "incomplete rounds"
        return dict(best=self.best, simple_regret=None if failure else self.regret_curve[-1],
                    regret_by_round=self.regret_curve, used=self.used,
                    infeasible=self.infeasible, failure=failure)


async def send(process, obj):
    process.stdin.write(json.dumps(obj, allow_nan=False).encode() + b"\n")
    await process.stdin.drain()


async def receive(process):
    return json.loads(await process.stdout.readline())


async def session(process, instance, source):
    await send(process, source)
    status = await receive(process)
    if status == "load_failure":
        return status
    if status != "loaded":
        raise ValueError("invalid worker handshake")
    await send(process, instance.initial)
    while True:
        request = await receive(process)
        if request == "done":
            return None
        await send(process, instance.handle(request))


async def run_instance(source, preset, seed, command, *, private=False, env=None, cwd=None,
                       instance_factory=Instance, instance_timeout=None):
    limit = TIME_LIMIT if instance_timeout is None else instance_timeout
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("Instance timeout must be positive and finite")
    instance = instance_factory(preset, seed)
    process = await asyncio.create_subprocess_exec(
        *command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL if private else None, limit=1024 * 1024,
        start_new_session=True, env=env, cwd=cwd)
    try:
        # The stock worker emits ready before it receives any submission code.
        if await asyncio.wait_for(receive(process), STARTUP_TIMEOUT) != "ready":
            raise RuntimeError("worker failed startup handshake")
        try:
            failure = await asyncio.wait_for(session(process, instance, source), limit)
        except asyncio.TimeoutError:
            failure = "timeout"
        except (ValueError, BrokenPipeError, ConnectionResetError, RecursionError):
            failure = "invalid request or worker exited"
        return instance.result(failure)
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        # Discard any queued output so a stopped pipe reader cannot block wait().
        if process.stdout:
            while await process.stdout.read(65536):
                pass
        await process.wait()


def summary(results):
    failures = sum(bool(r["failure"]) for r in results)
    curve = None
    if not failures:
        curves = [row["regret_by_round"] for row in results]
        curve = [sum(values) / len(results) for values in zip(*curves, strict=True)]
    return dict(mean_simple_regret=curve[-1] if curve else None, mean_regret_by_round=curve,
                failures=failures, instances=len(results))


async def practice(path, seed):
    source = path.read_text()
    rows = []
    for preset in PRESETS:
        row = await run_instance(source, preset, seed, [sys.executable, "-I", "-u", str(HERE / "worker.py")])
        rows.append(dict(preset=preset, **row))
    print(json.dumps(dict(protocol=PROTOCOL, instance_timeout_seconds=TIME_LIMIT, practice_seed=seed, results=rows, **summary(rows)), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score a submission inside your public development workspace.")
    parser.add_argument("submission", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**31:
        parser.error("public practice seeds must be in [0, 2**31)")
    asyncio.run(practice(args.submission, args.seed))
