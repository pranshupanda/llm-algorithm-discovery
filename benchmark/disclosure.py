"""Public disclosure scorer adapted from open-ehrlich, with a choice of aggregation rule."""
import asyncio
import json
import math
import os
import signal

import torch
from holo.test_functions.closed_form._ehrlich import Ehrlich
from holo.test_functions.elemental import dmp_sample_log_likelihood, motif_search

PRESETS = {
    "s128_easy": (2, 4, 4),
    "s128_med": (4, 4, 4),
    "s128_hard": (4, 8, 8),
    "s128_xhard": (8, 4, 4),
}
N_INIT, BUDGET, LENGTH, STATES = 10, 100, 128, 20
TIME_LIMIT, SAMPLE_LIMIT = 60, 2048
torch.set_num_threads(8)


class MeanEhrlich(Ehrlich):
    """Keep Holo's generator, spacing, quantization and feasibility test.

    All four presets use zero epistasis factor, so the response is the
    motif match fraction. Only the reduction across motifs changes.
    """

    def _evaluate_true(self, X):
        fractions = [
            motif_search(solution=X, motif=motif, spacing=spacing,
                         mode="present", quantization=self._quantization)
            for motif, spacing in zip(self.motifs, self.spacings, strict=True)
        ]
        scores = torch.stack(fractions).mean(dim=0)
        ll = dmp_sample_log_likelihood(samples=X, initial_dist=self.initial_dist,
                                       transition_matrix=self.transition_matrix)
        return torch.where(ll > -math.inf, scores, -math.inf)


def objective(preset, seed, rule):
    cls = {"product": Ehrlich, "mean": MeanEhrlich}[rule]
    motifs, length, quantization = PRESETS[preset]
    return cls(num_states=STATES, dim=LENGTH, num_motifs=motifs,
               motif_length=length, quantization=quantization, random_seed=seed)


class Instance:
    def __init__(self, preset, seed, rule="product"):
        self.fn = objective(preset, seed, rule)
        pool = self.fn.initial_solution(N_INIT + BUDGET)
        values = self.fn(pool).reshape(-1).tolist()
        self.random_best = max(values)
        self.init_best = self.best = max(values[:N_INIT])
        self.initial = {"preset": preset, "x": pool[:N_INIT].tolist(), "y": values[:N_INIT]}
        self.used = self.infeasible = 0

    def handle(self, request):
        if type(request) is not dict or len(request) != 1:
            raise ValueError("expected one operation")
        if "sample" in request:
            n = request["sample"]
            if type(n) is not int or not 1 <= n <= SAMPLE_LIMIT:
                raise ValueError("invalid sample size")
            return self.fn.initial_solution(n).reshape(n, LENGTH).tolist()
        rows = request.get("evaluate")
        if type(rows) is not list or not 1 <= len(rows) <= BUDGET - self.used:
            raise ValueError("invalid batch size or exhausted query budget")
        if any(type(row) is not list or len(row) != LENGTH or
               any(type(x) is not int or not 0 <= x < STATES for x in row) for row in rows):
            raise ValueError("expected 128 integer symbols per row")
        self.used += len(rows)
        scores = self.fn(torch.tensor(rows)).reshape(-1).tolist()
        self.best = max(self.best, max(scores))
        self.infeasible += sum(not math.isfinite(x) for x in scores)
        return [x if math.isfinite(x) else None for x in scores]

    def result(self, failure=None):
        score = self.best - self.random_best
        if failure:
            score = -10 if failure == "load_failure" else -5
        return dict(score=score, best=self.best, initial_best=self.init_best,
                    random_best=self.random_best, used=self.used,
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


async def run_instance(source, preset, seed, command, rule="product"):
    instance = Instance(preset, seed, rule)
    process = await asyncio.create_subprocess_exec(
        *command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        limit=1024 * 1024, start_new_session=True)
    try:
        # The stock worker emits ready before it receives any submission code.
        if await asyncio.wait_for(receive(process), 60) != "ready":
            raise RuntimeError("worker failed startup handshake")
        try:
            failure = await asyncio.wait_for(session(process, instance, source), TIME_LIMIT)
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
    scores = [r["score"] for r in results]
    successes = [r["best"] for r in results if not r["failure"]]
    return dict(mean_gain=sum(scores) / len(scores),
                mean_best_successful=sum(successes) / len(successes) if successes else None,
                failures=len(scores) - len(successes), instances=len(scores))
