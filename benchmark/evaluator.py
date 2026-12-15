import importlib.util
import math
import os
import sys
import time
import traceback
import torch

# Assuming ehrlich.py is in the same directory or Python path
from ehrlich import setup_ehrlich_problem, PRESETS
try:
    from skydiscover.optimize.evaluation.evaluation_result import EvaluationResult
except ImportError:  # standalone use (src/agentloop): the same two-field result, without needing SkyDiscover installed
    from dataclasses import dataclass, field

    @dataclass
    class EvaluationResult:
        metrics: dict
        artifacts: dict = field(default_factory=dict)

# What is scored: how much better the program does than random search, given
# the same starting data and the same number of queries.
#
# The previous version scored the raw best value found in 15 queries, and the
# search learned that the safest way to maximize that was to spend every query
# on random feasible draws -- an "optimizer" with no optimization in it. Scoring
# the gain over a same-budget random searcher makes that strategy worth ~0, so
# only a method that actually improves on random draws can score above zero.
#
# Every instance hands the program N_INIT feasible, already-evaluated points for
# free, so the whole query budget goes to the optimization loop rather than to
# seeding it -- with only 5 loop queries, the old budget left too little room for
# any method to move the objective measurably.
N_INIT = 10          # free, pre-evaluated starting points given to every program
# eval_fn queries the program may spend; also run(iterations=...). Set per run
# from the environment so the prompt's stated budget and the enforced one come
# from the same job script; 20 queries proved too few for any method to pull
# clearly ahead of random search on these objectives.
QUERY_BUDGET = int(os.environ.get("QUERY_BUDGET", "20"))

# Wall-clock limit per instance, enforced here rather than left to skydiscover's
# whole-evaluation timeout. A skydiscover timeout leaves the program running in
# a thread that can never be killed (it kept one job alive for hours), and in
# gain mode it scores 0.0, above every program that does worse than random.
# Checked on every eval_fn call and again when run() returns, so an over-long
# instance ends as an ordinary crash (-5) and the evaluation returns in time.
INSTANCE_TIME_LIMIT = float(os.environ.get("INSTANCE_TIME_LIMIT", "60"))

# Problem seeds per preset. The seed defines motifs, spacings and the feasibility
# structure, so averaging over several stops a program from scoring well because
# one fixed instance happened to suit it.
SEEDS = tuple(int(x) for x in os.environ.get("PROBLEM_SEEDS", "1 2 3").split())   # e.g. PROBLEM_SEEDS=1 for a single seed

# Which number the search optimizes, read per evaluation from the environment:
#   gain  best found minus what same-budget random search found (default)
#   raw   best objective value found, with no random-search correction
# Both modes record every number (raw_best, gain_over_random, gain_over_init),
# so runs under different modes can be compared on the same measures.
SCORE_MODES = ("gain", "raw")

# Distinct penalties so the search can tell the failure modes apart. All finite:
# combined_score is a mean, so a single -inf would collapse every failing program
# to the same value. A program that never loads forfeits every instance and is
# punished harder than one that crashes on a single instance.
COMPILE_ERROR_PENALTY = -10.0  # program never loaded, so no instance ever ran
RUNTIME_ERROR_SCORE = -5.0     # loaded, but this one instance raised

# skydiscover renders a "feedback" artifact into the next prompt, truncated at
# 2000 characters, so each exception message is capped well below that.
MAX_MESSAGE_CHARS = 300


class EvaluationBudgetExceeded(RuntimeError):
    """Raised when a program spends more real queries than its budget allows."""


class InstanceTimeLimitExceeded(RuntimeError):
    """Raised when a program runs past INSTANCE_TIME_LIMIT on one instance."""


class _BudgetedEvalFn:
    """Wraps eval_fn: enforces the query budget and records what was really observed.

    The best value is taken from here, not from run()'s return value: a program
    could otherwise return any number it likes. Only what actually came back from
    the objective counts.
    """

    def __init__(self, eval_fn, budget: int):
        self._eval_fn = eval_fn
        self._budget = budget
        self.used = 0
        self.infeasible = 0
        self.best = -math.inf
        self.sample_initial = eval_fn.sample_initial  # drawing candidates is free
        self.started = time.monotonic()

    def check_time(self):
        elapsed = time.monotonic() - self.started
        if elapsed > INSTANCE_TIME_LIMIT:
            raise InstanceTimeLimitExceeded(
                f"this instance has run {elapsed:.0f}s, over the {INSTANCE_TIME_LIMIT:.0f}s "
                f"limit per instance ({self.used} of {self._budget} queries used)."
            )

    def __call__(self, x_tensor):
        self.check_time()
        n = 1 if x_tensor.ndim == 1 else x_tensor.shape[0]
        if self.used + n > self._budget:
            raise EvaluationBudgetExceeded(
                f"this call evaluates {n} sequence(s), which would bring total "
                f"eval_fn queries to {self.used + n}, over the "
                f"{self._budget}-sequence budget for this instance "
                f"({self.used} already used)."
            )
        self.used += n
        y = self._eval_fn(x_tensor)
        flat = y.reshape(-1)
        finite = flat[torch.isfinite(flat)]
        self.infeasible += int(flat.numel() - finite.numel())
        if finite.numel():
            self.best = max(self.best, finite.max().item())
        return y


def _describe(exc: Exception, program_path: str) -> str:
    """One-line exception summary, located to the agent's own code.

    Only frames from the agent's file are reported. Frames inside the objective
    would reveal its implementation, which the agent must treat as a black box.
    """
    message = f"{type(exc).__name__}: {exc}"[:MAX_MESSAGE_CHARS]
    program = os.path.abspath(program_path)
    frames = [f for f in traceback.extract_tb(exc.__traceback__)
              if os.path.abspath(f.filename) == program]
    if frames:
        f = frames[-1]
        return f"{message} (line {f.lineno}, in {f.name}: `{(f.line or '').strip()}`)"
    # No frame in the agent's file: a SyntaxError (whose message already names the
    # line), or a failure inside the objective, whose location is withheld.
    return message


def _instance_label(difficulty: str) -> str:
    """Neutral name for a preset in agent-visible feedback."""
    return f"instance {list(PRESETS).index(difficulty) + 1}"


def _finite_max(y: torch.Tensor) -> float:
    y = y.reshape(-1)
    y = y[torch.isfinite(y)]
    return y.max().item() if y.numel() else -math.inf


def _run_instance(agent_module, difficulty: str, seed: int):
    """Run the program on one (preset, seed). Returns (best, gain, gain_over_init, used, infeasible)."""
    eval_fn, L, num_states = setup_ehrlich_problem(difficulty, seed=seed)

    # One deterministic draw supplies both the free starting data and the random
    # baseline: the program receives the first N_INIT points, and the baseline is
    # what a random searcher would have reached by evaluating the other
    # QUERY_BUDGET draws. These evaluations are the evaluator's own and are not
    # charged to the program.
    pool = eval_fn.sample_initial(N_INIT + QUERY_BUDGET)
    pool_y = eval_fn(pool)
    init_x, init_y = pool[:N_INIT].clone(), pool_y[:N_INIT].clone()
    init_best = _finite_max(init_y)
    random_best = _finite_max(pool_y)

    budgeted = _BudgetedEvalFn(eval_fn, QUERY_BUDGET)
    bounds = torch.tensor([[0] * L, [num_states - 1] * L], dtype=torch.double)
    bo_loop = agent_module.BayesianOptimizationLoop(
        eval_fn=budgeted, bounds=bounds, seq_length=L, num_states=num_states)
    bo_loop.train_x, bo_loop.train_y = init_x, init_y
    budgeted.started = time.monotonic()  # time the program only, not setup
    bo_loop.run(iterations=QUERY_BUDGET)
    budgeted.check_time()

    best = max(init_best, budgeted.best)
    return best, best - random_best, best - init_best, budgeted.used, budgeted.infeasible


def evaluate(program_path: str) -> EvaluationResult:
    """
    Scores the agent's Bayesian Optimization loop by its gain over same-budget
    random search, averaged over SEEDS, across all Ehrlich difficulties.

    Returns an EvaluationResult rather than a plain dict: skydiscover turns a dict
    into metrics alone, so only an EvaluationResult carries the "feedback"
    artifact that tells the agent WHY an instance scored as it did.
    """
    # A program that does not import at all -- SyntaxError, bad import, anything
    # raised at module scope -- never reaches a single instance, so it scores the
    # compile penalty rather than letting the exception escape evaluate().
    try:
        spec = importlib.util.spec_from_file_location("agent_program", program_path)
        agent_module = importlib.util.module_from_spec(spec)
        sys.modules["agent_program"] = agent_module
        spec.loader.exec_module(agent_module)
    except Exception as e:
        detail = _describe(e, program_path)
        print(f"  program failed to load, scoring {COMPILE_ERROR_PENALTY} -> {detail}")
        metrics = {f"{difficulty}_score": COMPILE_ERROR_PENALTY for difficulty in PRESETS}
        metrics["combined_score"] = COMPILE_ERROR_PENALTY
        feedback = (f"The program failed to import, so no instance ran and every "
                    f"instance scored {COMPILE_ERROR_PENALTY}.\n{detail}")
        return EvaluationResult(metrics=metrics, artifacts={"feedback": feedback})

    mode = os.environ.get("SCORE_MODE", "gain")
    if mode not in SCORE_MODES:
        raise ValueError(f"SCORE_MODE must be one of {SCORE_MODES}, got {mode!r}")

    metrics = {}
    raws, gains, gains_over_init = [], [], []
    # Failure description -> instances it hit, so an error repeated on every
    # instance is reported once rather than many times.
    failures = {}
    summary = []

    for difficulty in PRESETS:
        scores, raw, gain, over_init, used, infeasible = [], [], [], [], 0, 0
        for seed in SEEDS:
            # One instance must not sink the whole evaluation: a program that OOMs
            # on the longest sequence still gets credit for the instances it ran.
            try:
                b, g, g_init, u, inf = _run_instance(agent_module, difficulty, seed)
                scores.append(g if mode == "gain" else b)
                raw.append(b); gain.append(g); over_init.append(g_init)
                used += u; infeasible += inf
            except Exception as e:
                detail = _describe(e, program_path)
                print(f"  [{difficulty}, seed {seed}] failed, scoring {RUNTIME_ERROR_SCORE} -> {detail}")
                scores.append(RUNTIME_ERROR_SCORE)
                failures.setdefault(f"raised {detail}, scored {RUNTIME_ERROR_SCORE}",
                                    []).append(difficulty)
        score = sum(scores) / len(scores)
        metrics[f"{difficulty}_score"] = score
        raws.extend(raw); gains.extend(gain); gains_over_init.extend(over_init)
        ran = len(over_init)
        if ran:
            summary.append(
                f"- {_instance_label(difficulty)}: best {sum(raw) / ran:.4f}, "
                f"gain over random search {sum(gain) / ran:+.4f}, "
                f"gain over starting data {sum(over_init) / ran:+.4f}, "
                f"{infeasible}/{used} queries infeasible")

    metrics["combined_score"] = sum(metrics[f"{d}_score"] for d in PRESETS) / len(PRESETS)
    # Tracking metrics, recorded in both modes; averaged over instances that ran.
    if raws:
        metrics["raw_best"] = sum(raws) / len(raws)
        metrics["gain_over_random"] = sum(gains) / len(gains)
        metrics["gain_over_init"] = sum(gains_over_init) / len(gains_over_init)

    lines = []
    if failures:
        total = len(PRESETS)
        lines.append("Penalized instances:")
        for description, hit in failures.items():
            hit = sorted(set(hit), key=list(PRESETS).index)
            where = ("every instance" if len(hit) == total
                     else ", ".join(_instance_label(d) for d in hit))
            lines.append(f"- {len(hit)}/{total} ({where}): {description}")
    if summary:
        lines.append("Per-instance results (averaged over problem seeds):")
        lines.extend(summary)
    return EvaluationResult(metrics=metrics, artifacts={"feedback": "\n".join(lines)})
