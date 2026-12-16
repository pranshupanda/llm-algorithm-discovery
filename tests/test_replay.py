"""Check the saved evidence, selection rule and two original interfaces."""
import asyncio
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import os
import sys
import unittest
from unittest.mock import patch

import torch

import run
from analysis import report

os.environ["EHRLICH_PRESET_SET"] = "small128"
import disclosure
import evaluator


class ArchiveTests(unittest.TestCase):
    def test_saved_results(self):
        report.check_archive()
        with redirect_stdout(StringIO()):
            report.search()
        groups, rules = report.disclosure_data()
        self.assertEqual([len(rows) for rows in groups.values()], [5, 5, 5])
        self.assertEqual([rules[k]["reached_ceiling"] for k in ("product", "mean")], [38, 0])

    def test_practice_curves(self):
        curves = report.practice_curves()
        self.assertEqual(set(curves), {"astra", "qwen", "gptoss", *report.GROUPS})
        for name, values in curves.items():
            self.assertEqual(len(values), 10 if name in report.GROUPS else 41)
            self.assertEqual(values, sorted(values))
        self.assertAlmostEqual(curves["astra"][-1], 0.2003952)
        self.assertAlmostEqual(curves["interface"][-1], 0.1634239)

    def test_failed_proposal_keeps_previous_program(self):
        turns = [
            dict(turn=0, practice_gain="0"),
            dict(turn=1, practice_gain=".4", failures=0, selected=1),
            dict(turn=2, practice_gain=".8", failures=1, selected=0),
        ]
        history = report.selection_history(turns, 2)
        self.assertEqual([t["turn"] for t in history], [0, 1, 1])

    def test_keep_first_tie_and_skip_missing_scores(self):
        turns = [dict(turn=i, practice_gain="") for i in range(41)]
        for i, score in [(0, ".1"), (2, ".2"), (3, ".2"), (4, ".2000000001")]:
            turns[i]["practice_gain"] = score
        self.assertEqual(report.select(turns), (2, .2))
        with self.assertRaises(ValueError):
            report.select(turns[:-1])

    def test_incompatible_replays(self):
        for args in (["full_disclosure", "--heldout"], ["starter", "--rule", "mean"],
                     ["astra_44", "--internal-seed", "2"], ["starter", "--seed", "-1"]):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                run.arguments(args)


class EvaluatorTests(unittest.TestCase):
    def test_interfaces_match(self):
        with redirect_stdout(StringIO()):
            fn, length, states = evaluator.setup_ehrlich_problem("s128_med", seed=1)
        self.assertEqual((length, states), (128, 20))
        pool = fn.sample_initial(110)
        values = fn(pool).flatten()
        instance = disclosure.Instance("s128_med", 1)
        self.assertEqual(pool[:10].tolist(), instance.initial["x"])
        self.assertEqual(values[:10].tolist(), instance.initial["y"])
        self.assertEqual(values.max().item(), instance.random_best)

    def test_archived_astra_program(self):
        with patch.object(evaluator, "PRESETS", {"s128_easy": evaluator.PRESETS["s128_easy"]}), \
                patch.object(evaluator, "SEEDS", (1,)), patch.object(evaluator, "QUERY_BUDGET", 2), \
                redirect_stdout(StringIO()):
            result = evaluator.evaluate(str(report.SOLVERS / "search/astra_44.py"))
        self.assertIn("raw_best", result.metrics, result.artifacts)
        self.assertIn("/2 queries infeasible", result.artifacts["feedback"])

    def test_original_budget(self):
        with redirect_stdout(StringIO()):
            fn, _, _ = evaluator.setup_ehrlich_problem("s128_easy", seed=1)
        f = evaluator._BudgetedEvalFn(fn, 100)
        rows = f.sample_initial(100)
        self.assertEqual(f.used, 0)
        self.assertEqual(f(rows).shape, (100, 1))
        with self.assertRaises(evaluator.EvaluationBudgetExceeded):
            f(rows[0])

    def test_worker_budget_and_repeats(self):
        instance = disclosure.Instance("s128_easy", 1)
        rows = instance.handle({"sample": 100})
        self.assertEqual(rows, instance.handle({"sample": 100}))
        self.assertEqual(instance.used, 0)
        with self.assertRaises(ValueError):
            instance.handle({"sample": 2049})
        instance.handle({"evaluate": [rows[0]] * 100})
        self.assertEqual(instance.used, 100)
        with self.assertRaises(ValueError):
            instance.handle({"evaluate": rows[:1]})

    def test_only_aggregation_changes(self):
        product, average = [disclosure.Instance("s128_easy", 1, rule)
                            for rule in ("product", "mean")]
        self.assertEqual(product.initial["x"], average.initial["x"])
        x = product.fn.initial_solution(110)
        self.assertTrue(torch.equal(x, average.fn.initial_solution(110)))
        pieces = torch.stack([
            disclosure.motif_search(solution=x, motif=m, spacing=s, mode="present", quantization=4)
            for m, s in zip(product.fn.motifs, product.fn.spacings, strict=True)
        ])
        self.assertTrue(torch.equal(product.fn(x).flatten(), pieces.prod(0).flatten()))
        self.assertTrue(torch.equal(average.fn(x).flatten(), pieces.mean(0).flatten()))
        for instance in (product, average):
            self.assertEqual(instance.random_best, float(instance.fn(x).max()))
        self.assertNotEqual(product.random_best, average.random_best)
        a, b = torch.nonzero(product.fn.transition_matrix == 0)[0].tolist()
        invalid = [a, b] + [b] * 126
        for instance in (product, average):
            self.assertEqual(instance.handle({"evaluate": [invalid]}), [None])
            self.assertEqual((instance.used, instance.infeasible), (1, 1))

    def test_disclosure_worker(self):
        source = """def solve(initial, sample, evaluate):
    rows = sample(110)
    assert rows[:10] == initial['x']
    evaluate(rows[10:])
"""
        command = [sys.executable, "-I", "-u", str(run.BENCHMARK / "worker.py")]
        result = asyncio.run(disclosure.run_instance(source, "s128_easy", 1, command))
        self.assertIsNone(result["failure"])
        self.assertEqual(result["used"], 100)
        self.assertEqual(result["score"], 0)


if __name__ == "__main__":
    unittest.main()
