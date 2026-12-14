"""Run with python -m unittest discover -s experiments."""
import unittest

from controls import variant
from evaluate import PRACTICE, PRESETS, selection
from policy import check_source
from runtime import PairedInstance, ROOT
from score import summary


class TestEvaluation(unittest.TestCase):
    def test_no_sampler_and_no_extra_batch(self):
        instance = PairedInstance("m15", 1)
        self.assertEqual(set(instance.initial), {"x", "y", "preset"})
        rows = instance.initial["x"]
        self.assertEqual(len(rows), 128)
        for bad in ({"sample": 2048}, {"sample_initial": 110},
                    {"evaluate": rows[:-1]}, {"evaluate": rows, "sample": 1}):
            with self.assertRaises(ValueError):
                instance.handle(bad)
        for _ in range(32):
            self.assertEqual(instance.handle({"evaluate": rows}), instance.initial["y"])
        with self.assertRaises(ValueError):
            instance.handle({"evaluate": rows})
        self.assertEqual(instance.used, 4096)
        self.assertEqual(len(instance.regret_curve), 33)

    def test_selection(self):
        rows = [dict(method=m, pair=i, preset=p, failure=None, used=4096,
                     regret_by_round=[1.0] + [0.5] * 32)
                for m in ("starter", "astra") for i in PRACTICE for p in PRESETS]
        self.assertEqual(selection(rows), "starter")
        rows[-1]["regret_by_round"][-1] = 0.25
        self.assertEqual(selection(rows), "astra")
        rows[-1]["failure"] = "timeout"
        self.assertIsNone(selection(rows))
        self.assertIsNone(summary(rows)["mean_simple_regret"])
        with self.assertRaises(ValueError):
            selection(rows[:-1])

    def test_local_selection(self):
        rows = [dict(method=m, pair=i, preset=p, failure=None, used=4096,
                     regret_by_round=[1.0] + [score] * 32)
                for m, score in (("starter", .5), ("local", .3))
                for i in PRACTICE for p in PRESETS]
        self.assertEqual(selection(rows, "local"), "local")
        for row in rows:
            if row["method"] == "local":
                row["regret_by_round"][-1] = .5 - 1e-10
        self.assertEqual(selection(rows, "local"), "starter")
        rows[-1]["used"] = 3968
        self.assertIsNone(selection(rows, "local"))

    def test_each_model_must_beat_the_starter(self):
        rows = [dict(method=m, pair=i, preset=p, failure=None, used=4096,
                     regret_by_round=[1.0] + [score] * 32)
                for m, score in (("starter", .5), ("astra", .2), ("gpt_oss", .6))
                for i in PRACTICE for p in PRESETS]
        self.assertEqual(selection(rows, "astra"), "astra")
        self.assertEqual(selection(rows, "gpt_oss"), "starter")

    def test_controls(self):
        source = (ROOT / "solvers/astra.py").read_text()
        random = variant(source, "random_batch")
        disabled = variant(source, "no_feasibility")
        for code in (random, disabled):
            check_source(code)
            compile(code, "submission.py", "exec")
        self.assertIn("batch_rng.choice(n, 128, replace=False)", random)
        self.assertEqual(disabled.count("0.0*fc*"), 2)
        with self.assertRaises(ValueError):
            variant(source + "# modified", "random_batch")

    def test_static_policy(self):
        with self.assertRaises(ValueError):
            check_source("import ctypes")
        check_source("import numpy as np")


if __name__ == "__main__":
    unittest.main()
