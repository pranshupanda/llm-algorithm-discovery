"""Exercise both authoring paths without Docker or a model server."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run
from agent import local_model
from evaluate import verify_practice


def response(text, reason="stop"):
    return {"choices": [{"message": {"content": text}, "finish_reason": reason}]}


class TestBackends(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "local"
        self.output = ["--output", str(self.folder)]
        self.generate = ["--backend", "vllm", "--model", "sample", "--generate-only", *self.output]
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(StringIO()))

    @patch("agent.local_model.complete")
    def test_one_message_pair_and_offline_replay(self, complete):
        code = "def solve(initial, evaluate): pass\n"
        complete.return_value = response("```python\n" + code + "```")
        run.main(self.generate)
        complete.assert_called_once()
        port, payload = complete.call_args.args
        self.assertEqual((port, payload["model"], payload["n"]), (8000, "sample", 1))
        self.assertNotIn("tools", payload)
        system, user = payload["messages"]
        self.assertEqual([system["role"], user["role"]], ["system", "user"])
        self.assertIn((run.ROOT / "solvers/starter.py").read_text(), user["content"])
        self.assertEqual(local_model.saved_source(self.folder / "generation"), code)
        with self.assertRaises(SystemExit):
            run.main(self.generate)  # never overwrite a previous attempt
        with patch("runtime.image_id", return_value="sha256:mock"), \
                patch("evaluate.run", new_callable=AsyncMock, return_value={}) as grade:
            run.main(["--from-run", str(self.folder), "--output", str(self.root / "again")])
            self.assertEqual(grade.await_args.args[1]["local"], code)
            self.assertEqual(grade.await_args.kwargs["candidate"], "local")
        complete.assert_called_once()
        (self.folder / "generation/submission.py").write_text(code + "# changed")
        with self.assertRaises(ValueError):
            local_model.saved_source(self.folder / "generation")

    @patch("agent.local_model.complete")
    def test_default_replays_astra(self, complete):
        with patch("runtime.image_id", return_value="sha256:mock"), \
                patch("evaluate.run", new_callable=AsyncMock, return_value={}) as grade:
            run.main(self.output)
            self.assertEqual(grade.await_args.args[1]["astra"], (run.ROOT / "solvers/astra.py").read_text())
            self.assertEqual(grade.await_args.kwargs["candidate"], "astra")
        complete.assert_not_called()

    @patch("agent.local_model.complete")
    def test_bad_requests_stop_before_generation(self, complete):
        for args in (["--backend", "vllm"], ["--model", "sample"],
                     [*self.generate, "--split", "paper"], [*self.generate, "--from-run", "old"]):
            with self.assertRaises(SystemExit):
                run.main(args)
        complete.assert_not_called()

    @patch("agent.local_model.complete")
    def test_truncation_is_one_failed_attempt(self, complete):
        complete.return_value = response("unfinished", reason="length")
        with self.assertRaisesRegex(ValueError, "complete text"):
            run.main(self.generate)
        self.assertTrue((self.folder / "generation/failure.json").exists())
        self.assertFalse((self.folder / "generation/submission.py").exists())
        complete.assert_called_once()

    @patch("agent.local_model.complete")
    def test_python_only(self, complete):
        complete.return_value = response("import ctypes")
        with self.assertRaisesRegex(ValueError, "Python-only"):
            run.main(self.generate)

    def test_local_qualification(self):
        setup = {"programs": {"starter": "first", "local": "second"}, "split": "fresh"}
        practice = dict(setup, split="practice")
        (self.root / "setup.json").write_text(json.dumps(practice))
        records = self.root / "records.jsonl"
        rows = [dict(pair=i, preset=p, method=m, used=4096, failure=None,
                     regret_by_round=[1.0] + [regret] * 32)
                for i in (1, 2, 3) for p in ("m15", "m32", "m64")
                for m, regret in (("starter", .5), ("local", .25))]
        records.write_text("".join(json.dumps(r) + "\n" for r in rows))
        verify_practice(self.root, setup, "local")
        with self.assertRaises(ValueError):
            verify_practice(self.root, dict(setup, programs={}), "local")
        rows[-1]["failure"] = "timeout"
        records.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaisesRegex(ValueError, "did not qualify"):
            verify_practice(self.root, setup, "local")
