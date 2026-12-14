"""Replay the saved response through Harbor, with the real scorer on the host."""
import asyncio
from hashlib import sha256
import json
import os
from pathlib import Path

from harbor.agents.base import BaseAgent
from harbor.models.verifier.result import VerifierResult
from harbor.verifier.base import BaseVerifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "solvers/astra.py"


def check_digest(data, record, key):
    expected = json.loads((HERE / record).read_text())[key]
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Mismatch with the original {key}")


class Replay(BaseAgent):
    @staticmethod
    def name():
        return "astra-replay"

    def version(self):
        return "1"

    async def setup(self, environment):
        pass

    async def run(self, instruction, environment, context):
        check_digest(instruction.strip().encode(), "config.json", "prompt_sha256")
        check_digest(SOURCE.read_bytes(), "generation.json", "source_sha256")
        await environment.upload_file(SOURCE, "/app/submission.py")


class Practice(BaseVerifier):
    async def verify(self):
        submitted = self.trial_paths.artifacts_dir / "app/submission.py"
        if submitted.is_symlink() or submitted.read_bytes() != SOURCE.read_bytes():
            raise ValueError("Harbor artifact differs from the frozen submission")
        check_digest(submitted.read_bytes(), "generation.json", "source_sha256")
        dest = self.trial_paths.verifier_dir / "practice"
        python = ROOT / ".venv/bin/python"
        process = await asyncio.create_subprocess_exec(
            str(python), str(HERE / "grade.py"), str(submitted.resolve()), str(dest.resolve()),
            os.environ.get("WORKER_IMAGE", "llm-worker:local"))
        if await process.wait():
            raise RuntimeError("Host evaluation failed")
        stats = json.loads((dest / "summary.json").read_text())["astra"]
        regret = stats["mean_simple_regret"]
        return VerifierResult(rewards={"reward": 0.0 if regret is None else 1.0 - regret})
