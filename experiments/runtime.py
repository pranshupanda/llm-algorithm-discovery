"""Host side of the original Docker evaluation path."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "benchmark"
sys.path.insert(0, str(PUBLIC))

from score import Instance, run_instance


def digest(data):
    return hashlib.sha256(data).hexdigest()


class PairedInstance(Instance):
    def result(self, failure=None):
        fingerprint = digest(json.dumps(self.initial, sort_keys=True).encode())
        return dict(super().result(failure), initial_sha256=fingerprint)


def image_id(tag):
    return subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", tag], text=True
    ).strip()


async def evaluate(source, preset, seed, image):
    if not image.startswith("sha256:"):
        raise ValueError("Expected a local Docker image ID")
    name = "course-eval-" + uuid.uuid4().hex
    command = [
        "docker", "run", "--rm", "--pull=never", "--name", name, "-i",
        "--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--pids-limit=128", "--memory=3g", "--memory-swap=3g", "--cpus=8", "--user=65534:65534",
        "--tmpfs=/tmp:rw,nosuid,nodev,exec,size=128m", "--workdir=/tmp",
        "--env=OMP_NUM_THREADS=8", "--env=MKL_NUM_THREADS=8", "--env=OPENBLAS_NUM_THREADS=8",
        image, "python", "-I", "-u", "-c", (PUBLIC / "worker.py").read_text(),
    ]
    try:
        return await run_instance(source, preset, seed, command, private=True, instance_factory=PairedInstance)
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=30)
