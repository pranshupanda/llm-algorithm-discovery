"""Run the verified Harbor artifact with the separate host Python environment."""
import asyncio
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from evaluate import run

if __name__ == "__main__":
    artifact, dest, image = sys.argv[1:]
    asyncio.run(run(Path(dest), {"astra": Path(artifact).read_text()}, image))
