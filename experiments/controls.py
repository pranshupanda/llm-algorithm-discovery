"""Two optional changes to the frozen submission for follow-up comparisons."""
from hashlib import sha256

FROZEN = "431511578c4d06235b3c97d850190147da40243028f775a1d8bed0e16627422a"
CONTROLS = ("random_batch", "no_feasibility")


def variant(source, name):
    if sha256(source.encode()).hexdigest() != FROZEN:
        raise ValueError("The controls require the original Astra program")
    # Keep the cost of computing unused predictions and the original random
    # draws. These comparisons concern query efficiency, not speedups.
    if name == "random_batch":
        edits = [
            ("    seen = set()", "    batch_rng = np.random.default_rng(72032)\n    seen = set()"),
            ("        rows = pool[picks]",
             "        picks = batch_rng.choice(n, 128, replace=False)\n        rows = pool[picks]"),
        ]
    elif name == "no_feasibility":
        edits = [
            ("g += fc*rng.uniform", "g += 0.0*fc*rng.uniform"),
            ("violation = fc*", "violation = 0.0*fc*"),
        ]
    else:
        raise ValueError(name)
    for before, after in edits:
        if source.count(before) != 1:
            raise ValueError(f"Expected a unique edit at {before}")
        source = source.replace(before, after)
    return source
