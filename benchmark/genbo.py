"""Shared GenBO Figure 2 Ehrlich protocol. See HANDOFF.md for sources."""
PROTOCOL = "genbo-ehrlich-v1"
PRESETS = {"m15": (15, 2), "m32": (32, 2), "m64": (64, 8)}
ALPHABET_SIZE, MOTIF_LENGTH, QUANTIZATION = 20, 4, 4
N_INIT, ROUNDS, BATCH = 128, 32, 128


def settings():
    presets = {name: dict(length=length, motifs=motifs) for name, (length, motifs) in PRESETS.items()}
    return dict(protocol=PROTOCOL, presets=presets, alphabet_size=ALPHABET_SIZE,
                motif_length=MOTIF_LENGTH, quantization=QUANTIZATION, initial=N_INIT,
                rounds=ROUNDS, batch=BATCH, optimum=1, infeasible=-1,
                metric="mean_simple_regret", direction="minimize")
