"""
Ehrlich test functions (Stanton et al., 2024, arXiv:2407.00236) wrapped for BO.

An Ehrlich function f: V^L -> {-inf} U [0, 1] scores a length-L sequence over v states:
  - Feasibility (Eq. 1): x must have non-zero probability under a banded, ergodic
    discrete Markov process (DMP). Any banned transition x[l-1] -> x[l] gives -inf.
  - Objective (Eqs. 2-3): the product over c spaced motifs of how much of each motif
    is present, rounded down to q levels. f = 1 iff every motif is fully present.
Uniform random sequences are almost always infeasible (Sec. 3.1), so initial points
should be drawn from the DMP (App. B.3), see `sample_initial` below.
"""
import os
import torch
import numpy as np

# holo's constructor multiplies small matrices ~v^2 times; with torch's default
# (one thread per core) this deadlocks on many-core nodes. Cap before poli is used.
torch.set_num_threads(min(8, os.cpu_count() or 1))

from poli.objective_repository import EhrlichHoloBlackBox

# Vocabulary size v. poli reads sequences one character per position, so states are
# the first v amino-acid letters and integer index i maps to alphabet[i].
NUM_STATES = 20

# Fixed seed so every run scores the same problem instances (the seed defines the
# motifs, spacings and transition matrix; App. B).
DEFAULT_SEED = 1

# Difficulty presets: (sequence_length L, n_motifs c, motif_length k, quantization q).
# q is the motif-reward precision from Eq. 2 (must divide k), NOT the alphabet size.
PRESETS = {
    "easiest": (256, 4, 4, 4),
    "easy1":   (512, 4, 4, 4),
    "easy2":   (256, 8, 4, 4),
    "easy3":   (256, 4, 8, 4),
    "med1":    (128, 4, 4, 4),
    "med2":    (256, 16, 4, 4),
    "med3":    (256, 4, 10, 5),
    "hard1":   (256, 4, 4, 2)
}

# Alternative preset sets, chosen with the environment variable EHRLICH_PRESET_SET (the default is the eight above).
# "small128": four types, all with L = 128, spaced evenly in difficulty. Calibrated on problem seeds 14-16: the best
# value random search reaches with 100 queries is about 0.44, 0.16, 0.05 and 0.02 for the four types, and a good
# program gains about +0.06 to +0.08 over random on each, so every type carries signal and none dominates the mean.
PRESET_SETS = {
    "small128": {
        "s128_easy":  (128, 2, 4, 4),
        "s128_med":   (128, 4, 4, 4),
        "s128_hard":  (128, 4, 8, 8),
        "s128_xhard": (128, 8, 4, 4),
    },
}
if os.environ.get("EHRLICH_PRESET_SET"):
    PRESETS = PRESET_SETS[os.environ["EHRLICH_PRESET_SET"]]

def setup_ehrlich_problem(difficulty, seed=DEFAULT_SEED):
    """
    Sets up the Ehrlich Holo BlackBox objective function based on a predefined difficulty level.
    
    Args:
        difficulty (str): The difficulty preset to use.
        seed (int): Seed defining the problem instance.
        
    Returns:
        evaluate_black_box (callable): Function that takes integer index tensor(s) in
            [0, NUM_STATES) and returns evaluated Y tensor (-inf for infeasible inputs).
            Its `sample_initial(n)` attribute draws n feasible sequences from the DMP.
        seq_length (int): The sequence length (L) for the given difficulty.
        num_states (int): The vocabulary size (v), i.e. valid indices are 0..v-1.
    """
    if difficulty not in PRESETS:
        raise ValueError(f"Invalid difficulty. Choose from {list(PRESETS.keys())}")
        
    seq_length, n_motifs, motif_length, quantization = PRESETS[difficulty]
    
    print(f"Setting up Ehrlich Problem ({difficulty})...")
    print(f"Parameters -> L: {seq_length}, Motifs: {n_motifs}, Motif Len: {motif_length}, "
          f"Quantization: {quantization}, States: {NUM_STATES}, Seed: {seed}")
    
    alphabet = list("ACDEFGHIKLMNPQRSTVWY")[:NUM_STATES]  # poli needs single-char tokens
    # Note: poli reseeds python/numpy/torch globally with `seed` here.
    f = EhrlichHoloBlackBox(
        sequence_length=seq_length,
        n_motifs=n_motifs,
        motif_length=motif_length,
        quantization=quantization,
        alphabet=alphabet,
        seed=seed,
    )
    
    def evaluate_black_box(x_tensor):
        """
        Evaluates input sequence tensor(s) containing integer indices.
        Accepts both single sequence (L,) and batched (N, L) tensors.
        """
        is_single_sequence = (x_tensor.ndim == 1)
        
        if is_single_sequence:
            x_tensor = x_tensor.unsqueeze(0)  # Shape (L,) -> (1, L)
            
        x_np_int = x_tensor.cpu().numpy().astype(int)
        
        # Convert integer indices to string tokens expected by poli
        x_np_str = np.array(["".join(alphabet[idx] for idx in row) for row in x_np_int])  # (N,) strings
        
        # Query the black box
        y_np = f(x_np_str)
        
        y_tensor = torch.tensor(y_np, dtype=torch.double)
        
        if is_single_sequence:
            return y_tensor.squeeze()  # Return 0D scalar tensor
            
        return y_tensor.reshape(-1, 1)  # Return shape (N, 1)

    def sample_initial(n_samples=1):
        """
        Samples feasible sequences from the objective's DMP as integer indices.
        Returns shape (N, L). The generator is reseeded on every call, so the same
        n always returns the same sequences.
        """
        x = f.inner_function.initial_solution(n_samples)
        return torch.as_tensor(x).long().reshape(n_samples, seq_length)

    evaluate_black_box.sample_initial = sample_initial

    return evaluate_black_box, seq_length, NUM_STATES


if __name__ == "__main__":
    eval_fn, L, num_states = setup_ehrlich_problem("easiest")

    # Example 1: uniform random sequences are almost always infeasible (-inf)
    random_x = torch.randint(0, num_states, (5, L))
    print(f"\nUniform random scores: {eval_fn(random_x).squeeze().tolist()}")

    # Example 2: DMP samples are feasible (score >= 0)
    dmp_x = eval_fn.sample_initial(5)
    dmp_y = eval_fn(dmp_x)
    print(f"DMP sample scores:     {dmp_y.squeeze().tolist()}")
    print(f"Batch shapes: x {tuple(dmp_x.shape)}, y {tuple(dmp_y.shape)}")

    # Example 3: single sequence (L,) returns a 0-D tensor
    print(f"Single sequence score: {eval_fn(dmp_x[0])}")
