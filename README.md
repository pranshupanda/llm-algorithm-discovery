# LLM algorithm discovery

Can a program written by an LLM improve on single-site mutation when both
programs get the same number of objective evaluations?

This CSCI 5144 project uses the synthetic Ehrlich sequence benchmark.
The [problem settings](benchmark/genbo.py) follow [GenBO, Section 6.2](https://arxiv.org/abs/2510.25240).
The [host scorer](benchmark/score.py) starts each optimizer with 128 scored
sequences, then charges 32 batches of 128 candidates. Each repeat and each
infeasible candidate costs one evaluation. Only the host can draw starting
sequences. Final simple regret is one minus the highest objective value
observed, including the starting examples. Lower is better.

The evaluator and worker come from the collaborative
[protein-design-bo project](https://github.com/pranshupanda/protein-design-bo).
