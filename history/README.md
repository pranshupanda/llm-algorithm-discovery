# Earlier experiments

The earlier experiments help explain why we limited the information that
the model and its program could use. The experiments used different rules.
Each table below compares programs within one experiment.

Run `python3 analysis/history.py` from the repository root to check the
program files and reproduce the tables from saved records. The script
never executes the archived programs. Some use C or an older sampling
interface, so the current Python runner excludes them.

## What did Astra do with practice feedback?

In an earlier search, Astra wrote five programs for the same three sequence
lengths we use today. The [first prompt](feedback/proposal-01.txt) included
the starter and its practice results. Later prompts included the best
program so far and feedback from practice. Each program could compile C
and had 60 seconds per instance.

Mean practice regret fell from 0.4334 for the starter to 0.1111 for
proposal 1 and 0.0278 for proposal 2. [Proposal 3](feedback/proposal-03.py)
was the first to achieve zero regret on all nine practice instances.
The [selection rule](feedback/selection.json) kept it when proposals 4 and 5 tied.

### Evidence of reverse engineering

The [prompt for proposal 3](feedback/proposal-03.txt) already contained
a score decoder in the previous program. The original instructions omitted
the scoring formula.

The selected program [checks positive objective values](feedback/proposal-03.py#L178)
for a particular form, $y=(3/4)^a(1/2)^b$, where $a$ and $b$ are
nonnegative integers. For example, 0.375 equals 0.75 times 0.5.
The [C function](feedback/proposal-03.py#L22) tests four symbols at
specific offsets. Both choices fit a product of partial matches to
four-symbol patterns. The code tells us what the program assumed.
It cannot tell us how Astra came up with the assumption.

Mean final simple regret on the [five released seeds](feedback/released.jsonl)
at each length was as follows. Lower regret is better.

| Program | L = 15 | L = 32 | L = 64 |
| --- | ---: | ---: | ---: |
| Astra proposal 3 | 0.0000 | 0.0000 | 0.0000 |
| [Hill climbing](../solvers/hill_climb.py) | 0.2375 | 0.2000 | 0.5518 |
| [Genetic algorithm](../solvers/genetic.py) | 0.2375 | 0.3625 | 0.9446 |

The 15 released instances differ from the private test instances in the
[main study](../README.md). The search also changed the number of proposals,
the instructions and the available tools. We cannot attribute the difference
in regret to any one change.

## How did access to the scoring rule affect the programs?

A separate experiment used sequences of length 128. Each program received
10 scored sequences and could request up to 100 more scores. It could
also draw up to 2,048 feasible sequences per call without paying for
an evaluation. One such draw exposed 260,096 adjacent symbol pairs.
Pairs can repeat. The current interface omits the sampler.

Astra ran five searches for each level of information. After nine proposals
per search, the evaluator selected a program on 12 practice instances.
It tested each selected program on the same 40 held-out instances.

Gain is the program's best objective value minus the best value from
feasible random search. Higher gain is better. The table reports the
[mean and sample standard deviation](disclosure/proposal-9-results.json)
across the five searches.

| Information given to Astra | Mean gain | Standard deviation |
| --- | ---: | ---: |
| Interface only | 0.1332 | 0.0201 |
| Interface, paper and formula | 0.7402 | 0.0535 |
| Interface, paper, formula and generator source | 0.7647 | 0.0516 |

Most of the difference appeared when Astra received the paper and formula.
The experiment bundled them together, so their separate effects are unknown.

The following code examples are the highest scoring programs on the test
set within each group. The table includes all five searches per group.

- The [interface program](disclosure/interface_search.py#L171) checks
  whether powers of 0.75 and 0.5 can explain a score.
- The [paper program](disclosure/paper_factorization.py#L567) lists
  combinations of match counts that give the observed product.
- The [generator program](disclosure/generator_spacing.py#L372) samples
  gaps between symbols using the generator's spacing rule.

## What happened when we changed the scoring rule?

A separate [full disclosure program](disclosure/full_disclosure.py#L125)
came from a run where Astra could inspect the generator and scorer and
try its own practice queries. We kept the program fixed and scored it on
40 paired instances. Each pair used the same patterns and starting sequences.

| Rule for combining pattern scores | Mean best value | Random search | Mean gain | Optima |
| --- | ---: | ---: | ---: | ---: |
| Product | 0.9879 | 0.1761 | 0.81181 | 38 of 40 |
| Arithmetic mean | 0.6258 | 0.6070 | 0.01875 | 0 of 40 |

The program [uses zero scores](disclosure/full_disclosure.py#L208) to
test which symbols a pattern needs. With a product, one zero factor
makes the whole score zero. With an arithmetic mean, every factor must
be zero. The same observation now means something different.

Random search also scored much higher under the mean. The
[paired results](disclosure/transfer.json) show that the program lost
most of its advantage over random search. They cannot isolate how much
of the loss came from the zero score test.
