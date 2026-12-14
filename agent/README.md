# What the models received

Both models received the [instructions and starter](task/instruction.md).
The prompt describes the sequence lengths, the 20 possible symbols
and the evaluation budget. It gives the definition of regret and asks
for a Python program. It omits the scoring formula, hidden patterns
and practice results.

Each model returned one program without using tools. The label
"Proposal 1 of 5" came from the planned search budget. We stopped
after one response from each model. Only the running programs saw
the starting examples and the replies to their batches.

| Model | How we requested the program | Saved files |
| --- | --- | --- |
| GPT-6.2 Astra | Codex used the developer and user messages at xhigh reasoning effort. | [Settings](config.json), [receipt](generation.json), [source](../solvers/astra.py) |
| GPT-OSS 20B | Ollama used the developer text as the system message and kept the user text unchanged. | [Request](gpt_oss/request.json), [runtime](gpt_oss/runtime.json), [receipt](gpt_oss/receipt.json), [source](../solvers/gpt_oss.py) |

We used the same task text. The model runtimes can apply different chat
templates and reasoning settings. See the [local instructions](local.md)
to generate another program or [replay the saved programs](../experiments/README.md)
to reproduce the comparison.

## Optional Harbor replay

Harbor copies the saved Astra response from the offline task environment.
The verifier checks the file against the original and passes it to the
host scorer. The scorer runs the nine practice problems in Docker.

First complete the [scorer setup](../experiments/README.md#set-up-the-scorer).
On Apple Silicon, run the following commands from the repository root.
Harbor uses a separate Python 3.12 environment.

```sh
uv venv --python 3.12 .venv-harbor
uv pip sync --python .venv-harbor/bin/python agent/requirements-macos-arm64.txt
export HARBOR_TELEMETRY=0
.venv-harbor/bin/harbor lint agent/task
PYTHONPATH=agent .venv-harbor/bin/harbor run \
  --path agent/task --agent astra_trial:Replay --verifier astra_trial:Practice \
  --n-attempts 1 --max-retries 0 --n-concurrent 1 --no-stream --yes \
  --jobs-dir runs/harbor --job-name replay
```

Harbor reports one minus mean final regret, or zero for an incomplete
run. The expected reward is 0.59625 for mean regret 0.40375.
Read the records under `runs/harbor/replay/*/verifier/practice/`.
Use a new job name for each replay. Set `WORKER_IMAGE` to change the
local image tag.
