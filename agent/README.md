# What the model saw

The [prompt](task/instruction.md) contains the developer and user messages,
including the entire starter. GPT-6.2 Astra returned [one Python file](../solvers/astra.py)
at xhigh reasoning effort. The original Codex run used no tools. The
label “Proposal 1 of 5” came from the planned search budget. This trial
stopped after the first response. The model saw no practice curves or
instance data. Its program later received observations at runtime.

[Configuration](config.json) records the prompt digest and tool settings.
[Generation metadata](generation.json) records token counts, model call
time and the SHA-256 hash of the response. Neither file contains credentials.

## Optional Harbor replay

This reuses the saved response in place of generation. Harbor transfers
the submission out of the offline task environment. The host verifier
checks its bytes, runs all nine practice instances in the Docker scorer
and returns one minus mean final regret, or zero for an incomplete split.

First follow the [scorer setup](../experiments/README.md). From the repo
root on Apple Silicon, use a separate Python 3.12 environment for Harbor.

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

Use a new job name for each replay. The expected Harbor reward is about
0.59625, corresponding to practice regret 0.40375. Read the full records
under `runs/harbor/replay/*/verifier/practice/`. Set `WORKER_IMAGE` to
use a different local image tag. This replay requires no Codex login
and never requests a new model response.
