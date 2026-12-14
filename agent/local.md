# Replay a program or generate one with vLLM

Run the commands from the repository root. Both modes use the same
[practice evaluator](../experiments/README.md) and Docker worker. The CLI
runs the scorer directly. The [Harbor replay](README.md) separately checks
the original artifact transfer. Neither mode calls Astra.

## Replay the course result

After setting up the worker, run the following commands.

```sh
.venv/bin/python run.py --backend replay
python3 analysis/report.py --check-practice runs/replay/practice
```

Replay is the default. It checks the archived hashes and scores the frozen
Astra program and starter. Use a new `--output` directory for every run.

## Generate one program

Use a separate GPU environment for the model server. For example, on a
machine with vLLM installed and enough GPU memory, start the server in
one terminal.

```sh
vllm serve openai/gpt-oss-20b --host 127.0.0.1 --port 8000
```

After the server is ready, use a second terminal on the same host.

```sh
.venv/bin/python run.py --backend vllm --model openai/gpt-oss-20b --output runs/gpt
```

The client makes one chat completion request to the loopback interface.
Use `--port` to change the port. If the server requires authentication,
set `LOCAL_VLLM_KEY` in the client environment. The client does not save
the authorization header.

The model receives the [archived instructions and starter](task/instruction.md).
The developer message maps to the system role and the user message is
unchanged. The prompt retains the original Linux ARM64 description and
“Proposal 1 of 5” label. There is one proposal, no tools, no practice
feedback and no automatic retry. The local chat template and reasoning
settings can differ from those of Astra.

The defaults are `--seed 42 --temperature 0.7 --max-tokens 16384`.
The seed controls generation only. Set `--reasoning-effort medium` if
supported by the server. Use `--revision` to record the model revision
you loaded on the server. This field is descriptive. Also record the
server version, GPU configuration and any differences in worker architecture
when comparing models.

- `generation/` holds the request, source and receipt with token usage,
  elapsed time and hashes. A truncated reply fails the attempt.
- `practice/` holds the frozen programs, setup, records, summary and
  selection. Each program gets 128 initial observations and 4,096
  evaluations per instance, with a 300-second worker limit.
- Reuse a completed generation with `--from-run` if grading fails.
  Changing the source invalidates its receipt.

## Generate on a cluster and grade elsewhere

The generation step alone needs only Python 3.11 and a running vLLM
server on that node. It does not require Docker, PyTorch or Harbor in
the client environment.

```sh
python3 run.py --backend vllm --model openai/gpt-oss-20b --generate-only --output runs/gpu
```

Copy `runs/gpu/generation/` to the same relative location on the Docker
host. From the same repository revision, run the grading command.

```sh
.venv/bin/python run.py --backend replay --from-run runs/gpu --output runs/graded
```

## Optional final evaluation

After a local proposal beats the starter on practice, grade the same
frozen pair on the released GenBO seeds or a new private split. The
following example uses the single-machine run above. For the cluster
example, use `--from-run runs/gpu --practice runs/graded`.

```sh
.venv/bin/python run.py --from-run runs/gpt --practice runs/gpt --split paper --output runs/gpt-paper
.venv/bin/python run.py --from-run runs/gpt --practice runs/gpt --split fresh --output ../private-gpt
```

The evaluator checks the practice records, program hashes, image and
scoring setup before scoring. Fresh runs draw new seeds. Separate fresh
runs are independent and cannot support a paired comparison with the
original private results.
