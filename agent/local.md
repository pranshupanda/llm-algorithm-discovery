# Generate one program locally

To check the reported numbers, [run the saved programs](../experiments/README.md).
The commands below request a new proposal. A new response can differ from
the [saved GPT-OSS program](../solvers/gpt_oss.py), even with the same seed.

The client sends one [prompt](task/instruction.md) to a server on the
same machine. It uses the OpenAI chat completions format. The flag
`--backend vllm` selects the client for either server. We tested the
course run with Ollama on an Apple M5 Pro. We have yet to test the
course client against a live vLLM server.

## Use Ollama on a Mac

With `gpt-oss:20b` installed, start a local server in one terminal.

```sh
OLLAMA_HOST=127.0.0.1:18434 OLLAMA_NO_CLOUD=1 OLLAMA_NUM_PARALLEL=1 \
  OLLAMA_CONTEXT_LENGTH=20480 ollama serve
```

From the repository root in another terminal, run

```sh
python3 run.py --backend vllm --model gpt-oss:20b --port 18434 \
  --generate-only --output runs/gpt
```

Wait for the program to finish writing. Stop the temporary server with
Ctrl+C to free memory before grading.

## Use vLLM on a GPU node

Start the model server in a separate environment with vLLM installed.

```sh
vllm serve openai/gpt-oss-20b --host 127.0.0.1 --port 8000
```

Once the server is ready, run the client on the same node with Python 3.11.

```sh
python3 run.py --backend vllm --model openai/gpt-oss-20b \
  --generate-only --output runs/gpt
```

If the server requires authentication, set `LOCAL_VLLM_KEY` in the client
environment. The client omits the authorization header from the saved request.
If Docker and the scorer are available on the same node, you can omit
`--generate-only` and use `.venv/bin/python` to grade immediately.

## Grade the saved response

Use a new output directory for each attempt. The client makes no
automatic retries. For each completed response, `generation/` contains
the request, program and receipt. Keep the program unchanged.

The [Docker setup](../experiments/README.md#set-up-the-scorer) is needed
only for grading. If the machines differ, copy `runs/gpt/generation/`
to the same relative path on the Docker host. Use the same repository
revision on both machines.

```sh
.venv/bin/python run.py --from-run runs/gpt --output runs/graded
```

The evaluator scores the starter and new program on nine practice
problems. If the program qualifies, you can test the pair on the released
seeds or a fresh split. For immediate grading on the GPU node, replace
`--practice runs/graded` with `--practice runs/gpt`.

```sh
.venv/bin/python run.py --from-run runs/gpt --practice runs/graded --split paper --output runs/gpt-paper
.venv/bin/python run.py --from-run runs/gpt --practice runs/graded --split fresh --output ../private-gpt
```

## Generation settings

The defaults are `--seed 42 --temperature 0.7 --max-tokens 16384`.
The seed controls generation only. Use `--reasoning-effort` if the
server supports it. The `--revision` flag records the model revision
you loaded. It does not select a model on the server.

The prompt describes the original Linux ARM64 worker. Record any
differences in hardware, server version and model settings when
comparing separate runs.
