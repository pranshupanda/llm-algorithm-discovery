"""Send the archived first prompt to a loopback vLLM server once."""
from hashlib import sha256
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def digest(data):
    return sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def messages():
    text = (HERE / "task/instruction.md").read_text().strip()
    if digest(text.encode()) != read(HERE / "config.json")["prompt_sha256"]:
        raise ValueError("The prompt differs from the archived Astra trial")
    developer, user = text.removeprefix("## Developer\n\n").split("\n\n## User\n\n")
    if (ROOT / "solvers/starter.py").read_text() not in user:
        raise ValueError("The starter differs from the version in the prompt")
    return [{"role": "system", "content": developer}, {"role": "user", "content": user}]


def complete(port, payload):
    # Direct loopback connection: no proxy, redirects or automatic retries.
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("LOCAL_VLLM_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    conn = HTTPConnection("127.0.0.1", port, timeout=3600)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(payload).encode(), headers)
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"vLLM returned HTTP {response.status}. Check the model and server log.")
        return json.load(response)
    finally:
        conn.close()


def extract(response):
    choice, = response["choices"]
    message = choice["message"]
    if choice["finish_reason"] != "stop" or message.get("tool_calls") or message.get("function_call"):
        raise ValueError("Expected one complete text response without tool calls")
    text = (message.get("content") or "").strip()
    if not text:
        raise ValueError("Empty model response")
    fenced = re.fullmatch(r"```(?:python|py)?[ \t]*\n(.*?)\n```", text, re.S)
    return (fenced[1] if fenced else text) + "\n"


def generate(directory, model, port, *, seed, temperature, max_tokens, reasoning_effort, revision):
    request = dict(model=model, messages=messages(), n=1, seed=seed,
                   temperature=temperature, max_tokens=max_tokens)
    if reasoning_effort:
        request["reasoning_effort"] = reasoning_effort
    # Reserve the output before sending anything. A failed request consumes this attempt.
    directory.mkdir(mode=0o700, exist_ok=False)
    write(directory / "request.json", request)
    start = time.monotonic()
    try:
        response = complete(port, request)
        elapsed = time.monotonic() - start
        source = extract(response)
    except (OSError, RuntimeError, KeyError, ValueError, TypeError) as exc:
        write(directory / "failure.json", {"error": type(exc).__name__,
                                           "seconds": time.monotonic() - start})
        raise
    (directory / "submission.py").write_text(source)
    write(directory / "receipt.json", dict(
        model=model, reported_model=response.get("model"), revision=revision,
        seconds=elapsed, usage=response.get("usage"), finish_reason="stop",
        request_sha256=digest((directory / "request.json").read_bytes()),
        source_sha256=digest(source.encode())))
    return source


def saved_source(directory):
    receipt = read(directory / "receipt.json")
    request = directory / "request.json"
    source = (directory / "submission.py").read_bytes()
    if (digest(request.read_bytes()) != receipt["request_sha256"]
            or read(request)["messages"] != messages()
            or digest(source) != receipt["source_sha256"]):
        raise ValueError("Saved source or request does not match the generation record")
    return source.decode()
