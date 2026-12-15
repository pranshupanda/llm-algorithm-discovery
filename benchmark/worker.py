"""Guest entry point. All inputs arrive over stdin, all requests use stdout."""
import contextlib
import json
import sys


def send(value):
    print(json.dumps(value, allow_nan=False), file=sys.__stdout__, flush=True)


def receive():
    return json.loads(sys.stdin.readline())


def sample(n):
    send({"sample": n})
    return receive()


def evaluate(rows):
    send({"evaluate": rows})
    return [float("-inf") if y is None else y for y in receive()]


def main():
    send("ready")
    source = receive()
    namespace = {"__name__": "submission"}
    with contextlib.redirect_stdout(sys.stderr):
        try:
            exec(compile(source, "submission.py", "exec"), namespace)
            solve = namespace["solve"]
            if not callable(solve):
                raise TypeError("solve must be callable")
        except Exception as exc:
            print(repr(exc), file=sys.stderr)
            send("load_failure")
            return
        send("loaded")
        initial = receive()
        solve(initial, sample, evaluate)
    send("done")


if __name__ == "__main__":
    main()
