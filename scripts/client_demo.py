#!/usr/bin/env python3
"""Demo client for the shared inference host (stdlib only).

Examples
--------
    python scripts/client_demo.py                          # one call per line
    python scripts/client_demo.py --model line_alpha --parallel 8
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import urllib.error
import urllib.request

# Feature dimensions of the demo weights produced by generate_weights.py.
FEATURE_DIMS = {
    "line_alpha": 8192,
    "line_beta": 8192,
    "line_gamma": 4096,
}


def infer(base: str, model: str, features: list[float]) -> dict:
    req = urllib.request.Request(
        f"{base}/infer",
        data=json.dumps({"model": model, "features": features}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return {"error": exc.code, "detail": exc.read().decode()}


def one_call(base: str, model: str, tag: str) -> None:
    features = [random.gauss(0.0, 1.0) for _ in range(FEATURE_DIMS[model])]
    result = infer(base, model, features)
    if "error" in result:
        print(f"[{tag}] {model}: HTTP {result['error']} {result['detail']}")
    else:
        print(f"[{tag}] {model}: class={result['label']} (idx {result['class_index']})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://localhost:8000")
    parser.add_argument("--model", help="only call this model")
    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="fire N concurrent requests per selected model",
    )
    args = parser.parse_args()

    models = [args.model] if args.model else sorted(FEATURE_DIMS)
    threads = []
    for model in models:
        for i in range(args.parallel):
            t = threading.Thread(
                target=one_call, args=(args.base, model, f"{model}#{i}")
            )
            t.start()
            threads.append(t)
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
