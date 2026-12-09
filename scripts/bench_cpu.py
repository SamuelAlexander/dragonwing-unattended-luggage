#!/usr/bin/env python3
"""CPU baseline: the same YOLOX w8a8 .tflite on LiteRT's CPU path (XNNPACK).

Inference only (set_tensor + invoke), N warmed-up runs, reports mean / p50 / p90.
Run on the board host (not in the container) with a LiteRT venv:

    python3 bench_cpu.py --model ~/Downloads/qimsdk_samples/models/yolox_quantized.tflite --threads 8
"""

import argparse
import json
import time

import numpy as np
from ai_edge_litert.interpreter import Interpreter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    a = ap.parse_args()

    interp = Interpreter(model_path=a.model, num_threads=a.threads)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    if np.issubdtype(inp["dtype"], np.integer):
        info = np.iinfo(inp["dtype"])
        x = np.random.randint(info.min, info.max, size=inp["shape"], dtype=inp["dtype"])
    else:
        x = np.random.rand(*inp["shape"]).astype(inp["dtype"])
    for _ in range(a.warmup):
        interp.set_tensor(inp["index"], x)
        interp.invoke()
    ms = []
    for _ in range(a.runs):
        t0 = time.perf_counter()
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        ms.append((time.perf_counter() - t0) * 1000)
    ms = np.array(ms)
    print(json.dumps({"backend": "cpu-xnnpack", "threads": a.threads,
                      "input": [int(v) for v in inp["shape"]], "dtype": str(inp["dtype"]),
                      "runs": a.runs, "mean_ms": round(float(ms.mean()), 2),
                      "p50_ms": round(float(np.percentile(ms, 50)), 2),
                      "p90_ms": round(float(np.percentile(ms, 90)), 2),
                      "fps": round(1000 / float(ms.mean()), 1)}))


if __name__ == "__main__":
    main()
