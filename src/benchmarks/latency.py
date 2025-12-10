# src/benchmarks/latency.py
import time
from typing import Dict

def benchmark_latency(adapter, prompt: str, runs: int = 3):
    latencies = []
    for _ in range(runs):
        start = time.time()
        _, meta = adapter.generate(prompt)
        # adapter may include measured latency
        lat = meta.get("latency")
        if lat is None:
            lat = time.time() - start
        latencies.append(lat)
    return {
        "runs": runs,
        "avg_latency": sum(latencies) / len(latencies),
        "p95_latency": sorted(latencies)[int(0.95 * len(latencies) - 1)] if len(latencies) > 1 else latencies[0],
        "raw": latencies
    }
