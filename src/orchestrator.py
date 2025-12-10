# src/orchestrator.py
import yaml, json, os
from src.models import get_adapter
from src.benchmarks import latency as latency_bench
from src.benchmarks import accuracy as acc_bench
from src.benchmarks import hallucination as hall_bench
from src.benchmarks import memory as mem_bench

def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def load_tasks(path="data/tasks.json"):
    import json
    with open(path, "r") as f:
        return json.load(f)

def evidence_lookup_example(item):
    # naive example - in real system retrieve docs with RAG
    return [item.get("input", "")]

def run_all():
    cfg = load_config()
    tasks = load_tasks()
    results = []
    for model_key, model_cfg in cfg["models"].items():
        print(f"==> Running for model: {model_key}")
        adapter = get_adapter(model_cfg)
        # latency
        lat = latency_bench.benchmark_latency(adapter, tasks[0]["input"], runs=cfg["benchmark"]["latency"]["runs_per_prompt"])
        # accuracy
        acc = acc_bench.evaluate_accuracy(adapter, tasks, metric=cfg["benchmark"]["accuracy"]["metric"])
        # hallucination
        hall = {}
        if cfg["benchmark"].get("hallucination"):
            hall = hall_bench.evaluate_hallucination(adapter, tasks, evidence_lookup_example)
        # memory
        mem = mem_bench.measure_memory_while_calling(adapter, tasks[0]["input"]) if cfg["benchmark"]["memory"]["measure_process"] else {}
        # collect
        results.append({
            "model": model_key,
            "latency": lat,
            "accuracy": acc,
            "hallucination": hall,
            "memory": mem
        })
    # save results
    os.makedirs("results", exist_ok=True)
    with open("results/results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved results to results/results.json")
    return results

if __name__ == "__main__":
    run_all()
