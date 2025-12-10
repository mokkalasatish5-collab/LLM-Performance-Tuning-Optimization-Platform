# src/benchmarks/accuracy.py
from typing import Dict
from src.utils import exact_match, f1_score, bleu

def evaluate_accuracy(adapter, dataset, metric="exact_match"):
    results = []
    for item in dataset:
        prompt = item["input"]
        gold = item["expected"]
        out, meta = adapter.generate(prompt)
        if metric == "exact_match":
            score = exact_match(out, gold)
        elif metric == "f1":
            score = f1_score(out, gold)
        elif metric == "bleu":
            score = bleu(out, gold)
        else:
            score = 0.0
        results.append({"id": item["id"], "pred": out, "gold": gold, "score": score})
    avg = sum(r["score"] for r in results) / len(results)
    return {"avg_score": avg, "details": results}
