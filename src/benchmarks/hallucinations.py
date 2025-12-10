# src/benchmarks/hallucination.py
from typing import List, Dict

def simple_hallucination_check(pred: str, evidence_texts: List[str]):
    """
    A very simple hallucination proxy:
    - Check if most content tokens are present in evidence_texts.
    - This is a heuristic; use a factuality benchmark for production.
    """
    pred_tokens = set(pred.lower().split())
    evidence_union = " ".join(evidence_texts).lower()
    evidence_tokens = set(evidence_union.split())
    overlap = pred_tokens & evidence_tokens
    if not pred_tokens:
        return 1.0  # vacuous
    return len(overlap) / len(pred_tokens)

def evaluate_hallucination(adapter, dataset, evidence_lookup):
    results = []
    for item in dataset:
        out, meta = adapter.generate(item["input"])
        evidence_texts = evidence_lookup(item)  # user supplied function to find evidence
        score = simple_hallucination_check(out, evidence_texts)
        results.append({"id": item["id"], "score": score, "pred": out})
    avg = sum(r["score"] for r in results) / len(results)
    return {"avg_overlap_fraction": avg, "details": results}
