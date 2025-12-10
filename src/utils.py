# src/utils.py
import time
import psutil
from typing import Dict
import numpy as np
from nltk.translate.bleu_score import sentence_bleu

def measure_memory_mb():
    p = psutil.Process()
    mem = p.memory_info().rss / (1024 * 1024)
    return mem

def exact_match(pred: str, gold: str) -> int:
    return int(pred.strip().lower() == gold.strip().lower())

def f1_score(pred: str, gold: str) -> float:
    # token-level f1
    p_tokens = pred.split()
    g_tokens = gold.split()
    common = set(p_tokens) & set(g_tokens)
    if not common:
        return 0.0
    prec = len(common) / len(p_tokens)
    rec = len(common) / len(g_tokens)
    return 2 * (prec * rec) / (prec + rec)

def bleu(pred: str, gold: str) -> float:
    try:
        return sentence_bleu([gold.split()], pred.split())
    except Exception:
        return 0.0
