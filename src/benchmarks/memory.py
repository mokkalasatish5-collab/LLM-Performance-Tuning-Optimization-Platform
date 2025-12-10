# src/benchmarks/memory.py
import time
from src.utils import measure_memory_mb

def measure_memory_while_calling(adapter, prompt):
    mem_before = measure_memory_mb()
    out, meta = adapter.generate(prompt)
    mem_after = measure_memory_mb()
    return {"mem_before_mb": mem_before, "mem_after_mb": mem_after, "delta_mb": mem_after - mem_before}
