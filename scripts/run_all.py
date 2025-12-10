# scripts/run_all.py
from src.orchestrator import run_all
from src.dashboard import generate_dashboard

if __name__ == "__main__":
    results = run_all()
    generate_dashboard(results, out_html="results/dashboard.html")
