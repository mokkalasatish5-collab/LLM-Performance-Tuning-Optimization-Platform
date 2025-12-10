# src/dashboard.py
import json
import plotly.graph_objs as go
import plotly.io as pio

def load_results(path="results/results.json"):
    with open(path, "r") as f:
        return json.load(f)

def generate_dashboard(results, out_html="results/dashboard.html"):
    models = [r["model"] for r in results]
    latencies = [r["latency"]["avg_latency"] for r in results]
    accuracies = [r["accuracy"]["avg_score"] for r in results]
    halluc = [r["hallucination"].get("avg_overlap_fraction", None) for r in results]
    mem_delta = [r["memory"].get("delta_mb", None) for r in results]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Avg Latency (s)", x=models, y=latencies))
    fig.add_trace(go.Bar(name="Accuracy", x=models, y=accuracies))
    fig.update_layout(barmode='group', title="LLM Benchmark Overview")

    # additional charts in a single HTML
    figs = []
    figs.append(fig)
    # hallucination scatter
    if any(h is not None for h in halluc):
        fig2 = go.Figure(go.Scatter(x=models, y=halluc, mode="markers+lines", name="Hallucination Overlap"))
        figs.append(fig2)
    # memory
    if any(m is not None for m in mem_delta):
        fig3 = go.Figure(go.Bar(x=models, y=mem_delta, name="Memory Delta (MB)"))
        figs.append(fig3)
    html = ""
    for f in figs:
        html += pio.to_html(f, full_html=False, include_plotlyjs='cdn')
    # write
    with open(out_html, "w") as fh:
        fh.write("<html><head><title>LLM Benchmarks</title></head><body>")
        fh.write(html)
        fh.write("</body></html>")
    print(f"Dashboard written to {out_html}")
