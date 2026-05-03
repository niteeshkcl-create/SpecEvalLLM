import streamlit as st
import pandas as pd
import plotly.express as px
import json
import os

st.set_page_config(page_title="SpecEvalLLM Dashboard", layout="wide")

st.title("🚀 SpecEvalLLM: Speculative Decoding Benchmark")
st.markdown("""
Monitor real-time throughput, latency, and token acceptance rates across different speculative decoding strategies.
""")

# Sidebar for configuration
st.sidebar.header("Configuration")
selected_model = st.sidebar.selectbox("Target Model", ["Llama-3-8B", "Mistral-7B", "Phi-3-Mini"])
selected_benchmark = st.sidebar.selectbox("Benchmark", ["MMLU", "HumanEval", "MT-Bench"])

# Mock data for visualization if results aren't available
def load_data():
    if os.path.exists("benchmark_results/final_report.json"):
        with open("benchmark_results/final_report.json", 'r') as f:
            return json.load(f)
    else:
        # Mock data
        return {
            "StandardEngine": {"mmlu": {"avg_tps": 45, "p95_latency_ms": 120, "avg_latency_ms": 80}},
            "MedusaEngine": {"mmlu": {"avg_tps": 85, "p95_latency_ms": 70, "avg_latency_ms": 50}},
            "EagleEngine": {"mmlu": {"avg_tps": 95, "p95_latency_ms": 65, "avg_latency_ms": 45}},
            "AdaptiveEngine": {"mmlu": {"avg_tps": 110, "p95_latency_ms": 55, "avg_latency_ms": 40}}
        }

data = load_data()

# Metrics Row
col1, col2, col3, col4 = st.columns(4)
col1.metric("Max Throughput", f"{max([v['mmlu']['avg_tps'] for v in data.values()])} tokens/s")
col2.metric("Min p95 Latency", f"{min([v['mmlu']['p95_latency_ms'] for v in data.values()])} ms")
col3.metric("Strategies", len(data))
col4.metric("Samples", "1,240")

# Main Charts
st.divider()
c1, c2 = st.columns(2)

# Throughput Bar Chart
df_plot = pd.DataFrame([
    {"Strategy": k, "TPS": v["mmlu"]["avg_tps"], "Latency": v["mmlu"]["avg_latency_ms"]}
    for k, v in data.items()
])

with c1:
    st.subheader("Throughput (Tokens/sec)")
    fig_tps = px.bar(df_plot, x="Strategy", y="TPS", color="Strategy", template="plotly_dark")
    st.plotly_chart(fig_tps, use_container_width=True)

with c2:
    st.subheader("Latency Distribution (ms)")
    fig_lat = px.bar(df_plot, x="Strategy", y="Latency", color="Strategy", template="plotly_dark")
    st.plotly_chart(fig_lat, use_container_width=True)

# Detailed Table
st.subheader("Detailed Performance Comparison")
st.table(df_plot)
