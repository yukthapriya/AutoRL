"""
RoboAgent Dashboard
Streamlit app showing experiment history, reward curves, and agent decisions.
Run with: streamlit run dashboard/app.py
"""

import os
import json
import glob
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from datetime import datetime

st.set_page_config(
    page_title="RoboAgent Dashboard",
    page_icon="🤖",
    layout="wide"
)

# ─── Header ──────────────────────────────────────────────────────────────────

st.title("🤖 RoboAgent — Autonomous Experiment Dashboard")
st.caption("Real-time view of the autonomous RL experiment loop")

# ─── Load Data ───────────────────────────────────────────────────────────────

@st.cache_data(ttl=5)
def load_experiments():
    files = sorted(glob.glob("experiments/run_*.json"), reverse=True)
    runs = []
    for f in files:
        try:
            with open(f) as fp:
                runs.append(json.load(fp))
        except Exception:
            pass
    return runs

@st.cache_data(ttl=5)
def load_eval_reports():
    files = sorted(glob.glob("experiments/reports/eval_iter_*.json"))
    reports = []
    for f in files:
        try:
            with open(f) as fp:
                reports.append(json.load(fp))
        except Exception:
            pass
    return reports

runs = load_experiments()
reports = load_eval_reports()

# ─── Sidebar ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("⚙️ Controls")
    
    if st.button("🔄 Refresh Data"):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.header("🚀 Run New Experiment")
    
    task = st.text_area(
        "Task Description",
        value="Train a CartPole balancing agent",
        height=80
    )
    max_iter = st.slider("Max Iterations", 2, 10, 5)
    
    if st.button("▶️ Start Agent", type="primary"):
        st.info("Starting agent... check your terminal for live output.")
        st.code(f"python main.py --task \"{task}\" --iterations {max_iter}")

    st.divider()
    st.caption("Logs saved to /logs/")

# ─── Main Content ─────────────────────────────────────────────────────────────

if not runs:
    st.warning("No experiment runs found yet. Run `python main.py` to start!")
    st.code("python main.py --task 'Train a CartPole agent' --iterations 5")
    st.stop()

# Latest run
latest_run = runs[0]
history = latest_run.get("history", [])

# ─── Metrics Row ─────────────────────────────────────────────────────────────

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Best Reward", f"{latest_run.get('best_reward', 0):.1f}")
with col2:
    st.metric("Total Iterations", latest_run.get("total_iterations", 0))
with col3:
    if history:
        last_reward = history[-1].get("mean_reward", 0)
        prev_reward = history[-2].get("mean_reward", 0) if len(history) > 1 else 0
        delta = last_reward - prev_reward
        st.metric("Last Reward", f"{last_reward:.1f}", delta=f"{delta:+.1f}")
    else:
        st.metric("Last Reward", "N/A")
with col4:
    env = latest_run.get("final_config", {}).get("env", "Unknown")
    st.metric("Environment", env)

st.divider()

# ─── Reward Curve ────────────────────────────────────────────────────────────

st.subheader("📈 Reward Curve Across Iterations")

if history:
    df = pd.DataFrame(history)
    
    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")
    
    iters = df["iteration"].tolist()
    rewards = df["mean_reward"].tolist()
    
    ax.plot(iters, rewards, color="#00d4ff", linewidth=2.5, marker="o", markersize=8)
    ax.fill_between(iters, rewards, alpha=0.15, color="#00d4ff")
    
    # Target line
    threshold = latest_run.get("final_config", {}).get("success_threshold", 450)
    ax.axhline(y=threshold, color="#ff6b6b", linestyle="--", linewidth=1.5, label=f"Target: {threshold}")
    
    ax.set_xlabel("Iteration", color="white")
    ax.set_ylabel("Mean Reward", color="white")
    ax.tick_params(colors="white")
    ax.spines["bottom"].set_color("#333")
    ax.spines["left"].set_color("#333")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(facecolor="#1a1a2e", labelcolor="white")
    
    st.pyplot(fig)
    plt.close()

# ─── Iteration Detail Table ──────────────────────────────────────────────────

st.subheader("🔍 Iteration-by-Iteration Breakdown")

if history:
    rows = []
    for h in history:
        rows.append({
            "Iter": h.get("iteration"),
            "Mean Reward": f"{h.get('mean_reward', 0):.2f}",
            "LR": h.get("config", {}).get("learning_rate"),
            "Steps": h.get("config", {}).get("n_steps"),
            "Timesteps": h.get("config", {}).get("timesteps"),
            "Hypothesis": h.get("hypothesis", "")[:80] + "..." if h.get("hypothesis", "") else "",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

# ─── Agent Decisions ─────────────────────────────────────────────────────────

st.subheader("🧠 Agent Analysis & Decisions")

for h in reversed(history):
    with st.expander(f"Iteration {h.get('iteration')} — Reward: {h.get('mean_reward', 0):.2f}"):
        col_a, col_b = st.columns(2)
        
        with col_a:
            st.markdown("**VLM / Failure Analysis**")
            st.info(h.get("failure_analysis", "No analysis recorded"))
        
        with col_b:
            st.markdown("**Hypothesis / Plan**")
            st.success(h.get("hypothesis", "No plan recorded"))
            st.markdown("**Config Used**")
            st.json(h.get("config", {}))

# ─── All Runs History ────────────────────────────────────────────────────────

if len(runs) > 1:
    st.divider()
    st.subheader("📁 All Experiment Runs")
    run_rows = []
    for r in runs:
        run_rows.append({
            "Task": r.get("task", "")[:50],
            "Best Reward": f"{r.get('best_reward', 0):.1f}",
            "Iterations": r.get("total_iterations", 0),
            "Env": r.get("final_config", {}).get("env", ""),
        })
    st.dataframe(pd.DataFrame(run_rows), use_container_width=True)

st.caption("Auto-refreshes every 5 seconds. Click Refresh to force update.")
