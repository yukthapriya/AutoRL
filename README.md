# 🤖 RoboAgent — Autonomous RL Experiment Framework

An autonomous agentic AI system that runs robotics experiments, evaluates results, identifies failure modes using VLMs, and iteratively improves performance — all without human intervention.

> Built as a portfolio project targeting the **Software Engineering Summer Intern** role focused on agentic AI for robotics research.

---

## 🎯 What It Does

```
Task → Plan → Run Experiment → Evaluate → VLM Analysis → Improve → Repeat
```

The agent autonomously:
1. **Plans** which hyperparameters to try based on past results
2. **Runs** RL training experiments (CartPole, MuJoCo, etc.)
3. **Evaluates** reward curves and identifies failure modes
4. **Analyzes** robot rollout videos using Claude Vision (VLM)
5. **Modifies** configs intelligently and reruns — all in a loop

---

## 🏗️ Architecture

```
roboagent/
├── main.py                    # CLI entry point
├── agent/
│   └── orchestrator.py        # LangGraph agent loop (Plan → Run → Eval → Loop)
├── mcp_tools/
│   ├── experiment_tool.py     # MCP: runs RL training jobs
│   ├── eval_tool.py           # MCP: evaluates results & detects failure modes
│   ├── config_tool.py         # MCP: reads/writes experiment configs
│   └── vision_tool.py         # MCP: Claude VLM analyzes rollout videos
├── dashboard/
│   └── app.py                 # Streamlit dashboard (reward curves, agent decisions)
├── utils/
│   └── logger.py              # Rich colored logging
├── experiments/               # Auto-created: saved results, models, videos
├── configs/                   # Auto-created: config snapshots
└── logs/                      # Auto-created: daily log files
```

---

## ⚡ Quick Start

### 1. Clone & Open in VS Code
```bash
git clone <your-repo-url>
cd roboagent
code .
```

### 2. Create Virtual Environment
```bash
python -m venv venv

# Mac/Linux:
source venv/bin/activate

# Windows:
venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Set Up API Key
```bash
cp .env.example .env
# Open .env and add your Anthropic API key:
# ANTHROPIC_API_KEY=sk-ant-...
```
Get your key at: https://console.anthropic.com

### 5. Run the Agent
```bash
# Demo mode (no RL stack needed — uses simulated results):
python main.py --demo

# Full mode with real RL:
python main.py --task "Train a CartPole balancing agent" --iterations 5

# Custom task:
python main.py --task "Train a hopper to walk forward" --iterations 7
```

### 6. View Dashboard
```bash
streamlit run dashboard/app.py
# Opens at http://localhost:8501
```

---

## 🧠 Key Technologies

| Layer | Technology | Purpose |
|---|---|---|
| Agent Loop | LangGraph | Plan → Experiment → Evaluate → Loop |
| LLM Brain | Claude (Anthropic) | Decides config changes each iteration |
| VLM Analysis | Claude Vision | Watches rollout videos, identifies failures |
| MCP Tools | Custom Python | run_experiment, evaluate, modify_config |
| RL Training | Stable-Baselines3 | PPO algorithm |
| Simulation | Gymnasium / MuJoCo | Robotics environments |
| Dashboard | Streamlit | Live reward curves + agent decisions |
| Logging | Rich | Colored terminal + file logs |

---

## 🔧 MCP Tools

The agent uses 4 custom MCP-style tools:

```python
run_experiment(env_name, config, iteration)
# → Trains PPO, returns mean_reward, video_path, model_path

evaluate_results(result, config)
# → Grades performance, detects failure modes, gives recommendations

modify_config(changes, base_config)
# → Updates hyperparameters with bounds validation

analyze_failure_visually(video_path, metrics, task)
# → VLM reads rollout frames, returns failure analysis
```

---

## 📊 Example Output

```
========================================
🤖 RoboAgent Starting Autonomous Experiment Loop
========================================
Task: Train a CartPole balancing agent
Max Iterations: 5

[Iteration 1] Planning next experiment...
Plan: Starting with default config to establish baseline
[Iteration 1] Running experiment...
Experiment done. Mean reward: 87.3

[Iteration 2] Planning next experiment...
Plan: Reward is low. Increasing learning_rate and timesteps.
[Iteration 2] Running experiment...
Experiment done. Mean reward: 214.6

[Iteration 3] Planning next experiment...
Using VLM to analyze robot behavior visually...
VLM: FAILURE_MODE: High variance. SUGGESTION: Reduce LR slightly.
[Iteration 3] Running experiment...
Experiment done. Mean reward: 389.1

...

✅ RoboAgent Finished
Best Reward Achieved: 447.3
Total Iterations: 5
```

---

## 🎥 Demo

[Insert GIF/video here showing the autonomous loop in action]

---

## 📄 License
MIT
