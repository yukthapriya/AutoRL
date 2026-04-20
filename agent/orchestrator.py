"""
RoboAgent - Main Orchestrator
Autonomous experiment loop using LangGraph + Claude
"""

import os
import json
from typing import TypedDict, Annotated, List, Optional
from datetime import datetime
from dotenv import load_dotenv

from langgraph.graph import StateGraph, END
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from mcp_tools.experiment_tool import run_experiment
from mcp_tools.eval_tool import evaluate_results
from mcp_tools.config_tool import modify_config, read_config
from mcp_tools.vision_tool import analyze_failure_visually
from utils.logger import AgentLogger

load_dotenv()

logger = AgentLogger("orchestrator")

# ─── State Definition ────────────────────────────────────────────────────────

class AgentState(TypedDict):
    task: str
    iteration: int
    max_iterations: int
    current_config: dict
    experiment_results: List[dict]
    failure_analysis: Optional[str]
    improvement_plan: Optional[str]
    messages: List[dict]
    status: str  # running | success | failed | max_iter
    best_reward: float
    history: List[dict]

# ─── LLM Setup ───────────────────────────────────────────────────────────────

planner_llm = ChatAnthropic(
    model=os.getenv("MODEL_PLANNER", "claude-opus-4-5"),
    api_key=os.getenv("ANTHROPIC_API_KEY"),
    max_tokens=2000,
)

# ─── Agent Nodes ─────────────────────────────────────────────────────────────

def plan_node(state: AgentState) -> AgentState:
    """Agent decides what experiment to run next."""
    logger.info(f"[Iteration {state['iteration']}] Planning next experiment...")

    history_summary = ""
    if state["history"]:
        last = state["history"][-1]
        history_summary = f"""
Previous iteration results:
- Mean reward: {last.get('mean_reward', 'N/A')}
- Failure analysis: {last.get('failure_analysis', 'None')}
- Config used: {json.dumps(last.get('config', {}), indent=2)}
"""

    messages = [
        SystemMessage(content="""You are an autonomous robotics research agent.
Your job is to improve a reinforcement learning agent's performance by iterating on experiments.
You must respond ONLY with valid JSON in this exact format:
{
  "reasoning": "why you are making these changes",
  "config_changes": {
    "learning_rate": 0.0003,
    "n_steps": 2048,
    "batch_size": 64,
    "n_epochs": 10,
    "reward_scale": 1.0,
    "timesteps": 10000
  },
  "hypothesis": "what improvement you expect"
}"""),
        HumanMessage(content=f"""
Task: {state['task']}
Iteration: {state['iteration']} / {state['max_iterations']}
Current best reward: {state['best_reward']}
Current config: {json.dumps(state['current_config'], indent=2)}
{history_summary}
Failure analysis from vision: {state.get('failure_analysis', 'No analysis yet')}

Decide what config changes to make to improve performance.
Respond ONLY with the JSON format specified.
""")
    ]

    response = planner_llm.invoke(messages)
    
    try:
        raw = response.content.strip()
        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        plan = json.loads(raw)
    except Exception as e:
        logger.warning(f"Failed to parse plan JSON: {e}, using defaults")
        plan = {
            "reasoning": "Parsing failed, using safe defaults",
            "config_changes": state["current_config"],
            "hypothesis": "Maintain current performance"
        }

    new_config = {**state["current_config"], **plan.get("config_changes", {})}
    
    logger.info(f"Plan: {plan.get('reasoning', '')}")
    logger.info(f"Hypothesis: {plan.get('hypothesis', '')}")

    return {
        **state,
        "current_config": new_config,
        "improvement_plan": plan.get("hypothesis", ""),
        "messages": state["messages"] + [{"role": "planner", "content": plan}]
    }


def experiment_node(state: AgentState) -> AgentState:
    """Run the actual RL experiment."""
    logger.info(f"[Iteration {state['iteration']}] Running experiment...")

    result = run_experiment(
        env_name=state["current_config"].get("env", "CartPole-v1"),
        config=state["current_config"],
        iteration=state["iteration"]
    )

    results_list = state["experiment_results"] + [result]
    best_reward = max(state["best_reward"], result.get("mean_reward", -999))

    logger.info(f"Experiment done. Mean reward: {result.get('mean_reward')}")

    return {
        **state,
        "experiment_results": results_list,
        "best_reward": best_reward,
    }


def evaluate_node(state: AgentState) -> AgentState:
    """Evaluate results and optionally use VLM for visual failure analysis."""
    logger.info(f"[Iteration {state['iteration']}] Evaluating results...")

    latest = state["experiment_results"][-1]
    eval_report = evaluate_results(latest, state["current_config"])

    # Use VLM if we have a video path
    failure_analysis = eval_report.get("text_analysis", "No analysis available")
    
    video_path = latest.get("video_path")
    if video_path and os.path.exists(video_path):
        logger.info("Using VLM to analyze robot behavior visually...")
        vlm_analysis = analyze_failure_visually(
            video_path=video_path,
            metrics=latest,
            task=state["task"]
        )
        failure_analysis = vlm_analysis

    history_entry = {
        "iteration": state["iteration"],
        "mean_reward": latest.get("mean_reward"),
        "config": state["current_config"].copy(),
        "failure_analysis": failure_analysis,
        "eval_report": eval_report,
        "hypothesis": state.get("improvement_plan", "")
    }

    logger.info(f"Evaluation: {failure_analysis[:200]}...")

    return {
        **state,
        "failure_analysis": failure_analysis,
        "history": state["history"] + [history_entry],
    }


def check_termination(state: AgentState) -> str:
    """Decide whether to continue or stop."""
    if state["iteration"] >= state["max_iterations"]:
        logger.info("Max iterations reached. Stopping.")
        return "done"

    latest = state["experiment_results"][-1] if state["experiment_results"] else {}
    mean_reward = latest.get("mean_reward", 0)

    # Success threshold (task-dependent)
    success_threshold = state["current_config"].get("success_threshold", 450)
    if mean_reward >= success_threshold:
        logger.info(f"Success! Reward {mean_reward} >= threshold {success_threshold}")
        return "done"

    return "continue"


def increment_iteration(state: AgentState) -> AgentState:
    return {**state, "iteration": state["iteration"] + 1}


# ─── Build Graph ─────────────────────────────────────────────────────────────

def build_agent_graph():
    graph = StateGraph(AgentState)

    graph.add_node("plan", plan_node)
    graph.add_node("experiment", experiment_node)
    graph.add_node("evaluate", evaluate_node)
    graph.add_node("increment", increment_iteration)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "experiment")
    graph.add_edge("experiment", "evaluate")
    graph.add_conditional_edges(
        "evaluate",
        check_termination,
        {
            "continue": "increment",
            "done": END,
        }
    )
    graph.add_edge("increment", "plan")

    return graph.compile()


# ─── Run Agent ───────────────────────────────────────────────────────────────

def run_agent(task: str = "Train a CartPole balancing agent", max_iterations: int = 5):
    """Entry point to run the full autonomous experiment loop."""
    
    initial_config = {
        "env": "CartPole-v1",
        "learning_rate": 0.0003,
        "n_steps": 2048,
        "batch_size": 64,
        "n_epochs": 10,
        "reward_scale": 1.0,
        "timesteps": 10000,
        "success_threshold": 450,
    }

    initial_state: AgentState = {
        "task": task,
        "iteration": 1,
        "max_iterations": max_iterations,
        "current_config": initial_config,
        "experiment_results": [],
        "failure_analysis": None,
        "improvement_plan": None,
        "messages": [],
        "status": "running",
        "best_reward": -999,
        "history": [],
    }

    print("\n" + "="*60)
    print("🤖 RoboAgent Starting Autonomous Experiment Loop")
    print("="*60)
    print(f"Task: {task}")
    print(f"Max Iterations: {max_iterations}")
    print("="*60 + "\n")

    agent = build_agent_graph()
    final_state = agent.invoke(initial_state)

    # Save final report
    _save_final_report(final_state)

    print("\n" + "="*60)
    print("✅ RoboAgent Finished")
    print(f"Best Reward Achieved: {final_state['best_reward']:.2f}")
    print(f"Total Iterations: {final_state['iteration']}")
    print("="*60)

    return final_state


def _save_final_report(state: AgentState):
    os.makedirs("experiments", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = f"experiments/run_{timestamp}.json"
    with open(path, "w") as f:
        json.dump({
            "task": state["task"],
            "best_reward": state["best_reward"],
            "total_iterations": state["iteration"],
            "history": state["history"],
            "final_config": state["current_config"],
        }, f, indent=2)
    print(f"\n📄 Report saved to: {path}")


if __name__ == "__main__":
    run_agent()
