"""
MCP Tool: evaluate_results
Analyzes experiment results and identifies failure modes.
"""

import os
import json
import numpy as np
from typing import Optional
from utils.logger import AgentLogger

logger = AgentLogger("eval_tool")


def evaluate_results(result: dict, config: dict) -> dict:
    """
    MCP Tool: Evaluates experiment output and produces a diagnostic report.

    Args:
        result: Output dict from run_experiment
        config: The config used for this run

    Returns:
        dict with performance_grade, failure_modes, recommendations, text_analysis
    """
    mean_reward = result.get("mean_reward", 0)
    std_reward = result.get("std_reward", 0)
    timesteps = result.get("timesteps", 10000)
    training_time = result.get("training_time", 0)
    success_threshold = config.get("success_threshold", 450)

    # Performance grading
    pct = mean_reward / success_threshold if success_threshold > 0 else 0
    if pct >= 1.0:
        grade = "A"
    elif pct >= 0.75:
        grade = "B"
    elif pct >= 0.5:
        grade = "C"
    elif pct >= 0.25:
        grade = "D"
    else:
        grade = "F"

    # Failure mode detection
    failure_modes = []

    if mean_reward < 0.25 * success_threshold:
        failure_modes.append("EXPLORATION_INSUFFICIENT: Agent is not exploring enough. "
                             "Consider increasing learning rate or n_steps.")

    if std_reward > 0.5 * abs(mean_reward) and mean_reward > 0:
        failure_modes.append("HIGH_VARIANCE: Policy is unstable. "
                             "Consider smaller learning rate or more n_epochs.")

    if mean_reward < 0:
        failure_modes.append("REWARD_COLLAPSE: Agent is performing worse than random. "
                             "Check reward function and environment setup.")

    if training_time > 120 and timesteps < 50000:
        failure_modes.append("SLOW_TRAINING: Training is slow relative to timesteps. "
                             "Consider reducing environment complexity or batch size.")

    if not failure_modes:
        failure_modes.append("NO_CRITICAL_FAILURES: Agent is learning normally.")

    # Recommendations
    recommendations = _generate_recommendations(mean_reward, std_reward, config, success_threshold)

    # Human-readable analysis
    text_analysis = _format_analysis(
        mean_reward, std_reward, grade, failure_modes, recommendations, config
    )

    report = {
        "mean_reward": mean_reward,
        "std_reward": std_reward,
        "performance_grade": grade,
        "pct_of_target": round(pct * 100, 1),
        "failure_modes": failure_modes,
        "recommendations": recommendations,
        "text_analysis": text_analysis,
    }

    # Save report
    _save_report(report, result.get("iteration", 0))

    logger.info(f"Evaluation complete | grade={grade} | reward={mean_reward:.2f}")
    return report


def _generate_recommendations(mean_reward, std_reward, config, threshold) -> list:
    recs = []
    lr = config.get("learning_rate", 3e-4)
    
    if mean_reward < 0.3 * threshold:
        if lr < 1e-3:
            recs.append("Increase learning_rate (try 5e-4 or 1e-3) to speed up learning")
        recs.append("Increase timesteps significantly (try 3x current)")
        recs.append("Try increasing n_steps to give agent more context")
    elif mean_reward < 0.7 * threshold:
        if std_reward > 30:
            recs.append("Reduce learning_rate slightly to stabilize training")
        recs.append("Increase n_epochs from current value to improve sample efficiency")
    else:
        recs.append("Performance is good — try fine-tuning learning_rate slightly")
        recs.append("Consider increasing timesteps for final polish")

    return recs


def _format_analysis(mean_reward, std_reward, grade, failures, recs, config) -> str:
    lines = [
        f"Performance Grade: {grade}",
        f"Mean Reward: {mean_reward:.2f} ± {std_reward:.2f}",
        f"",
        "Failure Modes Detected:",
    ]
    for f in failures:
        lines.append(f"  - {f}")
    lines.append("")
    lines.append("Recommendations:")
    for r in recs:
        lines.append(f"  - {r}")
    lines.append("")
    lines.append(f"Config snapshot: lr={config.get('learning_rate')}, "
                 f"steps={config.get('n_steps')}, "
                 f"timesteps={config.get('timesteps')}")
    return "\n".join(lines)


def _save_report(report: dict, iteration: int):
    os.makedirs("experiments/reports", exist_ok=True)
    path = f"experiments/reports/eval_iter_{iteration}.json"
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Eval report saved: {path}")
