"""
RoboAgent Trajectory Evaluator
Grades the agent's decisions at each step — not just final reward.
This is what separates good agentic systems from basic LLM chains.

Run with: python tests/eval_trajectory.py
"""

import json
import os
import sys
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

from utils.logger import AgentLogger

logger = AgentLogger("trajectory_eval")


# ─── Trajectory Grader ───────────────────────────────────────────────────────

def grade_trajectory(history: list[dict], task: str) -> dict:
    """
    Grade the agent's full decision trajectory using an LLM judge.
    
    Evaluates:
    - Did the agent make logical config changes based on results?
    - Did it correctly identify failure modes?
    - Did performance improve over iterations?
    - Were the hypotheses reasonable?
    
    Returns a dict with scores and detailed feedback.
    """
    if not history:
        return {"error": "No history to evaluate"}

    if not ANTHROPIC_AVAILABLE:
        return _heuristic_grade(history)

    # Format history for the judge
    history_text = _format_history(history)

    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

    prompt = f"""You are an expert evaluator of autonomous AI agent systems for robotics research.

Task the agent was given: {task}

Agent's full decision trajectory:
{history_text}

Grade the agent on each of the following dimensions from 0-10:

1. LOGICAL_REASONING: Did the agent make sensible config changes based on the results it saw?
2. FAILURE_DETECTION: Did the agent correctly identify what was going wrong?
3. IMPROVEMENT_TREND: Did performance actually improve across iterations?
4. HYPOTHESIS_QUALITY: Were the agent's hypotheses specific and testable?
5. CONVERGENCE: Did the agent converge toward a solution efficiently?

Respond ONLY with valid JSON in this exact format:
{{
  "scores": {{
    "logical_reasoning": 8,
    "failure_detection": 7,
    "improvement_trend": 9,
    "hypothesis_quality": 6,
    "convergence": 7
  }},
  "overall_score": 7.4,
  "strengths": ["strength 1", "strength 2"],
  "weaknesses": ["weakness 1", "weakness 2"],
  "summary": "2-3 sentence overall assessment"
}}"""

    try:
        response = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}]
        )
        raw = response.content[0].text.strip()
        if "```" in raw:
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        result = json.loads(raw)
        logger.info(f"Trajectory grade: {result.get('overall_score')}/10")
        return result
    except Exception as e:
        logger.error(f"LLM grading failed: {e}")
        return _heuristic_grade(history)


def _format_history(history: list[dict]) -> str:
    lines = []
    for h in history:
        lines.append(f"--- Iteration {h.get('iteration')} ---")
        lines.append(f"Config: lr={h.get('config', {}).get('learning_rate')}, "
                     f"steps={h.get('config', {}).get('n_steps')}, "
                     f"timesteps={h.get('config', {}).get('timesteps')}")
        lines.append(f"Result: mean_reward={h.get('mean_reward', 0):.2f}")
        lines.append(f"Hypothesis: {h.get('hypothesis', 'none')}")
        lines.append(f"Failure analysis: {h.get('failure_analysis', 'none')[:200]}")
        lines.append("")
    return "\n".join(lines)


def _heuristic_grade(history: list[dict]) -> dict:
    """Fallback: grade purely from metrics when LLM unavailable."""
    rewards = [h.get("mean_reward", 0) for h in history]
    
    # Did it improve?
    improving = sum(1 for i in range(1, len(rewards)) if rewards[i] > rewards[i-1])
    improvement_score = (improving / max(len(rewards) - 1, 1)) * 10

    # How much total improvement?
    total_gain = rewards[-1] - rewards[0] if rewards else 0
    gain_score = min(10, max(0, total_gain / 50))

    overall = round((improvement_score + gain_score) / 2, 1)

    return {
        "scores": {
            "logical_reasoning": round(improvement_score, 1),
            "failure_detection": 5.0,
            "improvement_trend": round(improvement_score, 1),
            "hypothesis_quality": 5.0,
            "convergence": round(gain_score, 1),
        },
        "overall_score": overall,
        "strengths": ["Metrics-based assessment only"],
        "weaknesses": ["Install anthropic for full LLM grading"],
        "summary": f"Reward improved from {rewards[0]:.1f} to {rewards[-1]:.1f} over {len(rewards)} iterations.",
        "heuristic": True,
    }


# ─── Test Suite ───────────────────────────────────────────────────────────────

def run_unit_tests():
    """Unit tests for each MCP tool."""
    print("\n" + "="*50)
    print("🧪 Running MCP Tool Unit Tests")
    print("="*50)

    passed = 0
    failed = 0

    # Test 1: experiment_tool (simulated)
    print("\n[1] Testing experiment_tool (simulated mode)...")
    try:
        from mcp_tools.experiment_tool import _simulate_experiment
        result = _simulate_experiment({"env": "CartPole-v1", "timesteps": 1000}, iteration=1)
        assert "mean_reward" in result
        assert "std_reward" in result
        assert isinstance(result["mean_reward"], float)
        print("    ✅ PASSED")
        passed += 1
    except Exception as e:
        print(f"    ❌ FAILED: {e}")
        failed += 1

    # Test 2: eval_tool
    print("\n[2] Testing eval_tool...")
    try:
        from mcp_tools.eval_tool import evaluate_results
        fake_result = {"mean_reward": 200.0, "std_reward": 30.0,
                       "training_time": 45.0, "timesteps": 10000, "iteration": 1}
        fake_config = {"learning_rate": 3e-4, "n_steps": 2048, "success_threshold": 450}
        report = evaluate_results(fake_result, fake_config)
        assert "performance_grade" in report
        assert "failure_modes" in report
        assert "recommendations" in report
        assert report["performance_grade"] in ["A","B","C","D","F"]
        print(f"    ✅ PASSED (grade={report['performance_grade']})")
        passed += 1
    except Exception as e:
        print(f"    ❌ FAILED: {e}")
        failed += 1

    # Test 3: config_tool
    print("\n[3] Testing config_tool (read/write)...")
    try:
        from mcp_tools.config_tool import read_config, modify_config
        config = read_config()
        assert isinstance(config, dict)
        updated = modify_config({"learning_rate": 0.001}, base_config=config)
        assert abs(updated["learning_rate"] - 0.001) < 1e-6
        print(f"    ✅ PASSED (lr updated to {updated['learning_rate']})")
        passed += 1
    except Exception as e:
        print(f"    ❌ FAILED: {e}")
        failed += 1

    # Test 4: vision_tool fallback
    print("\n[4] Testing vision_tool (fallback mode)...")
    try:
        from mcp_tools.vision_tool import _fallback_analysis
        analysis = _fallback_analysis({"mean_reward": 80.0})
        assert "FAILURE_MODE" in analysis
        assert "SUGGESTION" in analysis
        print("    ✅ PASSED")
        passed += 1
    except Exception as e:
        print(f"    ❌ FAILED: {e}")
        failed += 1

    # Test 5: Logger
    print("\n[5] Testing logger...")
    try:
        from utils.logger import AgentLogger
        log = AgentLogger("test")
        log.info("Test log message")
        print("    ✅ PASSED")
        passed += 1
    except Exception as e:
        print(f"    ❌ FAILED: {e}")
        failed += 1

    # Summary
    print("\n" + "="*50)
    print(f"Results: {passed} passed, {failed} failed")
    if failed == 0:
        print("🎉 All tests passed!")
    else:
        print("⚠️  Some tests failed. Check above for details.")
    print("="*50 + "\n")

    return failed == 0


# ─── Entry Point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit", action="store_true", help="Run unit tests only")
    parser.add_argument("--trajectory", type=str, help="Path to experiment JSON to grade")
    args = parser.parse_args()

    if args.unit or not args.trajectory:
        run_unit_tests()

    if args.trajectory:
        if not os.path.exists(args.trajectory):
            print(f"File not found: {args.trajectory}")
            sys.exit(1)
        with open(args.trajectory) as f:
            run_data = json.load(f)
        print("\n🔍 Grading agent trajectory...")
        result = grade_trajectory(run_data.get("history", []), run_data.get("task", "robotics task"))
        print(json.dumps(result, indent=2))
