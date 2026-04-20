"""
RoboAgent — Main Entry Point
Usage:
    python main.py
    python main.py --task "Train a hopper to walk" --iterations 7
    python main.py --demo   (runs with simulated data, no RL needed)
"""

import os
import sys
import argparse
from dotenv import load_dotenv

load_dotenv()

def check_api_key():
    key = os.getenv("ANTHROPIC_API_KEY", "")
    if not key or key == "your_anthropic_api_key_here":
        print("\n❌ ERROR: ANTHROPIC_API_KEY not set!")
        print("1. Copy .env.example to .env")
        print("2. Add your key: ANTHROPIC_API_KEY=sk-ant-...")
        print("3. Get a key at: https://console.anthropic.com\n")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="RoboAgent — Autonomous RL Experiment Loop")
    parser.add_argument("--task", type=str, default="Train a CartPole balancing agent",
                        help="Natural language description of the robotics task")
    parser.add_argument("--iterations", type=int, default=5,
                        help="Maximum number of experiment iterations")
    parser.add_argument("--demo", action="store_true",
                        help="Run in demo mode with simulated data (no RL stack needed)")
    args = parser.parse_args()

    check_api_key()

    print("""
╔══════════════════════════════════════════════════════════╗
║          🤖  RoboAgent — Autonomous RL Research          ║
║     Agentic AI Framework for Robotics Experiments        ║
╚══════════════════════════════════════════════════════════╝
    """)

    if args.demo:
        print("🎮 DEMO MODE: Using simulated experiment results")
        print("   (Install gymnasium + stable-baselines3 for real RL)\n")
        # Patch experiment tool to always simulate
        import mcp_tools.experiment_tool as et
        et.GYM_AVAILABLE = False

    from agent.orchestrator import run_agent
    
    final_state = run_agent(
        task=args.task,
        max_iterations=args.iterations,
    )

    print("\n🎯 FINAL SUMMARY")
    print(f"   Task: {final_state['task']}")
    print(f"   Best Reward: {final_state['best_reward']:.2f}")
    print(f"   Iterations Run: {final_state['iteration']}")
    print(f"\n💡 View dashboard: streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
