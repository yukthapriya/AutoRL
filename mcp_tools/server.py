"""
RoboAgent MCP Server
Exposes experiment tools as a proper MCP server using anthropic-mcp SDK.
Run with: python3 mcp_tools/server.py
"""

import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp_tools.experiment_tool import run_experiment
from mcp_tools.eval_tool import evaluate_results
from mcp_tools.config_tool import read_config, modify_config
from mcp_tools.vision_tool import analyze_failure_visually
from utils.logger import AgentLogger

logger = AgentLogger("mcp_server")

# Try importing real MCP SDK (optional - install with: pip install mcp)
try:
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp import types
    MCP_AVAILABLE = True
except ImportError:
    MCP_AVAILABLE = False


def run_tool(name: str, arguments: dict) -> str:
    """Execute a tool by name and return JSON string result."""
    if name == "run_experiment":
        result = run_experiment(
            env_name=arguments.get("env_name", "CartPole-v1"),
            config=arguments.get("config", {}),
            iteration=arguments.get("iteration", 1),
        )
        return json.dumps(result, indent=2)

    elif name == "evaluate_results":
        report = evaluate_results(
            result=arguments["result"],
            config=arguments["config"],
        )
        return json.dumps(report, indent=2)

    elif name == "read_config":
        return json.dumps(read_config(), indent=2)

    elif name == "modify_config":
        updated = modify_config(changes=arguments["changes"])
        return json.dumps(updated, indent=2)

    elif name == "analyze_failure_visually":
        analysis = analyze_failure_visually(
            video_path=arguments["video_path"],
            metrics=arguments.get("metrics", {}),
            task=arguments.get("task", "robotics task"),
        )
        return analysis

    else:
        return json.dumps({"error": f"Unknown tool: {name}"})


TOOL_DEFINITIONS = [
    {
        "name": "run_experiment",
        "description": "Run a reinforcement learning training experiment and return metrics.",
        "parameters": {
            "env_name": "Gymnasium env name (e.g. CartPole-v1)",
            "config": "Hyperparameter dict: learning_rate, n_steps, batch_size, timesteps",
            "iteration": "Current iteration number"
        }
    },
    {
        "name": "evaluate_results",
        "description": "Grade experiment results and identify failure modes.",
        "parameters": {"result": "Result from run_experiment", "config": "Config used"}
    },
    {
        "name": "read_config",
        "description": "Read the saved experiment config from disk.",
        "parameters": {}
    },
    {
        "name": "modify_config",
        "description": "Update experiment hyperparameters and save.",
        "parameters": {"changes": "Dict of keys to update"}
    },
    {
        "name": "analyze_failure_visually",
        "description": "Use Claude VLM to analyze a robot rollout video.",
        "parameters": {"video_path": "Path to .mp4", "metrics": "Metrics dict", "task": "Task description"}
    },
]


async def run_mcp_server():
    """Run as real MCP server (requires: pip install mcp)."""
    server = Server("roboagent")

    @server.list_tools()
    async def list_tools():
        return [
            types.Tool(
                name=t["name"],
                description=t["description"],
                inputSchema={"type": "object", "properties": {
                    k: {"type": "string", "description": v}
                    for k, v in t["parameters"].items()
                }}
            )
            for t in TOOL_DEFINITIONS
        ]

    @server.call_tool()
    async def call_tool(name, arguments):
        result = run_tool(name, arguments)
        return [types.TextContent(type="text", text=result)]

    async with stdio_server() as streams:
        await server.run(streams[0], streams[1], server.create_initialization_options())


if __name__ == "__main__":
    if MCP_AVAILABLE:
        logger.info("Starting MCP server (stdio mode)...")
        asyncio.run(run_mcp_server())
    else:
        print("MCP SDK not installed. Install with: pip install mcp")
        print("\nAvailable tools:")
        for t in TOOL_DEFINITIONS:
            print(f"  - {t['name']}: {t['description']}")
        print("\nYou can still use tools directly via the orchestrator: python3 main.py --demo")
