"""
MCP Tool: config_tool
Read and write experiment configurations.
"""

import os
import json
from typing import Optional
from utils.logger import AgentLogger

logger = AgentLogger("config_tool")

DEFAULT_CONFIG = {
    "env": "CartPole-v1",
    "learning_rate": 0.0003,
    "n_steps": 2048,
    "batch_size": 64,
    "n_epochs": 10,
    "reward_scale": 1.0,
    "timesteps": 10000,
    "success_threshold": 450,
}

CONFIG_PATH = "configs/current_config.json"


def read_config(path: Optional[str] = None) -> dict:
    """
    MCP Tool: Read current experiment config from disk.
    Returns default config if none exists.
    """
    target = path or CONFIG_PATH
    if os.path.exists(target):
        with open(target) as f:
            config = json.load(f)
        logger.info(f"Config loaded from {target}")
        return config
    logger.info("No config found, using defaults")
    return DEFAULT_CONFIG.copy()


def modify_config(changes: dict, base_config: Optional[dict] = None) -> dict:
    """
    MCP Tool: Apply changes to a config and save it.
    
    Args:
        changes: Dict of keys to update
        base_config: Base config to modify (uses current saved config if None)
    
    Returns:
        Updated config dict
    """
    config = base_config or read_config()
    updated = {**config, **changes}

    # Validate bounds
    updated["learning_rate"] = float(np.clip(updated.get("learning_rate", 3e-4), 1e-5, 1e-2))
    updated["n_steps"] = int(np.clip(updated.get("n_steps", 2048), 64, 8192))
    updated["batch_size"] = int(np.clip(updated.get("batch_size", 64), 16, 512))
    updated["n_epochs"] = int(np.clip(updated.get("n_epochs", 10), 1, 30))
    updated["timesteps"] = int(np.clip(updated.get("timesteps", 10000), 1000, 500000))

    # Save
    os.makedirs("configs", exist_ok=True)
    with open(CONFIG_PATH, "w") as f:
        json.dump(updated, f, indent=2)

    logger.info(f"Config updated: {changes}")
    return updated


def save_config_snapshot(config: dict, label: str):
    """Save a named snapshot of a config for comparison."""
    os.makedirs("configs/snapshots", exist_ok=True)
    path = f"configs/snapshots/{label}.json"
    with open(path, "w") as f:
        json.dump(config, f, indent=2)
    logger.info(f"Config snapshot saved: {path}")


try:
    import numpy as np
except ImportError:
    import math
    class np:
        @staticmethod
        def clip(val, lo, hi):
            return max(lo, min(hi, val))
