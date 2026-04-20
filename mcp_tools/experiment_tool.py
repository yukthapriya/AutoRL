"""
MCP Tool: run_experiment
Runs a Gymnasium RL training job and returns metrics.
"""

import os
import json
import time
import numpy as np
from datetime import datetime
from typing import Optional

try:
    import gymnasium as gym
    from stable_baselines3 import PPO
    from stable_baselines3.common.evaluation import evaluate_policy
    from stable_baselines3.common.vec_env import DummyVecEnv, VecVideoRecorder
    GYM_AVAILABLE = True
except ImportError:
    GYM_AVAILABLE = False

from utils.logger import AgentLogger

logger = AgentLogger("experiment_tool")


def run_experiment(
    env_name: str,
    config: dict,
    iteration: int,
    record_video: bool = True,
) -> dict:
    """
    MCP Tool: Runs an RL training experiment.
    
    Args:
        env_name: Gymnasium environment name
        config: Hyperparameter config dict
        iteration: Current iteration number
        record_video: Whether to record a rollout video
    
    Returns:
        dict with mean_reward, std_reward, training_time, video_path, config
    """
    logger.info(f"Starting experiment | env={env_name} | iter={iteration}")
    start_time = time.time()

    os.makedirs("experiments/videos", exist_ok=True)
    os.makedirs("experiments/models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    if not GYM_AVAILABLE:
        logger.warning("Gymnasium/SB3 not installed — returning simulated results")
        return _simulate_experiment(config, iteration)

    try:
        # Build environment
        env = DummyVecEnv([lambda: gym.make(env_name)])

        # Build PPO model
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=config.get("learning_rate", 3e-4),
            n_steps=config.get("n_steps", 2048),
            batch_size=config.get("batch_size", 64),
            n_epochs=config.get("n_epochs", 10),
            verbose=0,
        )

        timesteps = config.get("timesteps", 10000)
        model.learn(total_timesteps=timesteps)

        # Evaluate
        eval_env = DummyVecEnv([lambda: gym.make(env_name)])
        mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=10)

        # Save model
        model_path = f"experiments/models/iter_{iteration}_reward_{mean_reward:.1f}"
        model.save(model_path)

        # Record video
        video_path = None
        if record_video:
            video_path = _record_rollout(env_name, model, iteration)

        training_time = time.time() - start_time
        logger.info(f"Experiment complete | reward={mean_reward:.2f} ± {std_reward:.2f} | time={training_time:.1f}s")

        return {
            "iteration": iteration,
            "env": env_name,
            "mean_reward": float(mean_reward),
            "std_reward": float(std_reward),
            "training_time": training_time,
            "timesteps": timesteps,
            "model_path": model_path,
            "video_path": video_path,
            "config": config,
            "timestamp": datetime.now().isoformat(),
        }

    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        return _simulate_experiment(config, iteration, error=str(e))


def _record_rollout(env_name: str, model, iteration: int) -> Optional[str]:
    """Record a short video of the agent's behavior."""
    try:
        video_folder = f"experiments/videos/iter_{iteration}"
        os.makedirs(video_folder, exist_ok=True)
        
        env = DummyVecEnv([lambda: gym.make(env_name, render_mode="rgb_array")])
        env = VecVideoRecorder(
            env,
            video_folder,
            record_video_trigger=lambda x: x == 0,
            video_length=200,
            name_prefix=f"iter_{iteration}"
        )
        
        obs = env.reset()
        for _ in range(200):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, _ = env.step(action)
            if done.any():
                break
        
        env.close()
        video_path = f"{video_folder}/iter_{iteration}-step-0-to-step-200.mp4"
        return video_path if os.path.exists(video_path) else None
    except Exception as e:
        logger.warning(f"Video recording failed: {e}")
        return None


def _simulate_experiment(config: dict, iteration: int, error: str = None) -> dict:
    """Fallback: simulate results for testing without full RL stack."""
    base_reward = 50 + (iteration * 30) + np.random.normal(0, 10)
    base_reward = min(base_reward, 500)
    
    return {
        "iteration": iteration,
        "env": config.get("env", "CartPole-v1"),
        "mean_reward": float(base_reward),
        "std_reward": float(np.random.uniform(5, 20)),
        "training_time": float(np.random.uniform(10, 60)),
        "timesteps": config.get("timesteps", 10000),
        "model_path": None,
        "video_path": None,
        "config": config,
        "simulated": True,
        "error": error,
        "timestamp": datetime.now().isoformat(),
    }
