"""
MCP Tool: vision_tool
Uses Claude VLM to visually analyze robot rollout videos/frames.
"""

import os
import base64
import json
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

from utils.logger import AgentLogger

logger = AgentLogger("vision_tool")


def analyze_failure_visually(
    video_path: str,
    metrics: dict,
    task: str,
) -> str:
    """
    MCP Tool: Use Claude Vision to analyze a robot rollout video.
    Extracts key frames and asks Claude to identify failure modes.

    Args:
        video_path: Path to .mp4 rollout video
        metrics: Dict with mean_reward, std_reward, etc.
        task: Natural language description of the task

    Returns:
        str — VLM analysis of what's failing and why
    """
    if not ANTHROPIC_AVAILABLE:
        return _fallback_analysis(metrics)

    if not os.path.exists(video_path):
        logger.warning(f"Video not found: {video_path}")
        return _fallback_analysis(metrics)

    # Extract frames from video
    frames_b64 = _extract_frames(video_path, num_frames=4)

    if not frames_b64:
        logger.warning("Could not extract frames from video")
        return _fallback_analysis(metrics)

    # Build VLM prompt
    content = []
    for i, frame_b64 in enumerate(frames_b64):
        content.append({
            "type": "text",
            "text": f"Frame {i+1} of {len(frames_b64)} (evenly sampled from rollout):"
        })
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": frame_b64,
            }
        })

    content.append({
        "type": "text",
        "text": f"""
Task: {task}
Performance metrics: mean_reward={metrics.get('mean_reward', 'N/A'):.2f}, 
std_reward={metrics.get('std_reward', 'N/A'):.2f}

These frames are sampled from a reinforcement learning rollout video.
Please analyze what the agent is doing and identify:

1. BEHAVIOR: What is the agent doing in each frame?
2. FAILURE_MODE: Is this a perception failure, control failure, or reward function issue?
3. ROOT_CAUSE: What is the likely root cause of poor performance?
4. SUGGESTION: What config change would most likely improve performance?

Be specific and concise. This analysis will be used by an autonomous agent to decide
what to change in the next experiment.
"""
    })

    try:
        client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        response = client.messages.create(
            model=os.getenv("MODEL_VISION", "claude-opus-4-5"),
            max_tokens=1000,
            messages=[{"role": "user", "content": content}]
        )
        analysis = response.content[0].text
        logger.info("VLM analysis complete")
        return analysis

    except Exception as e:
        logger.error(f"VLM call failed: {e}")
        return _fallback_analysis(metrics)


def _extract_frames(video_path: str, num_frames: int = 4) -> list:
    """Extract evenly spaced frames from a video as base64 JPEGs."""
    if not CV2_AVAILABLE:
        logger.warning("OpenCV not available, cannot extract frames")
        return []

    try:
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames == 0:
            return []

        indices = [int(i * total_frames / num_frames) for i in range(num_frames)]
        frames_b64 = []

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                frames_b64.append(base64.b64encode(buffer).decode("utf-8"))

        cap.release()
        return frames_b64

    except Exception as e:
        logger.error(f"Frame extraction failed: {e}")
        return []


def _fallback_analysis(metrics: dict) -> str:
    """Text-only fallback when video is unavailable."""
    mean_reward = metrics.get("mean_reward", 0)
    std_reward = metrics.get("std_reward", 0)

    if mean_reward < 50:
        return ("BEHAVIOR: Agent appears to be taking random actions. "
                "FAILURE_MODE: Exploration/learning failure. "
                "ROOT_CAUSE: Learning rate may be too low or timesteps insufficient. "
                "SUGGESTION: Increase learning_rate to 1e-3 and double timesteps.")
    elif mean_reward < 200:
        return ("BEHAVIOR: Agent has learned basic behavior but struggles to maintain it. "
                "FAILURE_MODE: Control instability. "
                "ROOT_CAUSE: High variance in rewards suggests unstable policy. "
                "SUGGESTION: Reduce learning_rate and increase n_epochs for stability.")
    elif mean_reward < 400:
        return ("BEHAVIOR: Agent performs well in early rollout but fails later. "
                "FAILURE_MODE: Partial policy — handles easy cases but not edge cases. "
                "ROOT_CAUSE: Insufficient training diversity. "
                "SUGGESTION: Increase n_steps to allow agent to see more diverse states.")
    else:
        return ("BEHAVIOR: Agent appears to be performing well. "
                "FAILURE_MODE: None critical detected. "
                "ROOT_CAUSE: Near-optimal performance. "
                "SUGGESTION: Minor tuning — slightly increase timesteps for final convergence.")
