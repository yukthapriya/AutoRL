"""
Custom Robotics Environment Wrapper
Shows how to wrap Gymnasium environments with custom reward shaping.
This demonstrates robotics domain knowledge to interviewers.
"""

import numpy as np
from typing import Optional, Tuple, Dict, Any

try:
    import gymnasium as gym
    from gymnasium import spaces
    GYM_AVAILABLE = True
except ImportError:
    GYM_AVAILABLE = False


if GYM_AVAILABLE:

    class RewardShapedCartPole(gym.Wrapper):
        """
        CartPole with a shaped reward function.
        
        Standard CartPole gives +1 per step survived.
        This version also rewards:
        - Keeping the pole close to vertical
        - Keeping the cart near center
        
        Useful for demonstrating reward shaping concepts in interviews.
        """

        def __init__(self, env_name: str = "CartPole-v1", reward_scale: float = 1.0):
            env = gym.make(env_name)
            super().__init__(env)
            self.reward_scale = reward_scale

        def step(self, action) -> Tuple[np.ndarray, float, bool, bool, Dict]:
            obs, reward, terminated, truncated, info = self.env.step(action)

            # obs = [cart_pos, cart_vel, pole_angle, pole_angular_vel]
            cart_pos = obs[0]
            pole_angle = obs[2]

            # Bonus: pole close to upright (angle near 0)
            angle_bonus = 1.0 - (abs(pole_angle) / 0.2095)  # max angle is ~12 degrees
            angle_bonus = max(0.0, angle_bonus)

            # Bonus: cart near center
            center_bonus = 1.0 - (abs(cart_pos) / 2.4)  # max position is 2.4
            center_bonus = max(0.0, center_bonus)

            shaped_reward = (reward + 0.1 * angle_bonus + 0.05 * center_bonus) * self.reward_scale

            return obs, shaped_reward, terminated, truncated, info


    class RoboArmReach(gym.Env):
        """
        Minimal custom robotic arm reaching environment (no MuJoCo needed).
        A 2D arm must move its end-effector to a target position.
        
        State: [joint1_angle, joint2_angle, target_x, target_y]
        Action: [delta_joint1, delta_joint2]
        Reward: -distance to target (dense reward)
        """

        metadata = {"render_modes": ["rgb_array"]}

        def __init__(self, render_mode: Optional[str] = None):
            super().__init__()
            self.render_mode = render_mode
            self.l1 = 1.0  # link 1 length
            self.l2 = 0.8  # link 2 length
            self.max_steps = 200

            self.observation_space = spaces.Box(
                low=np.array([-np.pi, -np.pi, -2.0, -2.0], dtype=np.float32),
                high=np.array([np.pi, np.pi, 2.0, 2.0], dtype=np.float32),
            )
            self.action_space = spaces.Box(
                low=np.array([-0.1, -0.1], dtype=np.float32),
                high=np.array([0.1, 0.1], dtype=np.float32),
            )

            self.joint_angles = np.zeros(2)
            self.target = np.zeros(2)
            self.steps = 0

        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            self.joint_angles = self.np_random.uniform(-np.pi/4, np.pi/4, size=2).astype(np.float32)
            self.target = self.np_random.uniform(-1.5, 1.5, size=2).astype(np.float32)
            self.steps = 0
            return self._get_obs(), {}

        def step(self, action):
            self.joint_angles = np.clip(
                self.joint_angles + action,
                -np.pi, np.pi
            ).astype(np.float32)
            self.steps += 1

            end_effector = self._forward_kinematics()
            dist = np.linalg.norm(end_effector - self.target)

            reward = -dist
            success = dist < 0.1
            if success:
                reward += 10.0

            terminated = success
            truncated = self.steps >= self.max_steps

            return self._get_obs(), reward, terminated, truncated, {"distance": dist, "success": success}

        def _forward_kinematics(self) -> np.ndarray:
            """Compute end-effector position from joint angles."""
            x = (self.l1 * np.cos(self.joint_angles[0]) +
                 self.l2 * np.cos(self.joint_angles[0] + self.joint_angles[1]))
            y = (self.l1 * np.sin(self.joint_angles[0]) +
                 self.l2 * np.sin(self.joint_angles[0] + self.joint_angles[1]))
            return np.array([x, y])

        def _get_obs(self) -> np.ndarray:
            return np.concatenate([self.joint_angles, self.target]).astype(np.float32)

        def render(self):
            if self.render_mode == "rgb_array":
                return self._render_frame()

        def _render_frame(self) -> np.ndarray:
            try:
                import cv2
                frame = np.ones((400, 400, 3), dtype=np.uint8) * 30
                cx, cy = 200, 200
                scale = 80

                j1 = self.joint_angles[0]
                j2 = self.joint_angles[1]
                x1 = int(cx + self.l1 * np.cos(j1) * scale)
                y1 = int(cy - self.l1 * np.sin(j1) * scale)
                x2 = int(x1 + self.l2 * np.cos(j1 + j2) * scale)
                y2 = int(y1 - self.l2 * np.sin(j1 + j2) * scale)

                cv2.line(frame, (cx, cy), (x1, y1), (0, 200, 255), 4)
                cv2.line(frame, (x1, y1), (x2, y2), (0, 150, 200), 4)
                cv2.circle(frame, (cx, cy), 8, (255, 255, 255), -1)
                cv2.circle(frame, (x1, y1), 6, (200, 200, 200), -1)
                cv2.circle(frame, (x2, y2), 8, (0, 255, 100), -1)

                tx = int(cx + self.target[0] * scale)
                ty = int(cy - self.target[1] * scale)
                cv2.drawMarker(frame, (tx, ty), (0, 0, 255),
                               cv2.MARKER_CROSS, 20, 2)
                return frame
            except ImportError:
                return np.zeros((400, 400, 3), dtype=np.uint8)


    # Register the custom env so Gymnasium can find it
    try:
        gym.register(
            id="RoboArmReach-v0",
            entry_point="envs.custom_env:RoboArmReach",
            max_episode_steps=200,
        )
    except Exception:
        pass  # Already registered


def get_env(env_name: str, reward_scale: float = 1.0):
    """Factory function to get any supported environment."""
    if not GYM_AVAILABLE:
        raise ImportError("gymnasium not installed. Run: pip install gymnasium")

    if env_name == "RoboArmReach-v0":
        return RoboArmReach()
    elif "CartPole" in env_name:
        return RewardShapedCartPole(env_name, reward_scale=reward_scale)
    else:
        return gym.make(env_name)
