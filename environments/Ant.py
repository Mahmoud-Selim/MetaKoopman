import gymnasium as gym
import os
import tempfile
import numpy as np
from gymnasium.envs.mujoco.ant_v5 import AntEnv
from xml.etree import ElementTree as ET
from gymnasium.wrappers.common import  TimeLimit

class AntJointFailureEnv(gym.Env):
    def __init__(self,
                 mode="meta-train",  # rl-train | meta-train | meta-test
                 dynamic_failure=False,
                 observation_noise_std=0.001,
                 seed=42,
                 render_mode="None"):

        assert mode in ["meta-train", "meta-test", "rl-train"]
        self.mode = mode
        self.dynamic_failure = dynamic_failure
        self.obs_noise_std = observation_noise_std

        self.seed = seed
        np.random.seed(self.seed)

        self.failed_joint_idx = None
        self.env = TimeLimit(AntEnv(render_mode=render_mode), 1000)

        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space
        self.render_mode = None
        self.reset(np.random.randint(0, 1e7))

    def _sample_failed_joint(self):
        if self.mode == "meta-train":
            # Avoid last joint
            return np.random.choice(np.arange(self.action_space.shape[0] - 2))
        else:
            return np.random.choice(np.arange(self.action_space.shape[0]))

    def reset(self, seed=None):
        self.failed_joint_idx = self._sample_failed_joint()
        obs, info = self.env.reset(seed=seed if seed is not None else np.random.randint(0, 1e7))
        return np.concatenate([[self.failed_joint_idx], self._apply_obs_noise(obs)]), info

    def step(self, action):
        modified_action = np.array(action, dtype=np.float32)
        if self.failed_joint_idx is not None:
            modified_action[self.failed_joint_idx] = 0.0
        obs, reward, terminated, truncated, info = self.env.step(modified_action)
        return np.concatenate([[self.failed_joint_idx], self._apply_obs_noise(obs)]), reward, terminated, truncated, info

    def _apply_obs_noise(self, obs):
        if self.obs_noise_std > 0:
            noise = np.random.normal(0, self.obs_noise_std, size=obs.shape)
            return obs + noise
        return obs

    def set_failed_joint(self, idx):
        if not self.dynamic_failure:
            raise RuntimeError("Dynamic failure not enabled.")
        self.failed_joint_idx = idx

    def render(self):
        self.render_mode = "human"
        #return self.env.render()

    def close(self):
        if hasattr(self, "env"):
            self.env.close()
