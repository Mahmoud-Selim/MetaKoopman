import gymnasium as gym
import os
import tempfile
import numpy as np
from gymnasium.envs.mujoco.walker2d_v5 import Walker2dEnv
from xml.etree import ElementTree as ET
from gymnasium.wrappers.common import  TimeLimit

class Walker2dFrictionEnv(gym.Env):
    def __init__(self, 
                 mode="meta-train",  # rl-train | meta-train | meta-test
                 friction_train_range=(0.3, 3.0),
                 friction_test_range=(0.2, 5.0),
                 friction_rl_range=(0.2, 5.0),
                 dynamic_friction=False,
                 observation_noise_std=0.001,
                 seed=42):

        assert mode in ["meta-train", "meta-test", "rl-train"]
        self.mode = mode
        self.dynamic_friction = dynamic_friction
        self.obs_noise_std = observation_noise_std
        self.stress_values = [1, 1.5, 2, 2.5, 3]
        self.train_range = friction_train_range
        self.test_range = friction_test_range
        self.rl_range = friction_rl_range

        self.original_xml = os.path.join("assets", "walker2d.xml")
        self.friction_multiplier = 1.0
        self.seed = seed
        np.random.seed(self.seed)

        self.modified_xml_path = self._generate_friction_xml(self.friction_multiplier)
        self.env = TimeLimit(Walker2dEnv(xml_file=self.modified_xml_path, render_mode="human"), 1000)

        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space
        self.render_mode = None
        self.reset(np.random.randint(0, 1e7))
        #self.temp = []

    def _sample_friction_from_mode(self):
        if self.mode == "rl-train":
            return np.random.uniform(*self.rl_range)
        elif self.mode == "meta-train":
            return np.random.uniform(*self.train_range)
        elif self.mode == "meta-test":
            return np.random.uniform(*self.test_range)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def _generate_friction_xml(self, multiplier):
        tree = ET.parse(self.original_xml)
        root = tree.getroot()

        for geom in root.iter('geom'):
            if "friction" in geom.attrib:
                base_vals = [float(x) for x in geom.attrib["friction"].strip().split()]
                scaled_vals = [f"{x * multiplier:.5f}" for x in base_vals]
                geom.attrib["friction"] = " ".join(scaled_vals)

        tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".xml", mode='w')
        tree.write(tmp_file.name)
        return tmp_file.name

    def reset(self, seed=None):
        self.friction_multiplier = self._sample_friction_from_mode()
        self.modified_xml_path = self._generate_friction_xml(self.friction_multiplier)

        if hasattr(self, "env"):
            self.env.close()

        self.env = TimeLimit(Walker2dEnv(xml_file=self.modified_xml_path, render_mode=self.render_mode), 1000)
        obs, info = self.env.reset(seed=seed if seed is not None else np.random.randint(0, 1e7))
        return np.concatenate([[self.friction_multiplier], self._apply_obs_noise(obs)]), info

    def reset_with_shift(self, shift, seed=None):
        self.friction_multiplier = shift
        self.modified_xml_path = self._generate_friction_xml(self.friction_multiplier)

        if hasattr(self, "env"):
            self.env.close()

        self.env = TimeLimit(Walker2dEnv(xml_file=self.modified_xml_path, render_mode=self.render_mode), 1000)
        obs, info = self.env.reset(seed=seed if seed is not None else np.random.randint(0, 1e7))
        return np.concatenate([[self.friction_multiplier], self._apply_obs_noise(obs)]), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return np.concatenate([[self.friction_multiplier], self._apply_obs_noise(obs)]), reward, terminated, truncated, info

    def _apply_obs_noise(self, obs):
        if self.obs_noise_std > 0:
            noise = np.random.normal(0, self.obs_noise_std, size=obs.shape)
            return obs + noise
        return obs

    def set_friction(self, new_multiplier):
        if not self.dynamic_friction:
            raise RuntimeError("Dynamic friction is not enabled.")
        self.friction_multiplier = new_multiplier
        self.modified_xml_path = self._generate_friction_xml(new_multiplier)
        self.env.close()

    def render(self):
        self.render_mode = "human"
        #return self.env.render()

    def close(self):
        if hasattr(self, "env"):
            self.env.close()
        if os.path.exists(self.modified_xml_path):
            os.remove(self.modified_xml_path)
