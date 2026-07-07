import gymnasium as gym
import os
import tempfile
import numpy as np
from gymnasium.envs.mujoco.hopper_v5 import HopperEnv
from xml.etree import ElementTree as ET
from gymnasium.wrappers.common import  TimeLimit

class HopperGravityEnv(gym.Env):
    def __init__(self, 
                 mode="meta-train",  # rl-train | meta-train | meta-test
                 gravity_train_range=(-1.0, 1.0),
                 gravity_test_range=(-1.5, 1.5),
                 gravity_rl_range=(-1.5, 1.5),
                 dynamic_gravity=False,
                 observation_noise_std=0.001,
                 seed=42,
                 render_mode="None"):

        assert mode in ["meta-train", "meta-test", "rl-train"]
        self.mode = mode
        self.dynamic_gravity = dynamic_gravity
        self.obs_noise_std = observation_noise_std

        self.train_range = gravity_train_range
        self.test_range = gravity_test_range
        self.rl_range = gravity_rl_range
        self.stress_values = list(range(0, 5))
        self.original_xml = os.path.join("assets", "hopper.xml")
        self.gravity_shift = 0.0  # delta to -9.81
        self.seed = seed
        np.random.seed(self.seed)

        self.render_mode = render_mode
        self.modified_xml_path = self._generate_gravity_xml(self.gravity_shift)
        self.env = TimeLimit(HopperEnv(xml_file=self.modified_xml_path, render_mode=self.render_mode), 1000)

        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space

        self.reset(np.random.randint(0, 1e7))
        #self.temp = []

    def _sample_gravity_from_mode(self):
        if self.mode == "rl-train":
            return np.random.uniform(*self.rl_range)
        elif self.mode == "meta-train":
            return np.random.uniform(*self.train_range)
        elif self.mode == "meta-test":
            return np.random.uniform(*self.test_range)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def _generate_gravity_xml(self, gravity_delta):
        new_gravity = -9.81 + gravity_delta

        tree = ET.parse(self.original_xml)
        root = tree.getroot()

        for option in root.iter('option'):
            if "gravity" in option.attrib:
                option.attrib['gravity'] = f"0 0 {new_gravity:.5f}"
                break
        else:
            raise ValueError("Could not find <option gravity=...> in XML.")

        tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".xml", mode='w')
        tree.write(tmp_file.name)
        return tmp_file.name

    def reset(self, seed=None):
        self.gravity_shift = self._sample_gravity_from_mode()
        self.modified_xml_path = self._generate_gravity_xml(self.gravity_shift)

        if hasattr(self, "env"):
            self.env.close()

        self.env = TimeLimit(HopperEnv(xml_file=self.modified_xml_path, render_mode=self.render_mode), 1000)
        obs, info = self.env.reset(seed=seed if seed is not None else np.random.randint(0, 1e7))

        return np.concatenate([[self.gravity_shift], self._apply_obs_noise(obs)]), info


    def reset_with_shift(self, shift, seed=None):
        self.gravity_shift = shift
        self.modified_xml_path = self._generate_gravity_xml(self.gravity_shift)
        if hasattr(self, "env"):
            self.env.close()

        self.env = TimeLimit(HopperEnv(xml_file=self.modified_xml_path, render_mode=self.render_mode), 1000)
        obs, info = self.env.reset(seed=seed if seed is not None else np.random.randint(0, 1e7))

        return np.concatenate([[self.gravity_shift], self._apply_obs_noise(obs)]), info


    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return np.concatenate([[self.gravity_shift], self._apply_obs_noise(obs)]), reward, terminated, truncated, info

    def _apply_obs_noise(self, obs):
        if self.obs_noise_std > 0:
            noise = np.random.normal(0, self.obs_noise_std, size=obs.shape)
            return obs + noise
        return obs

    def set_gravity(self, new_delta):
        if not self.dynamic_gravity:
            raise RuntimeError("Dynamic gravity is not enabled.")
        self.gravity_shift = new_delta
        self.modified_xml_path = self._generate_gravity_xml(new_delta)
        self.env.close()

    def render(self):
        self.render_mode = "human"
        #return self.env.render()

    def close(self):
        if hasattr(self, "env"):
            self.env.close()
        if os.path.exists(self.modified_xml_path):
            os.remove(self.modified_xml_path)
