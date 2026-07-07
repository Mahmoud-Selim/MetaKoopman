import gymnasium as gym
import os
import tempfile
import numpy as np
from gymnasium.envs.mujoco.half_cheetah_v5 import HalfCheetahEnv
from xml.etree import ElementTree as ET
from gymnasium.wrappers.common import  TimeLimit

class HalfCheetahSlopeEnv(gym.Env):
    def __init__(self, 
                 mode="meta-train",  # rl-train | meta-train | meta-test
                 slope_train_range=(-10, 10),
                 slope_test_range=(-15, 15),
                 slope_rl_range=(-15, 15),
                 dynamic_slope=False,
                 observation_noise_std=0.001,
                 seed=42,
                 render_mode="None"):
        
        assert mode in ["meta-train", "meta-test", "rl-train"]
        self.mode = mode
        self.dynamic_slope = dynamic_slope
        self.obs_noise_std = observation_noise_std

        self.train_range = slope_train_range
        self.test_range = slope_test_range
        self.rl_range = slope_rl_range

        self.original_xml = os.path.join("assets", "half_cheetah.xml")
        self.slope_deg = 0.0  # will be randomized on reset

        self.modified_xml_path = self._generate_slope_xml(self.slope_deg)
        #super().__init__(xml_file=self.modified_xml_path)
        self.render_mode = render_mode
        self.env = TimeLimit(HalfCheetahEnv(xml_file=self.modified_xml_path, render_mode=self.render_mode), 1000)
        
        # Proxy common attributes
        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space
        self.seed=seed
        np.random.seed(self.seed)
        self.reset(np.random.randint(0, 1e7))
        #self.render_mode = None
        #self.temp = []

    def _sample_slope_from_mode(self):
        if self.mode == "rl-train":
            return int(np.random.uniform(*self.rl_range))
        elif self.mode == "meta-train":
            return int(np.random.uniform(*self.train_range))
        elif self.mode == "meta-test":
            # Sample from disjoint test ranges
            return int(np.random.uniform(*self.test_range))
            #low = np.random.uniform(self.test_range[0], self.test_range[1])
            #high = np.random.uniform(self.test_range[2], self.test_range[3])
            #return int(np.random.choice([low, high]))
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def _generate_slope_xml(self, slope_deg):
        tree = ET.parse(self.original_xml)
        root = tree.getroot()

        for geom in root.iter('geom'):
            if geom.attrib.get('name') == 'floor':
                geom.attrib['euler'] = f"0 {slope_deg} 0"
                break
        else:
            raise ValueError("Could not find 'floor' geom in XML.")

        tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".xml", mode='w')
        tree.write(tmp_file.name)
        return tmp_file.name

    def reset(self, seed = None):
        self.slope_deg = (self._sample_slope_from_mode() / 180) * np.pi
        self.modified_xml_path = self._generate_slope_xml(self.slope_deg)

        # Kill old env and reload
        if hasattr(self, "env"):
            self.env.close()

        # Rebuild sim
        self.env = TimeLimit(HalfCheetahEnv(xml_file=self.modified_xml_path, render_mode=self.render_mode), 1000) #HalfCheetahEnv(xml_file=self.modified_xml_path)
        obs, info = self.env.reset(seed=seed) if seed is not None else self.env.reset(seed=np.random.randint(0, 1e7))
        
        return np.concatenate([[self.slope_deg], self._apply_obs_noise(obs)]), info
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return np.concatenate([[self.slope_deg], self._apply_obs_noise(obs)]), reward, terminated, truncated, info

    def _apply_obs_noise(self, obs):
        if self.obs_noise_std > 0:
            noise = np.random.normal(0, self.obs_noise_std, size=obs.shape)
            return obs + noise
        return obs

    def set_slope(self, new_slope_deg):
        if not self.dynamic_slope:
            raise RuntimeError("Dynamic slope is not enabled.")
        self.slope_deg = new_slope_deg
        self.modified_xml_path = self._generate_slope_xml(new_slope_deg)

        # Kill and reload env with new slope
        self.env.close()

    def render(self):
        return self.env.render()
    
    def close(self):
        if hasattr(self, "env"):
            self.env.close()
        if os.path.exists(self.modified_xml_path):
            os.remove(self.modified_xml_path)
