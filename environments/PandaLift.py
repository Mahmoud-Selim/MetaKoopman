import gymnasium as gym
import numpy as np
import tempfile
from gymnasium.wrappers import TimeLimit
from xml.etree import ElementTree as ET
from gymnasium.spaces import Box
import robosuite as suite
from robosuite.wrappers import GymWrapper
from robosuite.environments.manipulation.lift import Lift
#from robosuite.utils.registry import register_env
suite.utils.log_utils.DefaultLogger(console_logging_level='WARN')

#@register_env("LiftDamping")
class LiftDamping(Lift):
    def __init__(self, damping_scale=1.0, **kwargs):
        self._damping_scale = damping_scale
        super().__init__(**kwargs)

    def edit_model_xml(self, xml_str: str):
        root = ET.fromstring(xml_str)
        for joint in root.iter("joint"):
            if "damping" in joint.attrib:
                damping_val = float(joint.attrib["damping"])
                joint.attrib["damping"] = str(damping_val * self._damping_scale)
        return ET.tostring(root, encoding="unicode")


class PandaLiftDampingEnv(gym.Env):
    def __init__(self, 
                 mode="meta-train",  # rl-train | meta-train | meta-test
                 damping_train_range=(0.75, 1.25),
                 damping_test_range=(0.6, 1.4),
                 damping_rl_range=(0.3, 2),
                 dynamic_damping=False,
                 observation_noise_std=0.001,
                 seed=42,
                 render_mode=None):

        assert mode in ["meta-train", "meta-test", "rl-train"]
        self.mode = mode
        self.dynamic_damping = dynamic_damping
        self.obs_noise_std = observation_noise_std

        self.train_range = damping_train_range
        self.test_range = damping_test_range
        self.rl_range = damping_rl_range

        self.damping_scale = 1.0
        self.render_mode = render_mode
        self.horizon = 1000
        self.seed = seed
        np.random.seed(self.seed)

        self._make_env(self.damping_scale)

        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space
        self.reset(np.random.randint(0, 1e7))

    def _sample_damping(self):
        if self.mode == "rl-train":
            return np.random.uniform(*self.rl_range)
        elif self.mode == "meta-train":
            return np.random.uniform(*self.train_range)
        elif self.mode == "meta-test":
            return np.random.uniform(*self.test_range)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def _make_env(self, damping_scale):
        if hasattr(self, "env"):
            self.env.close()

        robosuite_env = suite.make(
            env_name="LiftDamping",
            robots="Panda",
            damping_scale=damping_scale,
            has_renderer=(self.render_mode == "human"),
            has_offscreen_renderer=False,
            use_camera_obs=False,
            reward_shaping=True,
            use_object_obs=True,
            control_freq=10,
            horizon=self.horizon,
        )
        #print(robosuite_env.observation_spec())

        self.env = TimeLimit(GymWrapper(robosuite_env, flatten_obs=False,), max_episode_steps=self.horizon)
        self.damping_scale = damping_scale

    def reset(self, seed=None):
        self.damping_scale = self._sample_damping()
        self._make_env(self.damping_scale)

        obs, info = self.env.reset(seed=seed if seed is not None else np.random.randint(0, 1e7))
        obs = np.concatenate([obs["object-state"], obs["robot0_proprio-state"]])
        self.observation_space = Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs.shape[0],),  # +1 if you're prefixing with damping_scale
            dtype=np.float32
        )
        #print(obs, info)
        return np.concatenate([[self.damping_scale], self._apply_obs_noise(obs)]), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        obs = np.concatenate([obs["object-state"], obs["robot0_proprio-state"]])
        return np.concatenate([[self.damping_scale], self._apply_obs_noise(obs)]), reward, terminated, truncated, info

    def _apply_obs_noise(self, obs):
        if self.obs_noise_std > 0:
            noise = np.random.normal(0, self.obs_noise_std, size=obs.shape)
            return obs + noise
        return obs

    def set_damping(self, new_scale):
        if not self.dynamic_damping:
            raise RuntimeError("Dynamic damping is not enabled.")
        self.damping_scale = new_scale
        self._make_env(new_scale)

    def render(self):
        self.render_mode = "human"
        #return self.env.render()

    def close(self):
        if hasattr(self, "env"):
            self.env.close()
