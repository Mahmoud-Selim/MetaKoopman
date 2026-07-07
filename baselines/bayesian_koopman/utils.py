"""Small, shared helpers: timing, seeding, logging, and environment construction."""
from __future__ import annotations

import logging
import math
import os
import time

import numpy as np
import torch
from gymnasium.envs.mujoco.half_cheetah_v5 import HalfCheetahEnv
from gymnasium.wrappers.common import TimeLimit

from environments.Ant import AntJointFailureEnv
from environments.HalfCheetah import HalfCheetahSlopeEnv
from environments.Hopper import HopperGravityEnv
from environments.Walker import Walker2dFrictionEnv


def as_minutes(seconds: float) -> str:
    m = math.floor(seconds / 60)
    s = seconds - m * 60
    return f"{m}m {s:.0f}s"


def time_since(since: float, percent: float) -> str:
    now = time.time()
    elapsed = now - since
    estimated_total = elapsed / percent
    remaining = estimated_total - elapsed
    return f"{as_minutes(elapsed)} (- {as_minutes(remaining)})"


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def build_logger(log_path: str) -> logging.Logger:
    log_format = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    logger = logging.getLogger("bayesian_koopman")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    file_handler = logging.FileHandler(log_path, mode="w")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(log_format)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(log_format)
    logger.addHandler(console_handler)

    return logger


def make_env(env_name: str, seed: int):
    """Construct the training environment by name, matching the original script's mapping."""
    if env_name == "HalfCheetahSlope":
        return HalfCheetahSlopeEnv(mode="rl-train", seed=seed)
    if env_name == "HalfCheetahStationary":
        env = TimeLimit(HalfCheetahEnv(), 1000)
        env.reset(seed=seed)
        return env
    if env_name == "Hopper":
        return HopperGravityEnv(mode="rl-train", seed=seed)
    if env_name == "Walker":
        return Walker2dFrictionEnv(mode="rl-train", seed=seed)
    if env_name == "Ant":
        return AntJointFailureEnv(mode="rl-train", seed=seed)
    if env_name == "Panda":
        from environments.PandaLift import PandaLiftDampingEnv

        return PandaLiftDampingEnv(mode="rl-train", seed=seed)
    raise ValueError(f"Unknown environment: {env_name!r}")


def state_dim_for_env(env_name: str, env) -> int:
    """Panda's observation includes 10 extra (non-state) entries the model doesn't consume."""
    state_dim = env.observation_space.shape[0]
    if env_name == "Panda":
        state_dim -= 10
    return state_dim
