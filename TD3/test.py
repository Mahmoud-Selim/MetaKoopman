#!/usr/bin/env python3
import argparse
import os
import sys
import glob
import numpy as np
import torch

import TD3.utils as utils
import TD3.TD3

from environments.HalfCheetah import HalfCheetahSlopeEnv
from environments.Hopper import HopperGravityEnv
from environments.Walker import Walker2dFrictionEnv
from environments.Ant import AntJointFailureEnv
from gymnasium.envs.mujoco.half_cheetah_v5 import HalfCheetahEnv
from environments.PandaLift import PandaLiftDampingEnv
from gymnasium.wrappers.common import TimeLimit

# -----------------------------
# Evaluation helper
# -----------------------------
def eval_policy(policy, eval_env, seed, eval_episodes=10):
    state, _ = eval_env.reset(seed=seed)
    avg_reward = 0.0

    for i in range(eval_episodes):
        done = False
        state, _ = eval_env.reset(seed=seed + i)
        
        while not done:
            action = policy.select_action(np.array(state))
            state, reward, terminated, truncated, _ = eval_env.step(action)
            done = terminated or truncated
            avg_reward += reward

    avg_reward /= eval_episodes

    print("---------------------------------------")
    print(f"Evaluation over {eval_episodes} episodes: {avg_reward:.3f}")
    print("---------------------------------------")
    return avg_reward

# -----------------------------
# Environment factory
# -----------------------------
def make_env(name: str, seed: int):
    if name == "HalfCheetahSlope":
        return HalfCheetahSlopeEnv(mode="rl-train", seed=seed, render_mode="human")
    elif name == "HalfCheetahStationary":
        env = TimeLimit(HalfCheetahEnv(), 1000)
        env.reset(seed=seed)
        return env
    elif name == "Hopper":
        return HopperGravityEnv(mode="rl-train", seed=seed, render_mode="human")
    elif name == "Walker":
        return Walker2dFrictionEnv(mode="rl-train", seed=seed)
    elif name == "Ant":
        return AntJointFailureEnv(mode="rl-train", seed=seed, render_mode="human")
    elif name == "Panda":
        return PandaLiftDampingEnv(mode="rl-train", seed=seed)
    else:
        raise ValueError(f"Unknown environment: {name}")

# -----------------------------
# Policy init (matches training args)
# -----------------------------
def build_policy(env, discount, tau, policy_noise, noise_clip, policy_freq, device):
    # Set dims
    state_dim = env.observation_space.shape[0]
    # Account for dist. shift flag used in training code
    if not isinstance(env.unwrapped, HalfCheetahEnv):  # HalfCheetahStationary uses HalfCheetahEnv unwrapped
        # A bit safer: check by id string too
        try:
            if env.spec and "HalfCheetah" in env.spec.id and "v" in env.spec.id:
                pass
            else:
                state_dim += 1
        except Exception:
            state_dim += 1

    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])

    kwargs = {
        "state_dim": state_dim,
        "action_dim": action_dim,
        "max_action": max_action,
        "discount": discount,
        "tau": tau,
        "device": device,
    }
    # Target policy smoothing scaled to action scale
    kwargs["policy_noise"] = policy_noise * max_action
    kwargs["noise_clip"] = noise_clip * max_action
    kwargs["policy_freq"] = policy_freq

    return TD3.TD3.TD3Agent(**kwargs)

def main():
    parser = argparse.ArgumentParser(description="Evaluate saved TD3 models across environments.")
    parser.add_argument("--policy", default="TD3")
    parser.add_argument("--env", 
                        default="HalfCheetahSlope",
                        help="List of environments to evaluate.")
    parser.add_argument("--seed", type=int, default=0, help="Seeds to evaluate for each env.")
    parser.add_argument("--episodes", type=int, default=10, help="Eval episodes per (env, seed).")
    parser.add_argument("--timestep", type=float, default=2e6, help="Default timestep suffix to load model from.")
    parser.add_argument("--models_dir", default="./TD3/models", help="Directory where models are saved.")
    parser.add_argument("--device", default="cuda:0")
    # Training-time hyperparams that affect network shapes/targets; keep in sync with training
    parser.add_argument("--discount", default=0.99, type=float)
    parser.add_argument("--tau", default=0.005, type=float)
    parser.add_argument("--policy_noise", default=0.2, type=float)
    parser.add_argument("--noise_clip", default=0.5, type=float)
    parser.add_argument("--policy_freq", default=2, type=int)
    parser.add_argument("--filename_template", default=None,
                        help="Optional template with {policy},{env},{seed},{timestep}. Example: '{policy}_{env}_{seed}_{timestep}.pt'")
    args = parser.parse_args()

    os.makedirs("./TD3/results", exist_ok=True)

    results = []  # (env, seed, model_path, avg_reward)

    #for env_name in args.env:
    #for seed in args.seeds:
    print("=======================================")
    print(f"Env: {args.env} | Seed: {args.seed}")
    print("=======================================")
    env = make_env(args.env, args.seed)

    # Set seeds deterministically (matches your training setup)
    env.action_space.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Build policy and load weights
    policy = build_policy(
        env=env,
        discount=args.discount,
        tau=args.tau,
        policy_noise=args.policy_noise,
        noise_clip=args.noise_clip,
        policy_freq=args.policy_freq,
        device=args.device,
    )

    # Resolve model file
    model_path = f"TD3/models/{args.policy}_{args.env}_{args.seed}"

    print(f"Loading model: {model_path}")
    policy.load(model_path)

    # Evaluate
    avg_reward = eval_policy(policy, env, args.seed, eval_episodes=args.episodes)
    results.append((env, args.seed, model_path, float(avg_reward)))

    # Save a simple CSV summary for convenience
    out_csv = "./TD3/results/test_evaluations.csv"
    import csv
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["env", "seed", "model_path", "avg_reward"])
        for row in results:
            writer.writerow(row)

    print(f"\nSaved summary to: {out_csv}")
    # Also print a pretty table
    try:
        from tabulate import tabulate
        print(tabulate(results, headers=["env", "seed", "model_path", "avg_reward"]))
    except Exception:
        pass

if __name__ == "__main__":
    main()
