import numpy as np
import torch
import argparse
import os
import TD3.utils as utils
import TD3.TD3
from environments.HalfCheetah import HalfCheetahSlopeEnv
from environments.Hopper import HopperGravityEnv
from environments.Walker import Walker2dFrictionEnv
from environments.Ant import AntJointFailureEnv
from gymnasium.envs.mujoco.half_cheetah_v5 import HalfCheetahEnv
from environments.PandaLift import PandaLiftDampingEnv
from gymnasium.wrappers.common import  TimeLimit
import matplotlib.pyplot as plt 

# Runs policy for X episodes and returns average reward
# A fixed seed is used for the eval environment
def eval_policy(policy, eval_env, seed, eval_episodes=10):
	state, done = eval_env.reset(seed = seed)

	avg_reward = 0.
	for i in range(eval_episodes):
		done = False
		state, _ = eval_env.reset(seed=seed+i)
		while not done:
			action = policy.select_action(np.array(state))
			state, reward, terminated, truncated, info = eval_env.step(action)
			done = terminated or truncated
			avg_reward += reward

	avg_reward /= eval_episodes

	print("---------------------------------------")
	print(f"Evaluation over {eval_episodes} episodes: {avg_reward:.3f}")
	print("---------------------------------------")
	return avg_reward


if __name__ == "__main__":
	
	parser = argparse.ArgumentParser()
	parser.add_argument("--policy", default="TD3")                  # Policy name (TD3, DDPG or OurDDPG)
	parser.add_argument("--env", default="HalfCheetah")             # OpenAI gym environment name
	parser.add_argument("--seed", default=0, type=int)              # Sets Gym, PyTorch and Numpy seeds
	parser.add_argument("--start_timesteps", default=25e3, type=int)# Time steps initial random policy is used
	parser.add_argument("--eval_freq", default=5e3, type=int)       # How often (time steps) we evaluate
	parser.add_argument("--max_timesteps", default=2e6, type=int)   # Max time steps to run environment
	parser.add_argument("--expl_noise", default=0.1, type=float)    # Std of Gaussian exploration noise
	parser.add_argument("--batch_size", default=256, type=int)      # Batch size for both actor and critic
	parser.add_argument("--discount", default=0.99, type=float)     # Discount factor
	parser.add_argument("--tau", default=0.005, type=float)         # Target network update rate
	parser.add_argument("--policy_noise", default=0.2)              # Noise added to target policy during critic update
	parser.add_argument("--noise_clip", default=0.5)                # Range to clip target policy noise
	parser.add_argument("--policy_freq", default=2, type=int)       # Frequency of delayed policy updates
	parser.add_argument("--save_model", action="store_true")        # Save model and optimizer parameters
	parser.add_argument("--load_model", default="")                 # Model load file name, "" doesn't load, "default" uses file_name
	parser.add_argument("--device", default="cuda:0")
	args = parser.parse_args()

	file_name = f"{args.policy}_{args.env}_{args.seed}"
	print("---------------------------------------")
	print(f"Policy: {args.policy}, Env: {args.env}, Seed: {args.seed}")
	print("---------------------------------------")

	if not os.path.exists("./TD3/results"):
		os.makedirs("./TD3/results")

	if args.save_model and not os.path.exists("./TD3/models"):
		os.makedirs("./TD3/models")

	if(args.env == "HalfCheetahSlope"):
		env = HalfCheetahSlopeEnv(mode="rl-train", seed=args.seed)
	elif(args.env == "HalfCheetahStationary"):
		env = TimeLimit(HalfCheetahEnv(), 1000)
		env.reset(seed=args.seed)
	elif(args.env == "Hopper"):
		env = HopperGravityEnv(mode="rl-train", seed=args.seed)
	elif(args.env == "Walker"):
		env = Walker2dFrictionEnv(mode="rl-train", seed=args.seed)
	elif(args.env == "Ant"):
		env = AntJointFailureEnv(mode="rl-train", seed=args.seed) 
	elif(args.env == "Panda"):
		env = PandaLiftDampingEnv(mode="rl-train", seed=args.seed) 

	# Set seeds
	state, info = env.reset()
	env.action_space.seed(args.seed)
	torch.manual_seed(args.seed)
	np.random.seed(args.seed)
	
	state_dim = env.observation_space.shape[0] 
	if (not args.env == "HalfCheetahStationary"):
		# Account for dist. shift info.
		state_dim += 1

	action_dim = env.action_space.shape[0] 
	max_action = float(env.action_space.high[0])

	kwargs = {
		"state_dim": state_dim,
		"action_dim": action_dim,
		"max_action": max_action,
		"discount": args.discount,
		"tau": args.tau,
		"device":args.device,
	}

	# Initialize policy
	# Target policy smoothing is scaled wrt the action scale
	kwargs["policy_noise"] = args.policy_noise * max_action
	kwargs["noise_clip"] = args.noise_clip * max_action
	kwargs["policy_freq"] = args.policy_freq
	policy = TD3.TD3.TD3Agent(**kwargs)


	if args.load_model != "":
		policy_file = file_name if args.load_model == "default" else args.load_model
		policy.load(f"models/{policy_file}")

	replay_buffer = utils.ReplayBuffer(state_dim, action_dim, args.device)

	# Evaluate untrained policy
	evaluations = [eval_policy(policy, env, args.seed)]
	state = env.reset()[0]
	episode_reward = 0
	episode_timesteps = 0
	episode_num = 0

	for t in range(int(args.max_timesteps)):
		
		episode_timesteps += 1

		# Select action randomly or according to policy
		if t < args.start_timesteps:
			action = env.action_space.sample()
		else:
			
			action = (
				policy.select_action(np.array(state))
				+ np.random.normal(0, max_action * args.expl_noise * (1 - t/args.max_timesteps), size=action_dim)
			).clip(-max_action, max_action)

		# Perform action
		next_state, reward, terminated, truncated, info = env.step(action) 
		done = np.array(terminated or truncated)
		done_bool = terminated or truncated # float(done) if episode_timesteps < env._max_episode_steps else 0

		# Store data in replay buffer
		replay_buffer.add(state, action, next_state, reward, done_bool)

		state = next_state
		episode_reward += reward

		# Train agent after collecting sufficient data
		if t >= args.start_timesteps:
			policy.train(replay_buffer, args.batch_size)

		if done: 
			# +1 to account for 0 indexing. +0 on ep_timesteps since it will increment +1 even if done=True
			print(f"Total T: {t+1} Episode Num: {episode_num+1} Episode T: {episode_timesteps} Reward: {episode_reward:.3f}")
			# Reset environment
			state = env.reset()[0]
			episode_reward = 0
			episode_timesteps = 0
			episode_num += 1 

		# Evaluate episode
		if (t + 1) % args.eval_freq == 0:
			evaluations.append(eval_policy(policy, env, args.seed))
			state = env.reset()[0]
			np.save(f"./TD3/results/{file_name}", evaluations)
			if args.save_model: policy.save(f"./TD3/models/{file_name}")
