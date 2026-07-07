import numpy as np
import pandas as pd
from TD3.utils import *
import torch
import argparse
import os
import TD3.TD3
from environments.HalfCheetah import HalfCheetahSlopeEnv
from environments.Hopper import HopperGravityEnv
from environments.Walker import Walker2dFrictionEnv
from environments.Ant import AntJointFailureEnv
from gymnasium.envs.mujoco.half_cheetah_v5 import HalfCheetahEnv
from gymnasium.wrappers.common import  TimeLimit

class DynamicsDataCollector:
	def __init__(self, env, agent, history_size=16, prediction_horizon=64, random_chance = 0.05):
		
		self.env = env 

		self.agent = agent
		self.history_size = history_size  # 'q' the most recent observations
		self.prediction_horizon = prediction_horizon  # 'h' timesteps to predict in the future
		self.history_buffer = []  # Stores recent 'q' observations
		self.data = []  # Stores the dynamics data
		self.random_chance = random_chance
	
	def reset(self):
		state = self.env.reset(seed=0)[0]
		self.history_buffer = []  # Start history with the initial state
		return state
	
	def step(self, action):
		next_state, reward, terminated, truncated, info = self.env.step(action)
		done = terminated or truncated
		return next_state, reward, done, info
	
	def collect_dynamics_data(self, data_size=1e4):
		while len(self.data) < int(data_size): 
			state = self.env.reset()[0]
			done = False
			i = 0
			while not done:
				# Select action from TD3 agent
				if np.random.rand() < self.random_chance:  # Prevent RL leak.
					action = self.env.action_space.sample()
				else:
					action = self.agent.select_action(state)
				
				# Take action in the environment
				next_state, reward, done, _ = self.step(action)
				# Store dynamics information in the buffer
				self.history_buffer.append((state[1:], action, reward, next_state[1:]))
				
				# Keep the buffer size to the most recent 'history_size' + 'prediction_horizon'
				if len(self.history_buffer) > self.history_size + self.prediction_horizon:
					self.history_buffer.pop(0)
				
				# If we have enough data for both history and future steps
				if i%50 == 0 and len(self.history_buffer) == self.history_size + self.prediction_horizon:
					trajectory = np.concatenate([np.concatenate([obs[0], obs[1]]) for obs in self.history_buffer])
					self.data.append(trajectory)
				# Move to the next state
				state = next_state
				i += 1
			print("Episode length:", i)
			self.history_buffer = []
			i=0
			
		# Save the episode's data
		np.random.shuffle(self.data)
		self.data = self.data[:data_size] # data is in the shape of (#nr traj, (State, action) * trajectory length)
		self.data = np.array(self.data)
	
	def save_data(self, filename):
		# Save the dynamics data as a CSV for future training
		np.save(filename, self.data)

if __name__ == "__main__":
	
	parser = argparse.ArgumentParser()
	parser.add_argument("--policy", default="TD3")				     # Policy name (TD3, DDPG or OurDDPG)
	parser.add_argument("--env", default="HalfCheetah")		         # OpenAI gym environment name
	parser.add_argument("--seed", default=0, type=int)			     # Sets Gym, PyTorch and Numpy seeds
	parser.add_argument("--start_timesteps", default=25e3, type=int) # Time steps initial random policy is used
	parser.add_argument("--eval_freq", default=5e3, type=int)	     # How often (time steps) we evaluate
	parser.add_argument("--max_timesteps", default=1e6, type=int)    # Max time steps to run environment
	parser.add_argument("--expl_noise", default=0.1, type=float)	 # Std of Gaussian exploration noise
	parser.add_argument("--batch_size", default=256, type=int)	     # Batch size for both actor and critic
	parser.add_argument("--discount", default=0.99, type=float)	     # Discount factor
	parser.add_argument("--tau", default=0.005, type=float)		     # Target network update rate
	parser.add_argument("--policy_noise", default=0.2)			     # Noise added to target policy during critic update
	parser.add_argument("--noise_clip", default=0.5)	             # Range to clip target policy noise
	parser.add_argument("--policy_freq", default=2, type=int)	     # Frequency of delayed policy updates
	parser.add_argument("--load_model", default="default")		     # Model load file name, "" doesn't load, "default" uses file_name
	parser.add_argument("--dataset_type", required=True, help="train or test data")        	 # train or test data
	parser.add_argument("--dataset-size", required=True, type=int)
	parser.add_argument("--device", required=True)
	args = parser.parse_args()

	file_name = f"{args.policy}_{args.env}_0"
	print("---------------------------------------")
	print(f"Policy: {args.policy}, Env: {args.env}, Seed: {args.seed}")
	print("---------------------------------------")

	if not os.path.exists("./data/datasets"):
		os.makedirs("./data/datasets")

	if(args.dataset_type == "train"):
		datasetType = "meta-train"
	elif(args.dataset_type == "test"):
		datasetType = "meta-test"
	else:
		raise Exception("Dataset Type should either be train or test")
	
	if(args.env == "HalfCheetahSlope"):
		env = HalfCheetahSlopeEnv(mode=datasetType, seed=args.seed)
	elif(args.env == "HalfCheetahStationary"):
		env = TimeLimit(HalfCheetahEnv(), 1000)
		env.reset(seed=args.seed)
	elif(args.env == "Hopper"):
		env = HopperGravityEnv(mode=datasetType, seed=args.seed)
	elif(args.env == "Walker"):
		env = Walker2dFrictionEnv(mode=datasetType, seed=args.seed)
	elif(args.env == "Ant"):
		env = AntJointFailureEnv(mode=datasetType, seed=args.seed) 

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
		"device": args.device,
	}

	# Initialize policy
	# Target policy smoothing is scaled wrt the action scale
	kwargs["policy_noise"] = args.policy_noise * max_action
	kwargs["noise_clip"] = args.noise_clip * max_action
	kwargs["policy_freq"] = args.policy_freq
	policy = TD3.TD3.TD3Agent(**kwargs)
	
	#if args.load_model != "" or args.collect_data:
	policy_file = file_name if args.load_model == "default" else args.load_model
	policy.load(f"./TD3/models/{policy_file}")
	print("---------------------------------------")
	print("TD3 policy loaded successfully...")
	print("---------------------------------------")

	# Initialize the data collector
	collector = DynamicsDataCollector(env, policy, history_size=32, prediction_horizon=64)

	# Collect dynamics data from 100 episodes
	collector.collect_dynamics_data(data_size=args.dataset_size)

	dataset_dir = os.path.join("data/datasets", args.env)
	os.makedirs(dataset_dir, exist_ok=True)
	# Save the data 
	collector.save_data(os.path.join(dataset_dir, args.dataset_type+".npy"))
