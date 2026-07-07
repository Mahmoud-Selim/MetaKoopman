"""Trajectory dataset and dataloader construction."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class TrajectoryDataset(Dataset):
    """Loads (state, action) trajectories from a .npy file and slices them into
    a history window (support set) and a prediction horizon (query set).

    The full array is preloaded onto ``device`` once at construction time so
    ``__getitem__`` is a pure indexing/reshape op with no host-device transfer.
    """

    def __init__(
        self,
        data_file: str,
        history_size: int,
        prediction_horizon: int,
        state_dim: int,
        action_dim: int,
        *,
        device: str = "cuda",
        preload_to_device: bool = True,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        np_data = np.load(data_file, allow_pickle=True)  # [N, T, state_dim + action_dim]
        self.history_size = int(history_size)
        self.prediction_horizon = int(prediction_horizon)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.dtype = dtype

        traj_len = self.history_size + self.prediction_horizon
        if traj_len > np_data.shape[-1]:
            raise ValueError(
                "History size + prediction horizon exceeds trajectory length in dataset."
            )

        self.device = torch.device(device) if preload_to_device else torch.device("cpu")
        self.data = torch.from_numpy(np_data).to(self.device, dtype=self.dtype)
        self._combo_dim = self.state_dim + self.action_dim

    def __getitem__(self, idx):
        traj = self.data[idx].view(-1, self._combo_dim)

        hs, ph, sd = self.history_size, self.prediction_horizon, self.state_dim
        past_states = traj[:hs, :sd]
        past_actions = traj[:hs, sd:]
        future_states = traj[hs : hs + ph, :sd]
        future_actions = traj[hs : hs + ph, sd:]

        return past_states, past_actions, future_states, future_actions

    def __len__(self):
        return self.data.shape[0]


def get_dataloaders(
    train_data_file: str,
    test_data_file: str,
    history_size: int,
    prediction_horizon: int,
    state_dim: int,
    action_dim: int,
    batch_size: int = 512,
):
    train_dataset = TrajectoryDataset(
        train_data_file, history_size, prediction_horizon, state_dim, action_dim
    )
    train_dataloader = DataLoader(train_dataset, shuffle=True, batch_size=batch_size)

    test_dataset = TrajectoryDataset(
        test_data_file, history_size, prediction_horizon, state_dim, action_dim
    )
    test_dataloader = DataLoader(test_dataset, shuffle=True, batch_size=batch_size)

    return train_dataloader, test_dataloader
