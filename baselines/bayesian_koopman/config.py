"""Configuration objects for the Bayesian MetaKoopman trainer.

Defaults below reproduce the hyperparameters that were hard-coded in the original
``baselines/train_bayesiankoopman.py`` script's ``__main__`` block. A YAML file
(see ``configs/bayesian_koopman.yaml``) can override any of them, and CLI flags
take precedence over the YAML file.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, is_dataclass
from typing import Any

import yaml


@dataclass
class DataConfig:
    datasets_dir: str = "data/datasets"
    history_size: int = 16
    training_horizon: int = 32
    prediction_horizon: int = 32
    batch_size: int = 512


@dataclass
class ModelConfig:
    hidden_dim: int = 48
    state_embedding_dim: int = 128
    action_embedding_dim: int = 64
    num_heads: int = 8
    num_encoder_layers: int = 1
    num_decoder_layers: int = 1
    dropout: float = 0.0


@dataclass
class OptimConfig:
    learning_rate: float = 0.003
    weight_decay: float = 1e-4
    # StepLR step size in epochs; None reproduces the original `n_epochs // 3`.
    lr_step_size: int | None = None
    lr_gamma: float = 0.3
    grad_clip_norm: float = 1.0


@dataclass
class TrainConfig:
    n_epochs: int = 300
    print_every: int = 1
    checkpoint_every: int = 25
    # Uncertainty-correlation eval stops after this many dataloader batches.
    max_uncertainty_eval_batch_index: int = 100
    # eval_prior_update stops collecting per-sample losses after this many entries.
    max_prior_update_samples: int = 1_000_000


@dataclass
class ExperimentConfig:
    env: str
    exp_dir: str
    run_id: int
    seed: int = 10
    device: str = "cuda:3"
    model_name: str = "MetaKoopman"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _update_dataclass(instance: Any, updates: dict) -> None:
    """Recursively apply a nested dict of overrides onto a dataclass instance."""
    for key, value in updates.items():
        if not hasattr(instance, key):
            raise ValueError(f"Unknown config field: {key!r}")
        current = getattr(instance, key)
        if is_dataclass(current) and isinstance(value, dict):
            _update_dataclass(current, value)
        else:
            setattr(instance, key, value)


def load_config(
    config_path: str | None,
    *,
    env: str,
    exp_dir: str,
    run_id: int,
    seed: int | None = None,
    device: str | None = None,
    datasets_dir: str | None = None,
) -> ExperimentConfig:
    """Build an ExperimentConfig from defaults, an optional YAML file, and CLI flags.

    Precedence (lowest to highest): dataclass defaults -> YAML file -> explicit CLI args.
    """
    config = ExperimentConfig(env=env, exp_dir=exp_dir, run_id=run_id)

    if config_path:
        with open(config_path, "r") as f:
            yaml_overrides = yaml.safe_load(f) or {}
        _update_dataclass(config, yaml_overrides)

    if seed is not None:
        config.seed = seed
    if device is not None:
        config.device = device
    if datasets_dir is not None:
        config.data.datasets_dir = datasets_dir

    return config


def config_to_dict(config: ExperimentConfig) -> dict:
    return dataclasses.asdict(config)
