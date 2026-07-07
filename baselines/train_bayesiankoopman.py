"""Entrypoint for training the Bayesian MetaKoopman model (MNIW prior + Transformer
encoder). This is a cleaned-up, config-driven replacement for the original
prototype in `train_bayesiankoopman.py`; the training recipe and numerics are
unchanged. See `configs/bayesian_koopman.yaml` for the default hyperparameters.
"""
import argparse
import os

from torch.utils.tensorboard import SummaryWriter

from baselines.bayesian_koopman.config import load_config
from baselines.bayesian_koopman.data import get_dataloaders
from baselines.bayesian_koopman.engine import train
from baselines.bayesian_koopman.modules import MetaKoopmanDynamicsModel
from baselines.bayesian_koopman.utils import build_logger, make_env, set_seed, state_dim_for_env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Bayesian MetaKoopman.")
    parser.add_argument("-e", "--env", required=True, help="Environment name.")
    parser.add_argument("-x", "--exp-dir", required=True, help="Experiments directory.")
    parser.add_argument("-i", "--run_id", type=int, required=True, help="Run ID.")
    parser.add_argument("-d", "--datasets_dir", default=None, help="Dataset directory.")
    parser.add_argument("-c", "--config", default=None, help="Optional YAML config overrides.")
    parser.add_argument("--seed", type=int, default=None, help="Torch/Numpy random seed.")
    parser.add_argument("--device", default=None, help="Torch device, e.g. cuda:0.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(
        args.config,
        env=args.env,
        exp_dir=args.exp_dir,
        run_id=args.run_id,
        seed=args.seed,
        device=args.device,
        datasets_dir=args.datasets_dir,
    )

    set_seed(config.seed)

    base_dir = os.path.join(config.exp_dir, config.env, config.model_name)
    logs_dir = os.path.join(base_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    logger = build_logger(os.path.join(logs_dir, f"run_{config.run_id}.log"))

    tb_dir = os.path.join(base_dir, "Tensorboard", f"run{config.run_id}")
    os.makedirs(tb_dir, exist_ok=True)
    writer = SummaryWriter(tb_dir)

    env = make_env(config.env, config.seed)
    state_dim = state_dim_for_env(config.env, env)
    action_dim = env.action_space.shape[0]

    model = MetaKoopmanDynamicsModel(
        state_dim=state_dim,
        action_dim=action_dim,
        state_embedding_dim=config.model.state_embedding_dim,
        action_embedding_dim=config.model.action_embedding_dim,
        hidden_dim=config.model.hidden_dim,
        num_heads=config.model.num_heads,
        num_encoder_layers=config.model.num_encoder_layers,
        num_decoder_layers=config.model.num_decoder_layers,
        dropout=config.model.dropout,
    ).to(config.device)

    logger.info("-" * 20)
    logger.info(model)
    logger.info(
        "Number of parameters (embedding transformer): %d",
        sum(p.numel() for p in model.embedding_transformer.parameters()),
    )
    logger.info("-" * 20)

    dataset_dir = os.path.join(config.data.datasets_dir, config.env)
    train_dataloader, val_dataloader = get_dataloaders(
        os.path.join(dataset_dir, "train.npy"),
        os.path.join(dataset_dir, "test.npy"),
        config.data.history_size,
        config.data.prediction_horizon,
        state_dim,
        action_dim,
        batch_size=config.data.batch_size,
    )

    train(
        train_dataloader,
        val_dataloader,
        model,
        config,
        checkpoints_path=base_dir,
        device=config.device,
        logger=logger,
        writer=writer,
    )


if __name__ == "__main__":
    main()
