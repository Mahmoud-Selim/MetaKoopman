"""Training and evaluation loops."""
from __future__ import annotations

import logging
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import StepLR
from torch.utils.tensorboard import SummaryWriter

from .config import ExperimentConfig
from .distributions import gaussian_nll
from .metrics import uncertainty_error_correlation
from .utils import time_since


def train_epoch(dataloader, training_horizon, model, optimizer, device, grad_clip_norm: float = 1.0) -> float:
    model.train()
    total_loss = 0.0

    for data in dataloader:
        past_states, past_actions, future_states, future_actions = data
        past_states = torch.squeeze(past_states).to(device)
        past_actions = past_actions.to(device)
        future_states = future_states[:, :training_horizon, :].to(device)
        future_actions = future_actions.to(device)[:, :training_horizon, :]

        optimizer.zero_grad()
        pred_mu, pred_Sigma, _, _ = model(past_states, past_actions, future_actions)
        loss = gaussian_nll(future_states, pred_mu, pred_Sigma)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
        optimizer.step()

        total_loss += loss.item()

    return total_loss


def eval_epoch(dataloader, training_horizon, model, criterion, device):
    model.eval()
    total_mse_loss = 0.0
    total_nll_loss = 0.0

    with torch.no_grad():
        for data in dataloader:
            past_states, past_actions, future_states, future_actions = data
            past_states = past_states.to(device)
            past_actions = past_actions.to(device)
            future_states = future_states.to(device)
            future_actions = future_actions.to(device)[:, :training_horizon, :]

            pred_future_states, pred_future_states_sigma, _, _ = model(
                past_states, past_actions, future_actions
            )

            total_mse_loss += criterion(
                pred_future_states, future_states[:, :training_horizon, :]
            ).item()
            total_nll_loss += gaussian_nll(
                future_states, pred_future_states, pred_future_states_sigma
            ).item()

    return total_mse_loss, total_nll_loss


def eval_prior_update(dataloader, training_horizon, model, criterion, device, output_dir, max_samples: int):
    """Compare per-sample loss with vs. without the closed-form Koopman posterior
    update, saving both distributions to disk for later analysis.
    """
    model.eval()
    samples_wo_update = []
    samples_w_update = []

    with torch.no_grad():
        for data in dataloader:
            past_states, past_actions, future_states, future_actions = data
            past_states = past_states.to(device)
            past_actions = past_actions.to(device)
            future_states = future_states.to(device)
            future_actions = future_actions.to(device)[:, :training_horizon, :]

            pred_wo_update, _, _, _ = model(
                past_states, past_actions, future_actions, update_prior=False
            )
            pred_w_update, _, _, _ = model(past_states, past_actions, future_actions)

            target = future_states[:, :training_horizon, :]
            loss_wo_update = criterion(pred_wo_update, target)
            loss_w_update = criterion(pred_w_update, target)

            samples_wo_update.extend(loss_wo_update.cpu().numpy().flatten().tolist())
            samples_w_update.extend(loss_w_update.cpu().numpy().flatten().tolist())

            if len(samples_wo_update) > max_samples:
                break

    np.save(os.path.join(output_dir, "without_update.npy"), np.array(samples_wo_update))
    np.save(os.path.join(output_dir, "with_update.npy"), np.array(samples_w_update))


def eval_model_uncertainty(model, dataloader, device, training_horizon, logger, max_batch_index: int = 100) -> float:
    """Correlation between predicted (Mahalanobis) and actual (Euclidean) error, over
    up to `max_batch_index + 1` batches of the dataloader.
    """
    model.eval()
    means, covs, true_values = [], [], []

    with torch.no_grad():
        for i, data in enumerate(dataloader):
            if i > max_batch_index:
                break
            past_states, past_actions, future_states, future_actions = data
            past_states = past_states.to(device)
            past_actions = past_actions.to(device)
            future_states = future_states.to(device)[:, :training_horizon, :]
            future_actions = future_actions.to(device)[:, :training_horizon, :]

            pred_mu, pred_Sigma, _, _ = model(past_states, past_actions, future_actions)
            means.extend(pred_mu.cpu().numpy())
            covs.extend(pred_Sigma.cpu().numpy())
            true_values.extend(future_states.cpu().numpy())

    d = means[0].shape[-1]
    means = np.array(means).reshape((-1, d))[:1_000_000]
    covs = np.array(covs).reshape((-1, d, d))[:1_000_000]
    true_values = np.array(true_values).reshape((-1, d))[:1_000_000]

    correlation = uncertainty_error_correlation(means, covs, true_values)
    logger.info("Correlation %s", correlation)
    return correlation


def train(
    train_dataloader,
    val_dataloader,
    model: nn.Module,
    config: ExperimentConfig,
    checkpoints_path: str,
    device: str,
    logger: logging.Logger,
    writer: SummaryWriter,
) -> None:
    checkpoints_dir = os.path.join(checkpoints_path, "Checkpoints")
    os.makedirs(checkpoints_dir, exist_ok=True)

    training_horizon = config.data.training_horizon
    n_epochs = config.train.n_epochs
    print_every = config.train.print_every

    start = time.time()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.optim.learning_rate, weight_decay=config.optim.weight_decay
    )
    lr_step_size = config.optim.lr_step_size or max(1, n_epochs // 3)
    scheduler = StepLR(optimizer, step_size=lr_step_size, gamma=config.optim.lr_gamma)
    criterion = nn.MSELoss()

    train_print_loss_total = 0.0
    val_print_loss_total = 0.0
    val_print_nll_total = 0.0

    for epoch in range(1, n_epochs + 1):
        train_loss = train_epoch(
            train_dataloader, training_horizon, model, optimizer, device,
            grad_clip_norm=config.optim.grad_clip_norm,
        )
        val_loss, val_nll = eval_epoch(val_dataloader, training_horizon, model, criterion, device)

        train_print_loss_total += train_loss
        val_print_loss_total += val_loss
        val_print_nll_total += val_nll

        writer.add_scalar("Params/lr", scheduler.get_last_lr()[0], epoch)
        writer.add_scalar("Loss/train", train_loss / len(train_dataloader), epoch)
        writer.add_scalar("Loss/Valid", val_loss / len(val_dataloader), epoch)

        if epoch % print_every == 0:
            train_avg = train_print_loss_total / (print_every * len(train_dataloader))
            val_avg = val_print_loss_total / (print_every * len(val_dataloader))
            val_nll_avg = val_print_nll_total / (print_every * len(val_dataloader))
            train_print_loss_total = val_print_loss_total = val_print_nll_total = 0.0

            logger.info(
                "%s (%d %d%%) %.4f %.4f %.4f",
                time_since(start, epoch / n_epochs),
                epoch, epoch / n_epochs * 100, train_avg, val_avg, val_nll_avg,
            )
            eval_model_uncertainty(
                model, val_dataloader, device, training_horizon, logger,
                max_batch_index=config.train.max_uncertainty_eval_batch_index,
            )

        if epoch % config.train.checkpoint_every == 0:
            torch.save(model.state_dict(), os.path.join(checkpoints_dir, f"model{epoch}.pt"))

        scheduler.step()

    eval_prior_update(
        val_dataloader, training_horizon, model, nn.MSELoss(reduction="none"), device,
        checkpoints_path, max_samples=config.train.max_prior_update_samples,
    )

    writer.flush()
    writer.close()
