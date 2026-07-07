"""Neural network modules: the Transformer embedding model and the meta-Koopman
dynamics model that wraps it with an MNIW prior over the (latent) Koopman operator.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.nn import functional as F

from .distributions import MNIWPrior


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.05, max_len: int = 48):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(1)  # (max_len, 1, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (seq_len, batch_size, d_model)"""
        x = x + self.pe[: x.size(0)]
        return self.dropout(x)


class TransformerDynamicsModel(nn.Module):
    """Encoder-decoder Transformer that embeds a (state, action) history into a latent
    trajectory and embeds a sequence of future actions, using a causal sliding-window
    mask on the decoder.
    """

    def __init__(
        self,
        enc_input_dim: int,
        dec_input_dim: int,
        dec_output_dim: int,
        hidden_dim: int,
        num_heads: int,
        num_encoder_layers: int,
        num_decoder_layers: int,
        window_size: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.window_size = window_size

        self.enc_input_embedding = nn.Linear(enc_input_dim, hidden_dim)
        self.dec_input_embedding = nn.Linear(dec_input_dim, hidden_dim)
        self.start_token = nn.Parameter(torch.randn(1, 1, hidden_dim))

        self.pos_encoder = PositionalEncoding(hidden_dim, dropout)
        self.pos_decoder = PositionalEncoding(hidden_dim, dropout)

        self.transformer = nn.Transformer(
            d_model=hidden_dim,
            nhead=num_heads,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=160,
            dropout=dropout,
        )
        self.output_layer = nn.Linear(hidden_dim, dec_output_dim)

    def generate_causal_sliding_window_mask(self, size: int, window_size: int) -> torch.Tensor:
        """(size, size) mask: causal, and additionally restricted to a trailing window."""
        mask = torch.full((size, size), float("-inf"))
        for i in range(size):
            start = max(0, i - window_size)
            mask[i, start : i + 1] = 0
        return mask

    def forward(self, enc_src_seq: torch.Tensor, dec_src_seq: torch.Tensor):
        """
        enc_src_seq: (batch_size, enc_seq_len, enc_input_dim)
        dec_src_seq: (batch_size, dec_seq_len, dec_input_dim)
        """
        batch_size, _, _ = enc_src_seq.size()

        enc_src_seq = self.enc_input_embedding(enc_src_seq)
        dec_src_seq = self.dec_input_embedding(dec_src_seq)

        start_token = self.start_token.expand(batch_size, -1, -1)
        dec_src_seq = torch.cat([start_token, dec_src_seq], dim=1)
        dec_src_seq_len = dec_src_seq.shape[1]

        # nn.Transformer expects (seq_len, batch_size, hidden_dim)
        enc_src_seq = enc_src_seq.permute(1, 0, 2)
        dec_src_seq = dec_src_seq.permute(1, 0, 2)

        enc_src_seq = self.pos_encoder(enc_src_seq)
        dec_src_seq = self.pos_decoder(dec_src_seq)

        causal_window_mask = self.generate_causal_sliding_window_mask(
            dec_src_seq_len, self.window_size
        ).to(enc_src_seq.device)

        memory = self.transformer.encoder(enc_src_seq)
        decoded = self.transformer.decoder(dec_src_seq, memory, tgt_mask=causal_window_mask)

        decoded = decoded[1:].permute(1, 0, 2)  # drop the start token
        output = self.output_layer(decoded)

        return memory.permute(1, 0, 2), output


class MetaKoopmanDynamicsModel(nn.Module):
    """Meta-learning version of BLAST.

    - Every trajectory is treated as an independent task.
    - A single matrix-normal / inverse-Wishart (MNIW) prior over the Koopman operator is
      learned across tasks. At run time, each trajectory updates that prior in closed
      form to obtain a task-specific posterior K | D.
    - The system is then rolled forward analytically in latent space, propagating both
      the mean and the covariance, and mapped back to observed space via a deterministic
      observation matrix C.

    Shapes: T = #tasks (trajectories in the batch), H = history length (support set),
    P = prediction horizon (query set).
        past_states    - (T, H, state_dim)
        past_actions   - (T, H, action_dim)
        future_actions - (T, P, action_dim)
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        state_embedding_dim: int,
        action_embedding_dim: int,
        hidden_dim: int,
        num_heads: int,
        num_encoder_layers: int,
        num_decoder_layers: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.state_embedding_dim = state_embedding_dim
        self.action_embedding_dim = action_embedding_dim
        self.latent_total_dim = state_embedding_dim + action_embedding_dim

        self.embedding_transformer = TransformerDynamicsModel(
            enc_input_dim=state_dim + action_dim,
            dec_input_dim=action_dim,
            dec_output_dim=action_embedding_dim,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dropout=dropout,
        )
        # Only needed if hidden_dim != latent_total_dim; identity in the common case.
        self.enc_proj = (
            nn.Linear(hidden_dim, self.latent_total_dim)
            if hidden_dim != self.latent_total_dim
            else nn.Identity()
        )

        self.koopman_prior = MNIWPrior(
            d_in=self.latent_total_dim,  # x_t = [z_t, u_emb_t]
            d_out=self.state_embedding_dim,  # y_{t+1} = z_{t+1}
        )

        self.observation_matrix = nn.Linear(self.state_embedding_dim, state_dim, bias=False)

    @staticmethod
    def _split_latent(z: torch.Tensor, state_embed_dim: int):
        """Split latent into (state_emb, action_emb) parts."""
        return z[..., :state_embed_dim], z[..., state_embed_dim:]

    def forward(
        self,
        past_states: torch.Tensor,  # (T, H, state_dim)
        past_actions: torch.Tensor,  # (T, H, action_dim)
        future_actions: torch.Tensor,  # (T, P, action_dim)
        *,
        update_prior: bool = True,
    ):
        """Returns (pred_mean_obs, pred_cov_obs, y_tp1_state, y_hat_state):
            pred_mean_obs - (T, P, state_dim) predicted future states
            pred_cov_obs  - (T, P, state_dim, state_dim) predictive covariance
            y_tp1_state   - (T, H-1, state_embedding_dim) target one-step-ahead latents
            y_hat_state   - (T, H-1, state_embedding_dim) one-step-ahead latents implied
                            by the fitted posterior mean K, i.e. K @ x_t (a fit diagnostic;
                            not currently used in the training loss).
        """
        T, H, _ = past_states.shape
        P = future_actions.shape[1]

        # === 1) Embed the (state, action) history and the future action query ===
        enc_inp = torch.cat([past_states, past_actions], dim=-1)
        hist_emb_raw, fut_act_emb = self.embedding_transformer(enc_inp, future_actions)
        hist_emb = self.enc_proj(hist_emb_raw)

        # Support pairs (x_t, y_{t+1}) for the Koopman posterior update.
        x_t = hist_emb[:, :-1, :]  # (T, H-1, d_in)
        y_tp1_state, _ = self._split_latent(hist_emb[:, 1:, :], self.state_embedding_dim)

        # === 2) Task-specific posterior over the Koopman operator ===
        if update_prior:
            post_M, post_V, post_nu, post_Psi = self.koopman_prior.posterior(x_t, y_tp1_state)
        else:
            # Broadcast the shared (unconditioned) prior across tasks.
            post_M = self.koopman_prior.M.unsqueeze(0).expand(T, -1, -1)
            post_V = self.koopman_prior.V.unsqueeze(0).expand(T, -1, -1)
            post_nu = self.koopman_prior.nu.repeat(T)
            post_Psi = self.koopman_prior.Psi.unsqueeze(0).expand(T, -1, -1)

        y_hat_state = torch.einsum("tdi,thi->thd", post_M, x_t)

        # === 3) Roll out P future steps, propagating mean and covariance ===
        state_emb_last, _ = self._split_latent(hist_emb[:, -1, :], self.state_embedding_dim)
        Pz_last = torch.zeros(
            T, self.state_embedding_dim, self.state_embedding_dim,
            device=past_states.device, dtype=past_states.dtype,
        )
        M_z = post_M[..., : self.state_embedding_dim]  # (T, state_emb, state_emb)

        preds_mean_state, preds_cov_state = [], []
        for step in range(P):
            u_emb = fut_act_emb[:, step, :]
            x_mean = torch.cat([state_emb_last, u_emb], dim=-1)  # (T, d_in)

            # Input covariance is block-diagonal: uncertain state part, exact action part.
            x_cov = torch.zeros(
                T, self.latent_total_dim, self.latent_total_dim,
                device=past_states.device, dtype=past_states.dtype,
            )
            x_cov[:, : self.state_embedding_dim, : self.state_embedding_dim] = Pz_last

            mu, Sigma_param = self.koopman_prior.posterior_predictive(
                x_mean, post_M, post_V, post_nu, post_Psi, x_cov=x_cov
            )

            # Add the linearly-propagated state uncertainty: M_z @ Pz_last @ M_z^T.
            Sigma_dyn = M_z @ Pz_last @ M_z.transpose(-2, -1)
            Pz_next = Sigma_param + Sigma_dyn
            Pz_next = 0.5 * (Pz_next + Pz_next.transpose(-2, -1))  # enforce symmetry

            preds_mean_state.append(mu)
            preds_cov_state.append(Pz_next)
            state_emb_last, Pz_last = mu, Pz_next

        preds_mean_state = torch.stack(preds_mean_state, dim=1)  # (T, P, state_emb)
        preds_cov_state = torch.stack(preds_cov_state, dim=1)  # (T, P, state_emb, state_emb)

        # Map latent mean/covariance to observed space: y = C z, Sigma_y = C Sigma_z C^T.
        pred_mean_obs = self.observation_matrix(preds_mean_state)
        C = self.observation_matrix.weight  # (state_dim, state_emb)
        pred_cov_obs = torch.matmul(C, torch.matmul(preds_cov_state, C.T))

        return pred_mean_obs, pred_cov_obs, y_tp1_state, y_hat_state
