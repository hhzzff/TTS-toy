from __future__ import annotations

import torch
from torch import nn

from sequence_fm.streaming_toy_tts_model import SinusoidalTimeEmbedding


class AsyncToyTTSVelocityTransformer(nn.Module):
    """Frame-time FM decoder with inactive target slots for async token arrival."""

    def __init__(
        self,
        vocab_size: int,
        prompt_frames: int,
        window_frames: int,
        n_mels: int = 32,
        hidden_dim: int = 128,
        layers: int = 4,
        heads: int = 4,
        dropout: float = 0.0,
        time_dim: int = 64,
    ):
        super().__init__()
        if hidden_dim % heads != 0:
            raise ValueError("hidden_dim must be divisible by heads")
        self.content_vocab_size = vocab_size
        self.pad_token_id = vocab_size
        self.vocab_size = vocab_size + 1
        self.prompt_frames = prompt_frames
        self.window_frames = window_frames
        self.full_len = prompt_frames + window_frames
        self.n_mels = n_mels
        self.hidden_dim = hidden_dim

        self.mel_proj = nn.Linear(n_mels, hidden_dim)
        self.token_embed = nn.Embedding(self.vocab_size, hidden_dim)
        self.known_embed = nn.Linear(1, hidden_dim)
        self.active_embed = nn.Linear(1, hidden_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, self.full_len, hidden_dim) * 0.02)
        self.segment_embed = nn.Parameter(torch.randn(1, 2, hidden_dim) * 0.02)
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, n_mels)

    def forward(
        self,
        x_full: torch.Tensor,
        t_frame: torch.Tensor,
        frame_tokens: torch.Tensor,
        known_mask: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        self._validate_inputs(x_full, t_frame, frame_tokens, known_mask, active_mask)
        batch_size, full_len, _ = x_full.shape
        segment_ids = torch.cat(
            [
                torch.zeros(self.prompt_frames, dtype=torch.long, device=x_full.device),
                torch.ones(self.window_frames, dtype=torch.long, device=x_full.device),
            ]
        )
        time_h = self.time_embed(t_frame.reshape(-1)).reshape(batch_size, full_len, self.hidden_dim)
        h = self.mel_proj(x_full)
        h = h + self.token_embed(frame_tokens)
        h = h + self.known_embed(known_mask.float())
        h = h + self.active_embed(active_mask.float())
        h = h + self.pos_embed
        h = h + self.segment_embed[:, segment_ids]
        h = h + time_h
        h = self.decoder(h)
        return self.output_proj(self.norm(h))

    def _validate_inputs(
        self,
        x_full: torch.Tensor,
        t_frame: torch.Tensor,
        frame_tokens: torch.Tensor,
        known_mask: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> None:
        batch_size = x_full.shape[0] if x_full.ndim > 0 else -1
        if x_full.ndim != 3:
            raise ValueError(f"x_full must have shape [B, L, M], got {tuple(x_full.shape)}")
        if x_full.shape[1:] != (self.full_len, self.n_mels):
            raise ValueError(f"Expected x_full shape [B, {self.full_len}, {self.n_mels}], got {tuple(x_full.shape)}")
        if t_frame.shape != (batch_size, self.full_len):
            raise ValueError(f"Expected t_frame shape [{batch_size}, {self.full_len}], got {tuple(t_frame.shape)}")
        if frame_tokens.shape != (batch_size, self.full_len):
            raise ValueError(
                f"Expected frame_tokens shape [{batch_size}, {self.full_len}], got {tuple(frame_tokens.shape)}"
            )
        if known_mask.shape != (batch_size, self.full_len, 1):
            raise ValueError(
                f"Expected known_mask shape [{batch_size}, {self.full_len}, 1], got {tuple(known_mask.shape)}"
            )
        if active_mask.shape != (batch_size, self.full_len, 1):
            raise ValueError(
                f"Expected active_mask shape [{batch_size}, {self.full_len}, 1], got {tuple(active_mask.shape)}"
            )


def tokens_to_frame_tokens(tokens: torch.Tensor, frames_per_token: int) -> torch.Tensor:
    return tokens.repeat_interleave(frames_per_token, dim=1)
