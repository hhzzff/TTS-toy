from __future__ import annotations

from dataclasses import dataclass

import torch

from sequence_fm.async_toy_tts_model import AsyncToyTTSVelocityTransformer


@dataclass(frozen=True)
class AsyncBatchView:
    x_full: torch.Tensor
    t_frame: torch.Tensor
    frame_tokens: torch.Tensor
    known_mask: torch.Tensor
    active_mask: torch.Tensor
    target_v: torch.Tensor
    loss_mask: torch.Tensor


def build_async_train_view(
    prompt_mel: torch.Tensor,
    target_mel: torch.Tensor,
    prompt_frame_tokens: torch.Tensor,
    target_frame_tokens: torch.Tensor,
    pad_token_id: int,
    active_ratio_min: float = 0.35,
    active_ratio_max: float = 1.0,
) -> AsyncBatchView:
    batch_size, window_frames, _ = target_mel.shape
    device = target_mel.device
    prompt_frames = prompt_mel.shape[1]
    x0 = torch.randn_like(target_mel)
    target_t = torch.rand(batch_size, window_frames, device=device)
    active_mask_target = build_random_active_mask(
        batch_size=batch_size,
        window_frames=window_frames,
        device=device,
        active_ratio_min=active_ratio_min,
        active_ratio_max=active_ratio_max,
    )
    xt = (1.0 - target_t[..., None]) * x0 + target_t[..., None] * target_mel
    xt = xt * active_mask_target[..., None]
    target_v = target_mel - x0
    target_tokens = torch.where(
        active_mask_target,
        target_frame_tokens,
        torch.full_like(target_frame_tokens, pad_token_id),
    )

    x_full = torch.cat([prompt_mel, xt], dim=1)
    t_frame = torch.cat([torch.ones(batch_size, prompt_frames, device=device), target_t], dim=1)
    frame_tokens = torch.cat([prompt_frame_tokens, target_tokens], dim=1)
    known_mask = torch.cat(
        [
            torch.ones(batch_size, prompt_frames, 1, device=device),
            torch.zeros(batch_size, window_frames, 1, device=device),
        ],
        dim=1,
    )
    active_mask = torch.cat(
        [
            torch.ones(batch_size, prompt_frames, 1, device=device),
            active_mask_target[..., None].float(),
        ],
        dim=1,
    )
    return AsyncBatchView(
        x_full=x_full,
        t_frame=t_frame,
        frame_tokens=frame_tokens,
        known_mask=known_mask,
        active_mask=active_mask,
        target_v=target_v,
        loss_mask=active_mask_target[..., None].float(),
    )


def build_random_active_mask(
    batch_size: int,
    window_frames: int,
    device: torch.device,
    active_ratio_min: float,
    active_ratio_max: float,
) -> torch.Tensor:
    if not 0.0 < active_ratio_min <= active_ratio_max <= 1.0:
        raise ValueError("active ratios must satisfy 0 < min <= max <= 1")
    ratios = torch.empty(batch_size, device=device).uniform_(active_ratio_min, active_ratio_max)
    masks = []
    for ratio in ratios.tolist():
        active_count = max(1, int(round(window_frames * ratio)))
        perm = torch.randperm(window_frames, device=device)
        mask = torch.zeros(window_frames, dtype=torch.bool, device=device)
        mask[perm[:active_count]] = True
        masks.append(mask)
    return torch.stack(masks, dim=0)


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    denom = mask.sum().clamp_min(1.0) * pred.shape[-1]
    return ((pred - target).pow(2) * mask).sum() / denom


def load_async_model_from_config(config: dict, device: torch.device) -> AsyncToyTTSVelocityTransformer:
    if config.get("model_type") != "async_streaming_toy_tts":
        raise ValueError(f"Checkpoint is not an async streaming toy TTS model: {config.get('model_type')!r}")
    model = AsyncToyTTSVelocityTransformer(
        vocab_size=config["vocab_size"],
        prompt_frames=config["prompt_target_len"],
        window_frames=config["target_len"],
        n_mels=config["n_mels"],
        hidden_dim=config["hidden_dim"],
        layers=config["layers"],
        heads=config["heads"],
        dropout=config.get("dropout", 0.0),
    ).to(device)
    return model
