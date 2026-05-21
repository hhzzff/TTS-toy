from __future__ import annotations

from dataclasses import dataclass

import torch

from sequence_fm.streaming_toy_tts_model import StreamingToyTTSVelocityTransformer


@dataclass(frozen=True)
class StreamingBatchView:
    x_full: torch.Tensor
    t_frame: torch.Tensor
    frame_tokens: torch.Tensor
    known_mask: torch.Tensor
    target_v: torch.Tensor
    target_t: torch.Tensor


def build_staggered_target_t(
    batch_size: int,
    window_frames: int,
    stream_stride: int,
    device: torch.device,
    random_offset: bool = True,
) -> torch.Tensor:
    if stream_stride < 1:
        raise ValueError("stream_stride must be positive")
    if window_frames % stream_stride != 0:
        raise ValueError("window_frames must be divisible by stream_stride")

    denoise_steps = window_frames // stream_stride
    slot_ids = torch.arange(window_frames, device=device)
    age = denoise_steps - 1 - torch.div(slot_ids, stream_stride, rounding_mode="floor")
    base = age.float() / float(denoise_steps)
    t = base.view(1, window_frames).expand(batch_size, -1).contiguous()
    if random_offset:
        offset = torch.randint(0, denoise_steps, (batch_size, 1), device=device).float()
        t = (t + offset / float(denoise_steps)).clamp(0.0, 1.0)
    return t


def build_uniform_target_t(batch_size: int, window_frames: int, device: torch.device) -> torch.Tensor:
    t = torch.rand(batch_size, 1, device=device)
    return t.expand(batch_size, window_frames).contiguous()


def build_mixed_target_t(
    batch_size: int,
    window_frames: int,
    stream_stride: int,
    staggered_ratio: float,
    device: torch.device,
) -> torch.Tensor:
    if not 0.0 <= staggered_ratio <= 1.0:
        raise ValueError("staggered_ratio must be in [0, 1]")
    staggered = build_staggered_target_t(batch_size, window_frames, stream_stride, device, random_offset=True)
    uniform = build_uniform_target_t(batch_size, window_frames, device)
    use_staggered = torch.rand(batch_size, 1, device=device) < staggered_ratio
    return torch.where(use_staggered, staggered, uniform)


def build_streaming_train_view(
    prompt_mel: torch.Tensor,
    target_mel: torch.Tensor,
    prompt_frame_tokens: torch.Tensor,
    target_frame_tokens: torch.Tensor,
    stream_stride: int,
    staggered_ratio: float,
) -> StreamingBatchView:
    batch_size, window_frames, _ = target_mel.shape
    device = target_mel.device
    x0 = torch.randn_like(target_mel)
    target_t = build_mixed_target_t(
        batch_size=batch_size,
        window_frames=window_frames,
        stream_stride=stream_stride,
        staggered_ratio=staggered_ratio,
        device=device,
    )
    xt = (1.0 - target_t[..., None]) * x0 + target_t[..., None] * target_mel
    target_v = target_mel - x0
    x_full = torch.cat([prompt_mel, xt], dim=1)
    t_frame = torch.cat([torch.ones(batch_size, prompt_mel.shape[1], device=device), target_t], dim=1)
    frame_tokens = torch.cat([prompt_frame_tokens, target_frame_tokens], dim=1)
    known_mask = torch.cat(
        [
            torch.ones(batch_size, prompt_mel.shape[1], 1, device=device),
            torch.zeros(batch_size, window_frames, 1, device=device),
        ],
        dim=1,
    )
    return StreamingBatchView(
        x_full=x_full,
        t_frame=t_frame,
        frame_tokens=frame_tokens,
        known_mask=known_mask,
        target_v=target_v,
        target_t=target_t,
    )


def build_known_mask(batch_size: int, prompt_frames: int, window_frames: int, device: torch.device) -> torch.Tensor:
    return torch.cat(
        [
            torch.ones(batch_size, prompt_frames, 1, device=device),
            torch.zeros(batch_size, window_frames, 1, device=device),
        ],
        dim=1,
    )


def fixed_streaming_target_t(
    batch_size: int,
    window_frames: int,
    stream_stride: int,
    device: torch.device,
) -> torch.Tensor:
    return build_staggered_target_t(
        batch_size=batch_size,
        window_frames=window_frames,
        stream_stride=stream_stride,
        device=device,
        random_offset=False,
    )


def load_streaming_model_from_config(config: dict, device: torch.device) -> StreamingToyTTSVelocityTransformer:
    if config.get("model_type") != "streaming_staggered_toy_tts":
        raise ValueError(
            "Checkpoint is not a streaming staggered toy TTS model. "
            f"model_type={config.get('model_type')!r}"
        )
    model = StreamingToyTTSVelocityTransformer(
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
