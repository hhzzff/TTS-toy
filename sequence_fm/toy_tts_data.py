from __future__ import annotations

import math
from dataclasses import dataclass

import torch


DEFAULT_TOKEN_NAMES = (
    "low",
    "rise",
    "mid",
    "fall",
    "bright",
    "dark",
    "wide",
    "high",
)


@dataclass(frozen=True)
class ToyTTSBatch:
    prompt_tokens: torch.Tensor
    prompt_mel: torch.Tensor
    target_tokens: torch.Tensor
    target_mel: torch.Tensor
    timbre: torch.Tensor


def token_names(vocab_size: int) -> list[str]:
    if vocab_size <= len(DEFAULT_TOKEN_NAMES):
        return list(DEFAULT_TOKEN_NAMES[:vocab_size])
    return [f"tok{i}" for i in range(vocab_size)]


def parse_tokens(text: str) -> list[int]:
    if not text.strip():
        raise ValueError("token text cannot be empty")
    return [int(item.strip()) for item in text.split(",") if item.strip()]


def build_token_batch(
    tokens: list[int],
    num_samples: int,
    expected_len: int,
    device: torch.device,
) -> torch.Tensor:
    if len(tokens) != expected_len:
        raise ValueError(f"Expected {expected_len} tokens, got {len(tokens)}")
    token_tensor = torch.tensor(tokens, dtype=torch.long, device=device).view(1, expected_len)
    return token_tensor.expand(num_samples, -1).contiguous()


def tokens_to_text(tokens: torch.Tensor | list[int], vocab_size: int) -> str:
    names = token_names(vocab_size)
    values = tokens.detach().cpu().tolist() if isinstance(tokens, torch.Tensor) else tokens
    return " ".join(names[int(token)] for token in values)


def sample_toy_tts_batch(
    batch_size: int,
    src_len: int,
    frames_per_token: int,
    vocab_size: int = 8,
    n_mels: int = 32,
    prompt_len: int | None = None,
    device: torch.device | str | None = None,
    prompt_tokens: torch.Tensor | None = None,
    target_tokens: torch.Tensor | None = None,
    timbre: torch.Tensor | None = None,
) -> ToyTTSBatch:
    """Create a prompt-conditioned toy TTS batch.

    The target token determines the high-energy main band. A per-sample timbre
    latent controls low-energy formant offsets, harmonic strengths, width,
    brightness, and vibrato. Prompt tokens and prompt mel expose that timbre, so
    the model must infer speaker-like style from the prompt and transfer it to
    the target tokens.
    """

    device = torch.device(device) if device is not None else torch.device("cpu")
    prompt_len = src_len if prompt_len is None else prompt_len
    _validate_args(vocab_size, n_mels, src_len, prompt_len)

    if target_tokens is None:
        target_tokens = torch.randint(0, vocab_size, (batch_size, src_len), device=device)
    else:
        target_tokens = _normalize_tokens(target_tokens, src_len, vocab_size, device)
        batch_size = target_tokens.shape[0]

    if prompt_tokens is None:
        prompt_tokens = torch.randint(0, vocab_size, (batch_size, prompt_len), device=device)
    else:
        prompt_tokens = _normalize_tokens(prompt_tokens, prompt_len, vocab_size, device)
        batch_size = prompt_tokens.shape[0]

    if prompt_tokens.shape[0] != target_tokens.shape[0]:
        if prompt_tokens.shape[0] == 1:
            prompt_tokens = prompt_tokens.expand(target_tokens.shape[0], -1).contiguous()
            batch_size = target_tokens.shape[0]
        elif target_tokens.shape[0] == 1:
            target_tokens = target_tokens.expand(prompt_tokens.shape[0], -1).contiguous()
            batch_size = prompt_tokens.shape[0]
        else:
            raise ValueError("prompt_tokens and target_tokens batch sizes must match")

    if timbre is None:
        timbre = sample_timbre(batch_size, device)
    else:
        timbre = timbre.to(device=device, dtype=torch.float32)
        if timbre.ndim == 1:
            timbre = timbre.unsqueeze(0)
        if timbre.shape[0] == 1 and batch_size > 1:
            timbre = timbre.expand(batch_size, -1).contiguous()
        if timbre.shape != (batch_size, 6):
            raise ValueError(f"timbre must have shape [{batch_size}, 6], got {tuple(timbre.shape)}")

    prompt_mel = render_tokens_to_mel(
        src_tokens=prompt_tokens,
        frames_per_token=frames_per_token,
        vocab_size=vocab_size,
        n_mels=n_mels,
        timbre=timbre,
    )
    target_mel = render_tokens_to_mel(
        src_tokens=target_tokens,
        frames_per_token=frames_per_token,
        vocab_size=vocab_size,
        n_mels=n_mels,
        timbre=timbre,
    )
    return ToyTTSBatch(
        prompt_tokens=prompt_tokens,
        prompt_mel=prompt_mel,
        target_tokens=target_tokens,
        target_mel=target_mel,
        timbre=timbre,
    )


def sample_timbre(batch_size: int, device: torch.device | str) -> torch.Tensor:
    """Speaker-like latent: [brightness, width, harmonic, low_formant, vibrato, energy]."""

    device = torch.device(device)
    brightness = torch.empty(batch_size, 1, device=device).uniform_(-1.0, 1.0)
    width = torch.empty(batch_size, 1, device=device).uniform_(-0.8, 0.8)
    harmonic = torch.empty(batch_size, 1, device=device).uniform_(-1.0, 1.0)
    low_formant = torch.empty(batch_size, 1, device=device).uniform_(-1.0, 1.0)
    vibrato = torch.empty(batch_size, 1, device=device).uniform_(-1.0, 1.0)
    energy = torch.empty(batch_size, 1, device=device).uniform_(-0.7, 0.7)
    return torch.cat([brightness, width, harmonic, low_formant, vibrato, energy], dim=-1)


def render_tokens_to_mel(
    src_tokens: torch.Tensor,
    frames_per_token: int,
    vocab_size: int = 8,
    n_mels: int = 32,
    timbre: torch.Tensor | None = None,
) -> torch.Tensor:
    device = src_tokens.device
    batch_size, src_len = src_tokens.shape
    total_frames = src_len * frames_per_token
    target = torch.zeros(batch_size, total_frames, n_mels, device=device)

    if timbre is None:
        timbre = sample_timbre(batch_size, device)
    timbre = timbre.to(device=device, dtype=torch.float32)

    bins = torch.arange(n_mels, device=device).view(1, 1, n_mels).float()
    frame_u = torch.linspace(0.0, 1.0, frames_per_token, device=device).view(1, frames_per_token, 1)

    centers = _token_centers(src_tokens, vocab_size, n_mels)
    brightness = timbre[:, 0].view(batch_size, 1, 1)
    width_style = timbre[:, 1].view(batch_size, 1, 1)
    harmonic_style = timbre[:, 2].view(batch_size, 1, 1)
    low_formant_style = timbre[:, 3].view(batch_size, 1, 1)
    vibrato_style = timbre[:, 4].view(batch_size, 1, 1)
    energy_style = timbre[:, 5].view(batch_size, 1, 1)

    for index in range(src_len):
        token = src_tokens[:, index].float().view(batch_size, 1, 1)
        center = centers[:, index].view(batch_size, 1, 1)

        amp = (0.78 + 0.04 * token + 0.12 * energy_style).clamp(0.45, 1.15)
        width = (1.05 + 0.25 * width_style + 0.05 * token.remainder(3.0)).clamp(0.65, 1.75)
        phase = 1.37 * token + 2.11 * vibrato_style
        vibrato_depth = 0.12 + 0.28 * (vibrato_style + 1.0) * 0.5
        vibrato_rate = 1.0 + token.remainder(2.0) + 0.35 * brightness
        moving_center = center + vibrato_depth * torch.sin(2.0 * math.pi * vibrato_rate * frame_u + phase)

        envelope = 0.20 + 0.80 * torch.sin(math.pi * frame_u).clamp_min(0.0) ** 0.42
        main = torch.exp(-0.5 * ((bins - moving_center) / width) ** 2)

        # Token controls the main band. Timbre controls secondary weaker bands.
        high_offset = 4.0 + 1.4 * brightness + token.remainder(3.0)
        high_center = (moving_center + high_offset).clamp(max=float(n_mels - 1))
        high_strength = 0.14 + 0.20 * (harmonic_style + 1.0) * 0.5
        high_band = high_strength * torch.exp(-0.5 * ((bins - high_center) / (width * 1.45)) ** 2)

        low_offset = 3.0 + 2.5 * (low_formant_style + 1.0) * 0.5
        low_center = (moving_center - low_offset).clamp(min=0.0)
        low_strength = 0.10 + 0.18 * (1.0 - brightness).clamp(0.0, 2.0) * 0.5
        low_band = low_strength * torch.exp(-0.5 * ((bins - low_center) / (width * 1.65)) ** 2)

        tilt = 1.0 + 0.18 * brightness * (bins / max(float(n_mels - 1), 1.0) - 0.5)
        segment = amp * envelope * (main + high_band + low_band) * tilt
        segment = segment + 0.008 * (1.0 + energy_style) * torch.rand(
            batch_size, frames_per_token, n_mels, device=device
        )

        start = index * frames_per_token
        target[:, start : start + frames_per_token] = segment.clamp(0.0, 1.0)

    return target


def _normalize_tokens(
    tokens: torch.Tensor,
    expected_len: int,
    vocab_size: int,
    device: torch.device,
) -> torch.Tensor:
    tokens = tokens.to(device=device, dtype=torch.long)
    if tokens.ndim == 1:
        tokens = tokens.unsqueeze(0)
    if tokens.ndim != 2 or tokens.shape[1] != expected_len:
        raise ValueError(f"Expected token shape [B, {expected_len}], got {tuple(tokens.shape)}")
    if int(tokens.min().item()) < 0 or int(tokens.max().item()) >= vocab_size:
        raise ValueError(f"tokens must be in [0, {vocab_size - 1}]")
    return tokens


def _validate_args(vocab_size: int, n_mels: int, src_len: int, prompt_len: int) -> None:
    if vocab_size < 2:
        raise ValueError("vocab_size must be at least 2")
    if n_mels < 8:
        raise ValueError("n_mels must be at least 8")
    if src_len < 1:
        raise ValueError("src_len must be at least 1")
    if prompt_len < 1:
        raise ValueError("prompt_len must be at least 1")


def _token_centers(src_tokens: torch.Tensor, vocab_size: int, n_mels: int) -> torch.Tensor:
    min_bin = 2.0
    max_bin = float(n_mels - 5)
    scale = (max_bin - min_bin) / float(vocab_size - 1)
    return min_bin + src_tokens.float() * scale
