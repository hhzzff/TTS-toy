from __future__ import annotations

import torch


def decode_tokens_from_mel(
    mel: torch.Tensor,
    src_len: int,
    frames_per_token: int,
    vocab_size: int,
) -> torch.Tensor:
    """Decode tokens by locating each segment's high-energy main band."""

    batch_size, _, n_mels = mel.shape
    centers = token_centers(vocab_size, n_mels, device=mel.device)
    decoded = torch.empty(batch_size, src_len, dtype=torch.long, device=mel.device)
    for index in range(src_len):
        segment = mel[:, index * frames_per_token : (index + 1) * frames_per_token]
        energy = segment.mean(dim=1)
        main_bin = energy.argmax(dim=-1).float()
        decoded[:, index] = torch.argmin((main_bin[:, None] - centers[None, :]).abs(), dim=-1)
    return decoded


def speaker_embedding_from_mel(
    mel: torch.Tensor,
    tokens: torch.Tensor,
    frames_per_token: int,
    vocab_size: int,
) -> torch.Tensor:
    """Handcrafted timbre embedding for this synthetic task."""

    batch_size, _, n_mels = mel.shape
    bins = torch.arange(n_mels, device=mel.device).float()
    token_center = token_centers(vocab_size, n_mels, device=mel.device)

    features = []
    for index in range(tokens.shape[1]):
        segment = mel[:, index * frames_per_token : (index + 1) * frames_per_token]
        energy = segment.clamp_min(0.0)
        frame_mass = energy.sum(dim=-1).clamp_min(1e-6)
        frame_center = (energy * bins.view(1, 1, -1)).sum(dim=-1) / frame_mass
        mean_spectrum = energy.mean(dim=1)
        mass = mean_spectrum.sum(dim=-1).clamp_min(1e-6)
        centroid = (mean_spectrum * bins.view(1, -1)).sum(dim=-1) / mass
        variance = (mean_spectrum * (bins.view(1, -1) - centroid[:, None]) ** 2).sum(dim=-1) / mass

        expected_center = token_center[tokens[:, index]]
        low_mask = bins.view(1, -1) < (expected_center[:, None] - 1.5)
        high_mask = bins.view(1, -1) > (expected_center[:, None] + 1.5)
        low_mass = (mean_spectrum * low_mask).sum(dim=-1) / mass
        high_mass = (mean_spectrum * high_mask).sum(dim=-1) / mass
        low_centroid = masked_centroid(mean_spectrum, bins, low_mask)
        high_centroid = masked_centroid(mean_spectrum, bins, high_mask)

        centered = frame_center - frame_center.mean(dim=-1, keepdim=True)
        vibrato = centered.pow(2).mean(dim=-1).sqrt()
        features.append(
            torch.stack(
                [
                    (centroid - expected_center) / n_mels,
                    variance.sqrt() / n_mels,
                    high_mass,
                    low_mass,
                    (high_centroid - expected_center) / n_mels,
                    (expected_center - low_centroid) / n_mels,
                    vibrato / n_mels,
                    mass / frames_per_token,
                ],
                dim=-1,
            )
        )

    embed = torch.stack(features, dim=1).mean(dim=1)
    embed = (embed - embed.mean(dim=-1, keepdim=True)) / embed.std(dim=-1, keepdim=True).clamp_min(1e-6)
    return embed


def masked_centroid(spectrum: torch.Tensor, bins: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked = spectrum * mask
    mass = masked.sum(dim=-1).clamp_min(1e-6)
    return (masked * bins.view(1, -1)).sum(dim=-1) / mass


def token_centers(vocab_size: int, n_mels: int, device: torch.device) -> torch.Tensor:
    min_bin = 2.0
    max_bin = float(n_mels - 5)
    scale = (max_bin - min_bin) / float(vocab_size - 1)
    return min_bin + torch.arange(vocab_size, device=device).float() * scale


def levenshtein(pred: list[int], ref: list[int]) -> int:
    prev = list(range(len(ref) + 1))
    for i, pred_item in enumerate(pred, start=1):
        curr = [i]
        for j, ref_item in enumerate(ref, start=1):
            substitution = prev[j - 1] + int(pred_item != ref_item)
            insertion = curr[j - 1] + 1
            deletion = prev[j] + 1
            curr.append(min(substitution, insertion, deletion))
        prev = curr
    return prev[-1]
