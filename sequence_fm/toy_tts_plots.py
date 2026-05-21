from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np

from sequence_fm.toy_tts_data import tokens_to_text


def plot_loss(loss_history: list[float], path: Path) -> None:
    if not loss_history:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(loss_history, linewidth=1.0)
    ax.set_title("Toy TTS Flow Matching loss")
    ax.set_xlabel("step")
    ax.set_ylabel("MSE")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def draw_mel(
    ax: plt.Axes,
    mel: np.ndarray,
    tokens: list[int],
    frames_per_token: int,
    vocab_size: int,
    title: str,
) -> None:
    ax.imshow(
        mel.T,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        vmin=0.0,
        vmax=1.0,
        cmap="magma",
    )
    for index, token in enumerate(tokens):
        start = index * frames_per_token
        center = start + frames_per_token / 2.0
        ax.axvline(start - 0.5, color="white", alpha=0.35, linewidth=0.8)
        ax.text(center, mel.shape[1] - 1.5, str(token), color="white", ha="center", va="top", fontsize=10)
    ax.axvline(len(tokens) * frames_per_token - 0.5, color="white", alpha=0.35, linewidth=0.8)
    ax.set_title(f"{title}: {tokens_to_text(tokens, vocab_size)}")
    ax.set_ylabel("mel bin")


def default_tokens(src_len: int, vocab_size: int) -> list[int]:
    base = [1, 4, 2, 7]
    return [(base[i % len(base)] + i // len(base)) % vocab_size for i in range(src_len)]


def default_prompt_tokens(prompt_len: int, vocab_size: int) -> list[int]:
    base = [0, 3, 5, 6]
    return [(base[i % len(base)] + i // len(base)) % vocab_size for i in range(prompt_len)]
