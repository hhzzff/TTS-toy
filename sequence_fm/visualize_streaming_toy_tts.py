from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import torch

from sequence_fm.sample_streaming_toy_tts import generate_mel_streaming, load_model, prepare_prompt_and_long_reference
from sequence_fm.toy_tts_data import build_token_batch, parse_tokens, tokens_to_text
from sequence_fm.toy_tts_plots import default_prompt_tokens, default_tokens, draw_mel, plot_loss
from sequence_fm.utils import ensure_dir, get_device, load_checkpoint, set_seed, tensor_to_numpy


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize streaming staggered toy TTS outputs.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--tokens", default="1,4,2,7")
    parser.add_argument("--prompt-tokens", default="0,3,5,6")
    parser.add_argument("--stream-stride", type=int, default=None)
    parser.add_argument("--prompt-update", choices=["static", "rolling"], default="rolling")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-dir", default="outputs/toy_tts_streaming")
    return parser


def visualize_checkpoint(
    ckpt_path: str | Path,
    out_dir: str | Path = "outputs/toy_tts_streaming",
    tokens: list[int] | None = None,
    prompt_tokens: list[int] | None = None,
    stream_stride: int | None = None,
    prompt_update: str = "rolling",
    device: torch.device | str = "auto",
) -> None:
    device = get_device(str(device)) if not isinstance(device, torch.device) else device
    out_dir = ensure_dir(out_dir)
    model, ckpt = load_model(ckpt_path, device)
    config = ckpt["config"]
    stream_stride = config.get("stream_stride", 1) if stream_stride is None else stream_stride

    if tokens is None:
        tokens = default_tokens(config["src_len"], config["vocab_size"])
    if prompt_tokens is None:
        prompt_tokens = default_prompt_tokens(config.get("prompt_len", config["src_len"]), config["vocab_size"])

    target_batch = build_token_batch(tokens, 1, len(tokens), device)
    prompt_batch = build_token_batch(prompt_tokens, 1, config.get("prompt_len", config["src_len"]), device)
    prompt_mel, reference, _ = prepare_prompt_and_long_reference(config, target_batch, prompt_batch, device)
    generated, buffers, t_buffers, index_buffers = generate_mel_streaming(
        model=model,
        target_tokens=target_batch,
        prompt_tokens=prompt_batch,
        prompt_mel=prompt_mel,
        frames_per_token=config["frames_per_token"],
        stream_stride=stream_stride,
        prompt_update=prompt_update,
        return_trajectory=True,
    )

    slug = "_".join(str(token) for token in tokens)
    plot_loss(ckpt.get("loss_history", []), out_dir / "toy_tts_streaming_loss.png")
    plot_streaming_prompt_sample(
        prompt_tokens=prompt_tokens,
        target_tokens=tokens,
        prompt_mel=tensor_to_numpy(prompt_mel[0]),
        reference=tensor_to_numpy(reference[0]),
        generated=tensor_to_numpy(generated[0]),
        frames_per_token=config["frames_per_token"],
        vocab_size=config["vocab_size"],
        path=out_dir / f"toy_tts_streaming_generated_{slug}.png",
    )
    plot_streaming_buffers(
        tokens=tokens,
        buffers=tensor_to_numpy(buffers[:, 0]),
        t_buffers=tensor_to_numpy(t_buffers[:, 0]),
        index_buffers=tensor_to_numpy(index_buffers, dtype=np.int64),
        frames_per_token=config["frames_per_token"],
        vocab_size=config["vocab_size"],
        path=out_dir / f"toy_tts_streaming_buffers_{slug}.png",
    )


def plot_streaming_prompt_sample(
    prompt_tokens: list[int],
    target_tokens: list[int],
    prompt_mel: np.ndarray,
    reference: np.ndarray,
    generated: np.ndarray,
    frames_per_token: int,
    vocab_size: int,
    path: Path,
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.5), sharex=False, sharey=True)
    draw_mel(axes[0], prompt_mel, prompt_tokens, frames_per_token, vocab_size, "Prompt timbre")
    draw_mel(axes[1], reference, target_tokens, frames_per_token, vocab_size, "Reference same timbre")
    draw_mel(axes[2], generated, target_tokens, frames_per_token, vocab_size, "Streaming generated")
    axes[2].set_xlabel("frame")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_streaming_buffers(
    tokens: list[int],
    buffers: np.ndarray,
    t_buffers: np.ndarray,
    index_buffers: np.ndarray,
    frames_per_token: int,
    vocab_size: int,
    path: Path,
) -> None:
    indices = np.linspace(0, buffers.shape[0] - 1, min(6, buffers.shape[0])).round().astype(int)
    fig, axes = plt.subplots(len(indices), 2, figsize=(12, 2.1 * len(indices)), sharex=False)
    if len(indices) == 1:
        axes = np.asarray([axes])
    token_array = np.asarray(tokens)
    for row, idx in enumerate(indices):
        frame_indices = index_buffers[idx]
        title = _window_title(idx, frame_indices, frames_per_token, len(tokens))
        _draw_window_mel(axes[row, 0], buffers[idx], frame_indices, token_array, frames_per_token, title)
        axes[row, 1].imshow(
            t_buffers[idx][None, :],
            aspect="auto",
            interpolation="nearest",
            vmin=0.0,
            vmax=1.0,
            cmap="viridis",
        )
        axes[row, 1].set_title("frame-level t")
        axes[row, 1].set_yticks([])
        axes[row, 1].set_xlabel("window frame")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _draw_window_mel(
    ax: plt.Axes,
    mel: np.ndarray,
    frame_indices: np.ndarray,
    tokens: np.ndarray,
    frames_per_token: int,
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
    last_token_pos = None
    for slot, frame_index in enumerate(frame_indices.tolist()):
        if frame_index < 0:
            if slot == 0 or frame_indices[slot - 1] >= 0:
                ax.axvline(slot - 0.5, color="cyan", alpha=0.35, linewidth=0.8)
            continue
        token_pos = int(frame_index) // frames_per_token
        if token_pos >= len(tokens):
            continue
        if token_pos != last_token_pos:
            ax.axvline(slot - 0.5, color="white", alpha=0.35, linewidth=0.8)
            ax.text(
                slot + frames_per_token / 2.0,
                mel.shape[1] - 1.5,
                str(int(tokens[token_pos])),
                color="white",
                ha="center",
                va="top",
                fontsize=9,
            )
            last_token_pos = token_pos
    ax.axvline(-0.5, color="lime", alpha=0.55, linewidth=1.2)
    ax.text(0.2, 0.8, "emit side", color="lime", ha="left", va="bottom", fontsize=8)
    ax.set_title(title)
    ax.set_ylabel("mel bin")


def _window_title(step: int, frame_indices: np.ndarray, frames_per_token: int, token_count: int) -> str:
    valid = frame_indices[(frame_indices >= 0) & (frame_indices < token_count * frames_per_token)]
    if valid.size == 0:
        return f"Rolling buffer step {step}: warmup only"
    first_frame = int(valid.min())
    last_frame = int(valid.max())
    first_token = first_frame // frames_per_token
    last_token = last_frame // frames_per_token
    return (
        f"Rolling buffer step {step}: frames {first_frame}-{last_frame}, "
        f"tokens {first_token}-{last_token}"
    )


def main() -> None:
    args = build_parser().parse_args()
    set_seed(args.seed)
    tokens = parse_tokens(args.tokens)
    prompt_tokens = parse_tokens(args.prompt_tokens)
    visualize_checkpoint(
        ckpt_path=args.ckpt,
        out_dir=args.out_dir,
        tokens=tokens,
        prompt_tokens=prompt_tokens,
        stream_stride=args.stream_stride,
        prompt_update=args.prompt_update,
        device=args.device,
    )
    ckpt = load_checkpoint(args.ckpt, map_location="cpu")
    print(
        "saved streaming toy TTS visualizations for target: "
        f"{tokens_to_text(tokens, ckpt['config']['vocab_size'])}"
    )


if __name__ == "__main__":
    main()
