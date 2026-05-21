from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import torch

from sequence_fm.sample_async_toy_tts import generate_mel_async, load_model, parse_arrival_ticks, prepare_prompt_and_reference
from sequence_fm.toy_tts_data import build_token_batch, parse_tokens
from sequence_fm.toy_tts_plots import draw_mel
from sequence_fm.utils import ensure_dir, get_device, set_seed, tensor_to_numpy


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize async token-arrival toy TTS inference.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--tokens", default="1,4,2,7,7,2,4,1")
    parser.add_argument("--prompt-tokens", default="0,3,5,6")
    parser.add_argument("--arrival-interval", type=int, default=4)
    parser.add_argument("--arrival-pattern", default=None)
    parser.add_argument("--dt", type=float, default=None)
    parser.add_argument("--prompt-update", choices=["static", "rolling"], default="rolling")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-dir", default="outputs/toy_tts_async")
    return parser


@torch.no_grad()
def visualize(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = get_device(args.device)
    out_dir = ensure_dir(args.out_dir)
    model, ckpt = load_model(args.ckpt, device)
    config = ckpt["config"]
    target_list = parse_tokens(args.tokens)
    prompt_list = parse_tokens(args.prompt_tokens)
    target_tokens = build_token_batch(target_list, 1, len(target_list), device)
    prompt_tokens = build_token_batch(prompt_list, 1, config.get("prompt_len", config["src_len"]), device)
    prompt_mel, reference = prepare_prompt_and_reference(config, target_tokens, prompt_tokens, device)
    arrival_ticks = parse_arrival_ticks(args.arrival_pattern, len(target_list), args.arrival_interval)
    dt = args.dt if args.dt is not None else 1.0 / config["target_len"]
    generated, snapshots = generate_mel_async(
        model=model,
        target_tokens=target_tokens,
        prompt_tokens=prompt_tokens,
        prompt_mel=prompt_mel,
        frames_per_token=config["frames_per_token"],
        arrival_ticks=arrival_ticks,
        dt=dt,
        prompt_update=args.prompt_update,
        return_trajectory=True,
    )
    slug = "_".join(str(token) for token in target_list)
    plot_async_outputs(
        prompt_tokens=prompt_list,
        target_tokens=target_list,
        prompt_mel=tensor_to_numpy(prompt_mel[0]),
        reference=tensor_to_numpy(reference[0]),
        generated=tensor_to_numpy(generated[0]),
        frames_per_token=config["frames_per_token"],
        vocab_size=config["vocab_size"],
        path=out_dir / f"toy_tts_async_generated_{slug}.png",
    )
    plot_async_process(
        mel=tensor_to_numpy(snapshots["mel"][:, 0]),
        t_values=tensor_to_numpy(snapshots["t"][:, 0]),
        active=tensor_to_numpy(snapshots["active"][:, 0, :, 0]),
        frame_ids=tensor_to_numpy(snapshots["frame_ids"], dtype=np.int64),
        ticks=tensor_to_numpy(snapshots["tick"], dtype=np.int64),
        emitted=tensor_to_numpy(snapshots["emitted_frames"], dtype=np.int64),
        target_tokens=target_list,
        frames_per_token=config["frames_per_token"],
        path=out_dir / f"toy_tts_async_process_{slug}.png",
    )


def plot_async_outputs(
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
    draw_mel(axes[2], generated, target_tokens, frames_per_token, vocab_size, "Async generated")
    axes[2].set_xlabel("frame")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_async_process(
    mel: np.ndarray,
    t_values: np.ndarray,
    active: np.ndarray,
    frame_ids: np.ndarray,
    ticks: np.ndarray,
    emitted: np.ndarray,
    target_tokens: list[int],
    frames_per_token: int,
    path: Path,
) -> None:
    rows = min(8, mel.shape[0])
    indices = np.linspace(0, mel.shape[0] - 1, rows).round().astype(int)
    fig, axes = plt.subplots(rows, 3, figsize=(14, 2.0 * rows), sharex=False)
    if rows == 1:
        axes = np.asarray([axes])
    for row, idx in enumerate(indices):
        _draw_async_window(
            axes[row, 0],
            mel[idx],
            frame_ids[idx],
            target_tokens,
            frames_per_token,
            f"tick {int(ticks[idx])}, emitted {int(emitted[idx])}",
        )
        axes[row, 1].imshow(t_values[idx][None, :], aspect="auto", interpolation="nearest", vmin=0.0, vmax=1.0, cmap="viridis")
        axes[row, 1].set_title("slot t")
        axes[row, 1].set_yticks([])
        axes[row, 2].imshow(active[idx][None, :], aspect="auto", interpolation="nearest", vmin=0.0, vmax=1.0, cmap="gray_r")
        axes[row, 2].set_title("active slots")
        axes[row, 2].set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _draw_async_window(
    ax: plt.Axes,
    mel: np.ndarray,
    frame_ids: np.ndarray,
    target_tokens: list[int],
    frames_per_token: int,
    title: str,
) -> None:
    ax.imshow(mel.T, origin="lower", aspect="auto", interpolation="nearest", vmin=0.0, vmax=1.0, cmap="magma")
    for slot, frame_id in enumerate(frame_ids.tolist()):
        if frame_id < 0:
            continue
        token_pos = int(frame_id) // frames_per_token
        if token_pos >= len(target_tokens):
            continue
        if int(frame_id) % frames_per_token == 0:
            ax.axvline(slot - 0.5, color="white", alpha=0.35, linewidth=0.8)
            ax.text(slot, mel.shape[1] - 1.5, str(target_tokens[token_pos]), color="white", ha="center", va="top", fontsize=8)
    ax.set_title(title)
    ax.set_ylabel("mel bin")


def main() -> None:
    args = build_parser().parse_args()
    visualize(args)
    print("saved async visualizations")


if __name__ == "__main__":
    main()
