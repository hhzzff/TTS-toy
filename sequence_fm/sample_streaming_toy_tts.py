from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from sequence_fm.streaming_toy_tts import build_known_mask, fixed_streaming_target_t, load_streaming_model_from_config
from sequence_fm.streaming_toy_tts_model import StreamingToyTTSVelocityTransformer, tokens_to_frame_tokens
from sequence_fm.toy_tts_data import build_token_batch, parse_tokens, sample_toy_tts_batch
from sequence_fm.utils import ensure_dir, get_device, load_checkpoint, set_seed, tensor_to_numpy


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sample streaming staggered toy TTS spectrograms.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--tokens", default="1,4,2,7", help="Target token sequence, e.g. 1,4,2,7.")
    parser.add_argument("--prompt-tokens", default="0,3,5,6", help="Prompt token sequence that exposes timbre.")
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--stream-stride", type=int, default=None)
    parser.add_argument("--prompt-update", choices=["static", "rolling"], default="rolling")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-dir", default="outputs/toy_tts_streaming")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--save-trajectory", action="store_true")
    return parser


def load_model(ckpt_path: str | Path, device: torch.device) -> tuple[StreamingToyTTSVelocityTransformer, dict]:
    ckpt = load_checkpoint(ckpt_path, map_location=device)
    model = load_streaming_model_from_config(ckpt["config"], device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def generate_mel_streaming(
    model: StreamingToyTTSVelocityTransformer,
    target_tokens: torch.Tensor,
    prompt_tokens: torch.Tensor,
    prompt_mel: torch.Tensor,
    frames_per_token: int,
    stream_stride: int,
    prompt_update: str = "rolling",
    return_trajectory: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if prompt_update not in {"static", "rolling"}:
        raise ValueError("prompt_update must be 'static' or 'rolling'")
    if model.window_frames % stream_stride != 0:
        raise ValueError("window_frames must be divisible by stream_stride")

    device = target_tokens.device
    batch_size, src_len = target_tokens.shape
    total_frames = src_len * frames_per_token
    if total_frames < 1:
        raise ValueError("target token sequence cannot be empty")

    prompt_frame_tokens_base = tokens_to_frame_tokens(prompt_tokens, frames_per_token)
    target_frame_tokens_full = tokens_to_frame_tokens(target_tokens, frames_per_token)
    target_mel_buffer = torch.randn(batch_size, model.window_frames, model.n_mels, device=device)
    prompt_mel_buffer = prompt_mel.clone()
    prompt_frame_tokens = prompt_frame_tokens_base.clone()
    target_t = fixed_streaming_target_t(batch_size, model.window_frames, stream_stride, device)
    prompt_t = torch.ones(batch_size, model.prompt_frames, device=device)
    known_mask = build_known_mask(batch_size, model.prompt_frames, model.window_frames, device)
    dt = stream_stride / float(model.window_frames)

    emitted = []
    buffer_snapshots = []
    t_snapshots = []
    index_snapshots = []
    frame_indices = torch.arange(
        -model.window_frames + stream_stride,
        stream_stride,
        device=device,
    )
    while sum(chunk.shape[1] for chunk in emitted) < total_frames:
        token_indices = frame_indices.clamp(min=0, max=total_frames - 1)
        target_frame_tokens = target_frame_tokens_full.index_select(1, token_indices)

        x_full = torch.cat([prompt_mel_buffer, target_mel_buffer], dim=1)
        t_frame = torch.cat([prompt_t, target_t], dim=1)
        frame_tokens = torch.cat([prompt_frame_tokens, target_frame_tokens], dim=1)
        v = model(
            x_full,
            t_frame,
            frame_tokens=frame_tokens,
            known_mask=known_mask,
        )
        target_mel_buffer = target_mel_buffer + dt * v[:, model.prompt_frames:]
        target_mel_buffer = target_mel_buffer.clamp(-2.0, 2.0)

        if return_trajectory:
            buffer_snapshots.append(target_mel_buffer.detach().cpu().clamp(0.0, 1.0))
            t_snapshots.append(target_t.detach().cpu())
            index_snapshots.append(frame_indices.detach().cpu())

        if int(frame_indices[0].item()) >= 0:
            out = target_mel_buffer[:, :stream_stride].clamp(0.0, 1.0)
            emitted.append(out)
            if prompt_update == "rolling":
                prompt_mel_buffer = torch.cat([prompt_mel_buffer[:, stream_stride:], out], dim=1)
                out_tokens = target_frame_tokens[:, :stream_stride]
                prompt_frame_tokens = torch.cat([prompt_frame_tokens[:, stream_stride:], out_tokens], dim=1)

        target_mel_buffer = torch.cat(
            [
                target_mel_buffer[:, stream_stride:],
                torch.randn(batch_size, stream_stride, model.n_mels, device=device),
            ],
            dim=1,
        )
        next_indices = frame_indices[-stream_stride:] + stream_stride
        frame_indices = torch.cat([frame_indices[stream_stride:], next_indices], dim=0)

    generated = torch.cat(emitted, dim=1)[:, :total_frames].clamp(0.0, 1.0)
    if return_trajectory:
        return generated, torch.stack(buffer_snapshots), torch.stack(t_snapshots), torch.stack(index_snapshots)
    return generated


def prepare_prompt_and_long_reference(
    config: dict,
    target_tokens: torch.Tensor,
    prompt_tokens: torch.Tensor,
    device: torch.device,
):
    batch = sample_toy_tts_batch(
        batch_size=target_tokens.shape[0],
        src_len=target_tokens.shape[1],
        prompt_len=config.get("prompt_len", config["src_len"]),
        frames_per_token=config["frames_per_token"],
        vocab_size=config["vocab_size"],
        n_mels=config["n_mels"],
        device=device,
        prompt_tokens=prompt_tokens,
        target_tokens=target_tokens,
    )
    return batch.prompt_mel, batch.target_mel, batch.timbre


def sample(args: argparse.Namespace) -> Path:
    set_seed(args.seed)
    device = get_device(args.device)
    out_dir = ensure_dir(args.out_dir)
    model, ckpt = load_model(args.ckpt, device)
    config = ckpt["config"]
    stream_stride = config.get("stream_stride", 1) if args.stream_stride is None else args.stream_stride

    target_list = parse_tokens(args.tokens)
    prompt_list = parse_tokens(args.prompt_tokens)
    target_tokens = build_token_batch(target_list, args.num_samples, len(target_list), device)
    prompt_tokens = build_token_batch(prompt_list, args.num_samples, config.get("prompt_len", config["src_len"]), device)
    prompt_mel, reference, _ = prepare_prompt_and_long_reference(config, target_tokens, prompt_tokens, device)

    generated = generate_mel_streaming(
        model=model,
        target_tokens=target_tokens,
        prompt_tokens=prompt_tokens,
        prompt_mel=prompt_mel,
        frames_per_token=config["frames_per_token"],
        stream_stride=stream_stride,
        prompt_update=args.prompt_update,
        return_trajectory=args.save_trajectory,
    )
    if args.save_trajectory:
        mel, buffers, t_buffers, index_buffers = generated
        np.save(out_dir / f"toy_tts_streaming_buffers_{_token_slug(target_list)}.npy", tensor_to_numpy(buffers))
        np.save(out_dir / f"toy_tts_streaming_t_{_token_slug(target_list)}.npy", tensor_to_numpy(t_buffers))
        np.save(out_dir / f"toy_tts_streaming_frame_indices_{_token_slug(target_list)}.npy", tensor_to_numpy(index_buffers))
    else:
        mel = generated

    slug = _token_slug(target_list)
    np.save(out_dir / f"toy_tts_streaming_generated_{slug}.npy", tensor_to_numpy(mel))
    np.save(out_dir / f"toy_tts_streaming_reference_{slug}.npy", tensor_to_numpy(reference))
    np.save(out_dir / f"toy_tts_streaming_prompt_{_token_slug(prompt_list)}.npy", tensor_to_numpy(prompt_mel))

    if args.plot:
        from sequence_fm.visualize_streaming_toy_tts import plot_streaming_prompt_sample

        plot_streaming_prompt_sample(
            prompt_tokens=prompt_list,
            target_tokens=target_list,
            prompt_mel=tensor_to_numpy(prompt_mel[0]),
            reference=tensor_to_numpy(reference[0]),
            generated=tensor_to_numpy(mel[0]),
            frames_per_token=config["frames_per_token"],
            vocab_size=config["vocab_size"],
            path=out_dir / f"toy_tts_streaming_generated_{slug}.png",
        )

    path = out_dir / f"toy_tts_streaming_generated_{slug}.npy"
    return path


def _token_slug(tokens: list[int]) -> str:
    return "_".join(str(token) for token in tokens)


def main() -> None:
    args = build_parser().parse_args()
    path = sample(args)
    print(f"saved streaming generated mel: {path}")


if __name__ == "__main__":
    main()
