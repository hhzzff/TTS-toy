from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from sequence_fm.async_toy_tts import load_async_model_from_config
from sequence_fm.async_toy_tts_model import AsyncToyTTSVelocityTransformer, tokens_to_frame_tokens
from sequence_fm.toy_tts_data import build_token_batch, parse_tokens, sample_toy_tts_batch
from sequence_fm.utils import ensure_dir, get_device, load_checkpoint, set_seed, tensor_to_numpy


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run async token-arrival toy TTS inference.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--tokens", default="1,4,2,7,7,2,4,1")
    parser.add_argument("--prompt-tokens", default="0,3,5,6")
    parser.add_argument("--arrival-interval", type=int, default=4, help="Decode ticks between arriving tokens.")
    parser.add_argument("--arrival-pattern", default=None, help="Comma-separated decode ticks for each token arrival.")
    parser.add_argument("--dt", type=float, default=None, help="Flow time increment per decode tick.")
    parser.add_argument("--prompt-update", choices=["static", "rolling"], default="rolling")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-dir", default="outputs/toy_tts_async")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--save-trajectory", action="store_true")
    return parser


def load_model(ckpt_path: str | Path, device: torch.device) -> tuple[AsyncToyTTSVelocityTransformer, dict]:
    ckpt = load_checkpoint(ckpt_path, map_location=device)
    model = load_async_model_from_config(ckpt["config"], device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def generate_mel_async(
    model: AsyncToyTTSVelocityTransformer,
    target_tokens: torch.Tensor,
    prompt_tokens: torch.Tensor,
    prompt_mel: torch.Tensor,
    frames_per_token: int,
    arrival_ticks: list[int],
    dt: float,
    prompt_update: str = "rolling",
    return_trajectory: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if target_tokens.shape[0] != 1:
        raise ValueError("async demo currently supports batch size 1")
    if prompt_update not in {"static", "rolling"}:
        raise ValueError("prompt_update must be 'static' or 'rolling'")
    if len(arrival_ticks) != target_tokens.shape[1]:
        raise ValueError("arrival_ticks length must match number of target tokens")

    device = target_tokens.device
    total_frames = target_tokens.shape[1] * frames_per_token
    prompt_frame_tokens_base = tokens_to_frame_tokens(prompt_tokens, frames_per_token)
    prompt_mel_buffer = prompt_mel.clone()
    prompt_frame_tokens = prompt_frame_tokens_base.clone()
    prompt_t = torch.ones(1, model.prompt_frames, device=device)
    prompt_known = torch.ones(1, model.prompt_frames, 1, device=device)
    prompt_active = torch.ones(1, model.prompt_frames, 1, device=device)

    mel_buffer = torch.zeros(1, model.window_frames, model.n_mels, device=device)
    t_buffer = torch.zeros(1, model.window_frames, device=device)
    token_buffer = torch.full((1, model.window_frames), model.pad_token_id, dtype=torch.long, device=device)
    active = torch.zeros(1, model.window_frames, 1, device=device)
    frame_ids = torch.full((model.window_frames,), -1, dtype=torch.long, device=device)

    emitted: list[torch.Tensor] = []
    next_token = 0
    next_emit_frame = 0
    tick = 0
    max_ticks = max(arrival_ticks) + int(2.0 / max(dt, 1e-6)) + total_frames + model.window_frames

    snapshots = {
        "mel": [],
        "t": [],
        "active": [],
        "frame_ids": [],
        "tick": [],
        "emitted_frames": [],
    }

    while len(emitted) < total_frames:
        while next_token < target_tokens.shape[1] and arrival_ticks[next_token] <= tick:
            added = _try_add_token_frames(
                token=int(target_tokens[0, next_token].item()),
                token_index=next_token,
                frames_per_token=frames_per_token,
                model=model,
                mel_buffer=mel_buffer,
                t_buffer=t_buffer,
                token_buffer=token_buffer,
                active=active,
                frame_ids=frame_ids,
            )
            if not added:
                break
            next_token += 1

        if active.sum().item() > 0:
            x_full = torch.cat([prompt_mel_buffer, mel_buffer], dim=1)
            t_frame = torch.cat([prompt_t, t_buffer], dim=1)
            frame_tokens = torch.cat([prompt_frame_tokens, token_buffer], dim=1)
            active_full = torch.cat([prompt_active, active], dim=1)
            v = model(
                x_full,
                t_frame,
                frame_tokens=frame_tokens,
                known_mask=torch.cat([prompt_known, torch.zeros_like(active)], dim=1),
                active_mask=active_full,
            )
            target_v = v[:, model.prompt_frames:]
            mel_buffer = torch.where(active.bool(), mel_buffer + dt * target_v, mel_buffer)
            t_buffer = torch.where(active.squeeze(-1).bool(), (t_buffer + dt).clamp(max=1.0), t_buffer)

        while True:
            emit_slot = _find_completed_slot(frame_ids, t_buffer[0], next_emit_frame)
            if emit_slot is None:
                break
            out = mel_buffer[:, emit_slot : emit_slot + 1].clamp(0.0, 1.0)
            emitted.append(out)
            if prompt_update == "rolling":
                prompt_mel_buffer = torch.cat([prompt_mel_buffer[:, 1:], out], dim=1)
                prompt_frame_tokens = torch.cat([prompt_frame_tokens[:, 1:], token_buffer[:, emit_slot : emit_slot + 1]], dim=1)
            mel_buffer[:, emit_slot] = 0.0
            t_buffer[:, emit_slot] = 0.0
            token_buffer[:, emit_slot] = model.pad_token_id
            active[:, emit_slot] = 0.0
            frame_ids[emit_slot] = -1
            next_emit_frame += 1

        if return_trajectory:
            snapshots["mel"].append(mel_buffer.detach().cpu().clamp(0.0, 1.0))
            snapshots["t"].append(t_buffer.detach().cpu())
            snapshots["active"].append(active.detach().cpu())
            snapshots["frame_ids"].append(frame_ids.detach().cpu())
            snapshots["tick"].append(torch.tensor(tick))
            snapshots["emitted_frames"].append(torch.tensor(len(emitted)))

        tick += 1
        if tick > max_ticks:
            raise RuntimeError("async decoding exceeded max_ticks; arrival rate may exceed pipeline capacity")

    generated = torch.cat(emitted, dim=1)[:, :total_frames].clamp(0.0, 1.0)
    if return_trajectory:
        stacked = {key: torch.stack(value) for key, value in snapshots.items()}
        return generated, stacked
    return generated


def _try_add_token_frames(
    token: int,
    token_index: int,
    frames_per_token: int,
    model: AsyncToyTTSVelocityTransformer,
    mel_buffer: torch.Tensor,
    t_buffer: torch.Tensor,
    token_buffer: torch.Tensor,
    active: torch.Tensor,
    frame_ids: torch.Tensor,
) -> bool:
    free_slots = torch.nonzero(active[0, :, 0] == 0.0, as_tuple=False).flatten()
    if free_slots.numel() < frames_per_token:
        return False
    slots = free_slots[:frames_per_token]
    mel_buffer[:, slots] = torch.randn(1, frames_per_token, model.n_mels, device=mel_buffer.device)
    t_buffer[:, slots] = 0.0
    token_buffer[:, slots] = token
    active[:, slots] = 1.0
    start_frame = token_index * frames_per_token
    frame_ids[slots] = torch.arange(start_frame, start_frame + frames_per_token, device=frame_ids.device)
    return True


def _find_completed_slot(frame_ids: torch.Tensor, t_values: torch.Tensor, next_emit_frame: int) -> int | None:
    matches = torch.nonzero((frame_ids == next_emit_frame) & (t_values >= 1.0), as_tuple=False).flatten()
    if matches.numel() == 0:
        return None
    return int(matches[0].item())


def prepare_prompt_and_reference(config: dict, target_tokens: torch.Tensor, prompt_tokens: torch.Tensor, device: torch.device):
    batch = sample_toy_tts_batch(
        batch_size=1,
        src_len=target_tokens.shape[1],
        prompt_len=config.get("prompt_len", config["src_len"]),
        frames_per_token=config["frames_per_token"],
        vocab_size=config["vocab_size"],
        n_mels=config["n_mels"],
        device=device,
        prompt_tokens=prompt_tokens,
        target_tokens=target_tokens,
    )
    return batch.prompt_mel, batch.target_mel


def sample(args: argparse.Namespace) -> Path:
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

    result = generate_mel_async(
        model=model,
        target_tokens=target_tokens,
        prompt_tokens=prompt_tokens,
        prompt_mel=prompt_mel,
        frames_per_token=config["frames_per_token"],
        arrival_ticks=arrival_ticks,
        dt=dt,
        prompt_update=args.prompt_update,
        return_trajectory=args.save_trajectory,
    )
    if args.save_trajectory:
        generated, snapshots = result
    else:
        generated = result
        snapshots = None

    slug = _token_slug(target_list)
    np.save(out_dir / f"toy_tts_async_generated_{slug}.npy", tensor_to_numpy(generated))
    np.save(out_dir / f"toy_tts_async_reference_{slug}.npy", tensor_to_numpy(reference))
    if snapshots is not None:
        for key, tensor in snapshots.items():
            np.save(out_dir / f"toy_tts_async_{key}_{slug}.npy", tensor_to_numpy(tensor))

    if args.plot:
        from sequence_fm.visualize_async_toy_tts import plot_async_outputs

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
        if snapshots is not None:
            plot_async_process(
                snapshots=snapshots,
                target_tokens=target_list,
                frames_per_token=config["frames_per_token"],
                path=out_dir / f"toy_tts_async_process_{slug}.png",
            )

    return out_dir / f"toy_tts_async_generated_{slug}.npy"


def parse_arrival_ticks(pattern: str | None, token_count: int, interval: int) -> list[int]:
    if pattern is None:
        return [i * interval for i in range(token_count)]
    values = [int(item.strip()) for item in pattern.split(",") if item.strip()]
    if len(values) != token_count:
        raise ValueError(f"arrival pattern must contain {token_count} ticks")
    return values


def plot_async_process(*, snapshots: dict[str, torch.Tensor], target_tokens: list[int], frames_per_token: int, path: Path) -> None:
    from sequence_fm.visualize_async_toy_tts import plot_async_process as _plot

    _plot(
        mel=tensor_to_numpy(snapshots["mel"][:, 0]),
        t_values=tensor_to_numpy(snapshots["t"][:, 0]),
        active=tensor_to_numpy(snapshots["active"][:, 0, :, 0]),
        frame_ids=tensor_to_numpy(snapshots["frame_ids"], dtype=np.int64),
        ticks=tensor_to_numpy(snapshots["tick"], dtype=np.int64),
        emitted=tensor_to_numpy(snapshots["emitted_frames"], dtype=np.int64),
        target_tokens=target_tokens,
        frames_per_token=frames_per_token,
        path=path,
    )


def _token_slug(tokens: list[int]) -> str:
    return "_".join(str(token) for token in tokens)


def main() -> None:
    args = build_parser().parse_args()
    path = sample(args)
    print(f"saved async generated mel: {path}")


if __name__ == "__main__":
    main()
