from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tqdm import trange

from sequence_fm.async_toy_tts import build_async_train_view, masked_mse
from sequence_fm.async_toy_tts_model import AsyncToyTTSVelocityTransformer, tokens_to_frame_tokens
from sequence_fm.toy_tts_data import sample_toy_tts_batch
from sequence_fm.utils import ensure_dir, get_device, save_checkpoint, save_json, set_seed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train async streaming toy TTS Flow Matching.")
    parser.add_argument("--vocab-size", type=int, default=8)
    parser.add_argument("--src-len", type=int, default=4)
    parser.add_argument("--prompt-len", type=int, default=None)
    parser.add_argument("--frames-per-token", type=int, default=16)
    parser.add_argument("--n-mels", type=int, default=32)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--active-ratio-min", type=float, default=0.35)
    parser.add_argument("--active-ratio-max", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-dir", default="outputs/toy_tts_async")
    return parser


def train(args: argparse.Namespace) -> Path:
    set_seed(args.seed)
    device = get_device(args.device)
    out_dir = ensure_dir(args.out_dir)
    prompt_len = args.src_len if args.prompt_len is None else args.prompt_len
    target_len = args.src_len * args.frames_per_token
    prompt_target_len = prompt_len * args.frames_per_token

    config = vars(args).copy()
    config["prompt_len"] = prompt_len
    config["device"] = str(device)
    config["target_len"] = target_len
    config["prompt_target_len"] = prompt_target_len
    config["task"] = "toy_tts_async"
    config["model_type"] = "async_streaming_toy_tts"
    config["time_mode"] = "frame"
    config["pad_token_id"] = args.vocab_size

    model = AsyncToyTTSVelocityTransformer(
        vocab_size=args.vocab_size,
        prompt_frames=prompt_target_len,
        window_frames=target_len,
        n_mels=args.n_mels,
        hidden_dim=args.hidden_dim,
        layers=args.layers,
        heads=args.heads,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    loss_history: list[float] = []
    progress = trange(1, args.steps + 1, desc="async toy-tts training", dynamic_ncols=True)
    for step in progress:
        batch = sample_toy_tts_batch(
            batch_size=args.batch_size,
            src_len=args.src_len,
            prompt_len=prompt_len,
            frames_per_token=args.frames_per_token,
            vocab_size=args.vocab_size,
            n_mels=args.n_mels,
            device=device,
        )
        view = build_async_train_view(
            prompt_mel=batch.prompt_mel,
            target_mel=batch.target_mel,
            prompt_frame_tokens=tokens_to_frame_tokens(batch.prompt_tokens, args.frames_per_token),
            target_frame_tokens=tokens_to_frame_tokens(batch.target_tokens, args.frames_per_token),
            pad_token_id=model.pad_token_id,
            active_ratio_min=args.active_ratio_min,
            active_ratio_max=args.active_ratio_max,
        )
        pred_v = model(
            view.x_full,
            view.t_frame,
            frame_tokens=view.frame_tokens,
            known_mask=view.known_mask,
            active_mask=view.active_mask,
        )
        loss = masked_mse(pred_v[:, prompt_target_len:], view.target_v, view.loss_mask)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        loss_value = float(loss.item())
        loss_history.append(loss_value)
        if step % args.log_every == 0 or step == 1:
            progress.set_postfix(loss=f"{loss_value:.4f}")

    ckpt_path = out_dir / "toy_tts_async_fm.pt"
    save_checkpoint(ckpt_path, model, config, loss_history)
    save_json(config, out_dir / "toy_tts_async_config.json")
    return ckpt_path


def main() -> None:
    args = build_parser().parse_args()
    ckpt_path = train(args)
    print(f"saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
