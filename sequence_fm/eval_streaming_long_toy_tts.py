from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F

from sequence_fm.sample_streaming_toy_tts import generate_mel_streaming, load_model, prepare_prompt_and_long_reference
from sequence_fm.toy_tts_data import build_token_batch, parse_tokens
from sequence_fm.toy_tts_metrics import decode_tokens_from_mel, levenshtein, speaker_embedding_from_mel
from sequence_fm.utils import ensure_dir, get_device, set_seed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate streaming toy TTS on long target token sequences.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--tokens", default=None, help="Long target token sequence. If omitted, a deterministic sequence is generated.")
    parser.add_argument("--target-len", type=int, default=24, help="Number of target tokens when --tokens is omitted.")
    parser.add_argument("--prompt-tokens", default="0,3,5,6")
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--stream-stride", type=int, default=None)
    parser.add_argument("--prompt-update", choices=["static", "rolling"], default="rolling")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-dir", default=None)
    return parser


@torch.no_grad()
def evaluate(args: argparse.Namespace) -> dict[str, float | str]:
    set_seed(args.seed)
    device = get_device(args.device)
    model, ckpt = load_model(args.ckpt, device)
    config = ckpt["config"]
    stream_stride = config.get("stream_stride", 1) if args.stream_stride is None else args.stream_stride
    target_list = parse_tokens(args.tokens) if args.tokens is not None else build_long_token_sequence(
        length=args.target_len,
        vocab_size=config["vocab_size"],
    )
    prompt_list = parse_tokens(args.prompt_tokens)

    total_edits = 0
    total_tokens = 0
    exact_matches = 0
    speaker_sims = []
    reference_speaker_sims = []
    target_mses = []
    remaining = args.num_samples

    while remaining > 0:
        batch_size = min(args.batch_size, remaining)
        target_tokens = build_token_batch(target_list, batch_size, len(target_list), device)
        prompt_tokens = build_token_batch(prompt_list, batch_size, config.get("prompt_len", config["src_len"]), device)
        prompt_mel, reference, _ = prepare_prompt_and_long_reference(config, target_tokens, prompt_tokens, device)
        generated = generate_mel_streaming(
            model=model,
            target_tokens=target_tokens,
            prompt_tokens=prompt_tokens,
            prompt_mel=prompt_mel,
            frames_per_token=config["frames_per_token"],
            stream_stride=stream_stride,
            prompt_update=args.prompt_update,
            return_trajectory=False,
        )

        predicted_tokens = decode_tokens_from_mel(
            generated,
            src_len=len(target_list),
            frames_per_token=config["frames_per_token"],
            vocab_size=config["vocab_size"],
        )
        for pred, ref in zip(predicted_tokens.tolist(), target_tokens.tolist()):
            edits = levenshtein(pred, ref)
            total_edits += edits
            total_tokens += len(ref)
            exact_matches += int(edits == 0)

        prompt_embed = speaker_embedding_from_mel(
            prompt_mel,
            prompt_tokens,
            frames_per_token=config["frames_per_token"],
            vocab_size=config["vocab_size"],
        )
        generated_embed = speaker_embedding_from_mel(
            generated,
            target_tokens,
            frames_per_token=config["frames_per_token"],
            vocab_size=config["vocab_size"],
        )
        reference_embed = speaker_embedding_from_mel(
            reference,
            target_tokens,
            frames_per_token=config["frames_per_token"],
            vocab_size=config["vocab_size"],
        )
        speaker_sims.append(F.cosine_similarity(prompt_embed, generated_embed, dim=-1))
        reference_speaker_sims.append(F.cosine_similarity(prompt_embed, reference_embed, dim=-1))
        target_mses.append(F.mse_loss(generated, reference, reduction="none").mean(dim=(1, 2)))
        remaining -= batch_size

    target_frames = len(target_list) * config["frames_per_token"]
    warmup_steps = (model.window_frames - stream_stride) // stream_stride
    emit_steps = (target_frames + stream_stride - 1) // stream_stride
    metrics: dict[str, float | str] = {
        "toy_wer": total_edits / max(total_tokens, 1),
        "token_exact_match": exact_matches / max(args.num_samples, 1),
        "speaker_sim": torch.cat(speaker_sims).mean().item(),
        "speaker_sim_reference_ceiling": torch.cat(reference_speaker_sims).mean().item(),
        "target_mse": torch.cat(target_mses).mean().item(),
        "num_samples": float(args.num_samples),
        "target_tokens": float(len(target_list)),
        "target_frames": float(target_frames),
        "training_window_tokens": float(config["src_len"]),
        "training_window_frames": float(model.window_frames),
        "stream_stride": float(stream_stride),
        "first_frame_latency_frames": float(model.window_frames - stream_stride),
        "num_streaming_steps": float(warmup_steps + emit_steps),
        "token_sequence": ",".join(str(token) for token in target_list),
    }

    if args.out_dir is not None:
        out_dir = ensure_dir(args.out_dir)
        path = out_dir / "toy_tts_streaming_long_eval.json"
        path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")

    return metrics


def build_long_token_sequence(length: int, vocab_size: int) -> list[int]:
    if length < 1:
        raise ValueError("target-len must be positive")
    motif = [1, 4, 2, 7, 7, 2, 4, 1, 0, 3, 5, 6, 6, 5, 3, 0]
    return [(motif[i % len(motif)] + (i // len(motif))) % vocab_size for i in range(length)]


def main() -> None:
    args = build_parser().parse_args()
    metrics = evaluate(args)
    integer_keys = {
        "num_samples",
        "target_tokens",
        "target_frames",
        "training_window_tokens",
        "training_window_frames",
        "stream_stride",
        "first_frame_latency_frames",
        "num_streaming_steps",
    }
    for key, value in metrics.items():
        if isinstance(value, str):
            print(f"{key}: {value}")
        elif key in integer_keys:
            print(f"{key}: {int(value)}")
        else:
            print(f"{key}: {value:.6f}")


if __name__ == "__main__":
    main()
