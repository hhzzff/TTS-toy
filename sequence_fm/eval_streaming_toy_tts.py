from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F

from sequence_fm.sample_streaming_toy_tts import generate_mel_streaming, load_model
from sequence_fm.toy_tts_metrics import decode_tokens_from_mel, levenshtein, speaker_embedding_from_mel
from sequence_fm.toy_tts_data import sample_toy_tts_batch
from sequence_fm.utils import ensure_dir, get_device, set_seed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate streaming toy WER and speaker similarity.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--num-samples", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--stream-stride", type=int, default=None)
    parser.add_argument("--prompt-update", choices=["static", "rolling"], default="rolling")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out-dir", default=None)
    return parser


@torch.no_grad()
def evaluate(args: argparse.Namespace) -> dict[str, float]:
    set_seed(args.seed)
    device = get_device(args.device)
    model, ckpt = load_model(args.ckpt, device)
    config = ckpt["config"]
    stream_stride = config.get("stream_stride", 1) if args.stream_stride is None else args.stream_stride

    total_edits = 0
    total_tokens = 0
    exact_matches = 0
    speaker_sims = []
    reference_speaker_sims = []
    target_mses = []

    remaining = args.num_samples
    while remaining > 0:
        batch_size = min(args.batch_size, remaining)
        batch = sample_toy_tts_batch(
            batch_size=batch_size,
            src_len=config["src_len"],
            prompt_len=config.get("prompt_len", config["src_len"]),
            frames_per_token=config["frames_per_token"],
            vocab_size=config["vocab_size"],
            n_mels=config["n_mels"],
            device=device,
        )
        generated = generate_mel_streaming(
            model=model,
            target_tokens=batch.target_tokens,
            prompt_tokens=batch.prompt_tokens,
            prompt_mel=batch.prompt_mel,
            frames_per_token=config["frames_per_token"],
            stream_stride=stream_stride,
            prompt_update=args.prompt_update,
            return_trajectory=False,
        )

        predicted_tokens = decode_tokens_from_mel(
            generated,
            src_len=config["src_len"],
            frames_per_token=config["frames_per_token"],
            vocab_size=config["vocab_size"],
        )
        for pred, ref in zip(predicted_tokens.tolist(), batch.target_tokens.tolist()):
            edits = levenshtein(pred, ref)
            total_edits += edits
            total_tokens += len(ref)
            exact_matches += int(edits == 0)

        prompt_embed = speaker_embedding_from_mel(
            batch.prompt_mel,
            batch.prompt_tokens,
            frames_per_token=config["frames_per_token"],
            vocab_size=config["vocab_size"],
        )
        generated_embed = speaker_embedding_from_mel(
            generated,
            batch.target_tokens,
            frames_per_token=config["frames_per_token"],
            vocab_size=config["vocab_size"],
        )
        reference_embed = speaker_embedding_from_mel(
            batch.target_mel,
            batch.target_tokens,
            frames_per_token=config["frames_per_token"],
            vocab_size=config["vocab_size"],
        )
        speaker_sims.append(F.cosine_similarity(prompt_embed, generated_embed, dim=-1))
        reference_speaker_sims.append(F.cosine_similarity(prompt_embed, reference_embed, dim=-1))
        target_mses.append(F.mse_loss(generated, batch.target_mel, reduction="none").mean(dim=(1, 2)))

        remaining -= batch_size

    target_len = config["src_len"] * config["frames_per_token"]
    metrics = {
        "toy_wer": total_edits / max(total_tokens, 1),
        "token_exact_match": exact_matches / max(args.num_samples, 1),
        "speaker_sim": torch.cat(speaker_sims).mean().item(),
        "speaker_sim_reference_ceiling": torch.cat(reference_speaker_sims).mean().item(),
        "target_mse": torch.cat(target_mses).mean().item(),
        "num_samples": float(args.num_samples),
        "stream_stride": float(stream_stride),
        "first_frame_latency_frames": float(target_len - stream_stride),
        "frames_per_emit": float(stream_stride),
        "num_streaming_steps": float((target_len + target_len - stream_stride) // stream_stride),
    }

    if args.out_dir is not None:
        out_dir = ensure_dir(args.out_dir)
        path = out_dir / "toy_tts_streaming_eval.json"
        path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")

    return metrics


def main() -> None:
    args = build_parser().parse_args()
    metrics = evaluate(args)
    integer_keys = {"num_samples", "stream_stride", "first_frame_latency_frames", "frames_per_emit", "num_streaming_steps"}
    for key, value in metrics.items():
        if key in integer_keys:
            print(f"{key}: {int(value)}")
        else:
            print(f"{key}: {value:.6f}")


if __name__ == "__main__":
    main()
