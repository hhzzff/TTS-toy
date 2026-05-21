from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F

from sequence_fm.sample_async_toy_tts import generate_mel_async, load_model, parse_arrival_ticks, prepare_prompt_and_reference
from sequence_fm.toy_tts_data import build_token_batch, parse_tokens
from sequence_fm.toy_tts_metrics import decode_tokens_from_mel, levenshtein, speaker_embedding_from_mel
from sequence_fm.utils import ensure_dir, get_device, set_seed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate async token-arrival toy TTS inference.")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--tokens", default="1,4,2,7,7,2,4,1")
    parser.add_argument("--prompt-tokens", default="0,3,5,6")
    parser.add_argument("--arrival-interval", type=int, default=4)
    parser.add_argument("--arrival-pattern", default=None)
    parser.add_argument("--dt", type=float, default=None)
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
    target_list = parse_tokens(args.tokens)
    prompt_list = parse_tokens(args.prompt_tokens)
    target_tokens = build_token_batch(target_list, 1, len(target_list), device)
    prompt_tokens = build_token_batch(prompt_list, 1, config.get("prompt_len", config["src_len"]), device)
    prompt_mel, reference = prepare_prompt_and_reference(config, target_tokens, prompt_tokens, device)
    arrival_ticks = parse_arrival_ticks(args.arrival_pattern, len(target_list), args.arrival_interval)
    dt = args.dt if args.dt is not None else 1.0 / config["target_len"]
    generated = generate_mel_async(
        model=model,
        target_tokens=target_tokens,
        prompt_tokens=prompt_tokens,
        prompt_mel=prompt_mel,
        frames_per_token=config["frames_per_token"],
        arrival_ticks=arrival_ticks,
        dt=dt,
        prompt_update=args.prompt_update,
        return_trajectory=False,
    )
    predicted_tokens = decode_tokens_from_mel(
        generated,
        src_len=len(target_list),
        frames_per_token=config["frames_per_token"],
        vocab_size=config["vocab_size"],
    )
    edits = levenshtein(predicted_tokens[0].tolist(), target_list)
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
    metrics: dict[str, float | str] = {
        "toy_wer": edits / max(len(target_list), 1),
        "token_exact_match": float(edits == 0),
        "speaker_sim": F.cosine_similarity(prompt_embed, generated_embed, dim=-1).mean().item(),
        "speaker_sim_reference_ceiling": F.cosine_similarity(prompt_embed, reference_embed, dim=-1).mean().item(),
        "target_mse": F.mse_loss(generated, reference).item(),
        "target_tokens": float(len(target_list)),
        "target_frames": float(len(target_list) * config["frames_per_token"]),
        "arrival_interval": float(args.arrival_interval),
        "dt": float(dt),
        "token_sequence": ",".join(str(token) for token in target_list),
        "arrival_ticks": ",".join(str(tick) for tick in arrival_ticks),
    }
    if args.out_dir is not None:
        out_dir = ensure_dir(args.out_dir)
        path = out_dir / "toy_tts_async_eval.json"
        path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
    return metrics


def main() -> None:
    args = build_parser().parse_args()
    metrics = evaluate(args)
    integer_keys = {"target_tokens", "target_frames", "arrival_interval"}
    for key, value in metrics.items():
        if isinstance(value, str):
            print(f"{key}: {value}")
        elif key in integer_keys:
            print(f"{key}: {int(value)}")
        else:
            print(f"{key}: {value:.6f}")


if __name__ == "__main__":
    main()
