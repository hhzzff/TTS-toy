# Streaming Toy TTS Flow Matching

This repository contains a compact seq2seq Flow Matching example inspired by streaming TTS voice cloning.

The codebase has two active paths:

- `streaming staggered`: a rolling window sampler where all target slots are known up front.
- `async token arrival`: a pipeline sampler where token input and mel decoding are decoupled by inactive slots,
  a PAD token, and an `active_mask`.

See [Script Guide](docs/scripts.md) for every script and command.

## Task

```text
prompt tokens + prompt mel-like spectrogram + target tokens -> target mel-like spectrogram
```

The synthetic data captures two TTS-like properties:

- Target tokens determine the high-energy main frequency bands.
- Prompt mel exposes speaker-like timbre, which controls weaker bands, brightness, width, vibrato, and energy.

The streaming model uses a rolling target window. Different frames inside the window have different Flow Matching
times, so after warmup the sampler can emit frames continuously.

An additional async branch tests fully decoupled token arrival and mel decoding. It uses inactive target slots,
a PAD token, and an `active_mask`.

## Repository Layout

```text
sequence_fm/
  train_streaming_toy_tts.py       streaming staggered training
  sample_streaming_toy_tts.py      streaming staggered sampling
  visualize_streaming_toy_tts.py   streaming plots and rolling-buffer process figures
  eval_streaming_toy_tts.py        short/window-length streaming evaluation
  eval_streaming_long_toy_tts.py   long-sequence streaming evaluation

  train_async_toy_tts.py           async inactive-slot training
  sample_async_toy_tts.py          async token-arrival sampling
  visualize_async_toy_tts.py       async process figures
  eval_async_toy_tts.py            async evaluation

  toy_tts_data.py                  synthetic data renderer
  toy_tts_metrics.py               toy WER and speaker-sim metrics
  toy_tts_plots.py                 shared plotting helpers
```

## Environment

```bash
/star-oss/hanzhifeng/pipeline_fm/pieplinefm-env/bin/python3
```

or install dependencies:

```bash
pip install -r requirements.txt
```

## Train

Streaming staggered:

```bash
python3 -m sequence_fm.train_streaming_toy_tts \
  --vocab-size 8 \
  --src-len 4 \
  --prompt-len 4 \
  --frames-per-token 8 \
  --n-mels 16 \
  --steps 10000 \
  --batch-size 128 \
  --hidden-dim 128 \
  --layers 6 \
  --heads 4 \
  --stream-stride 1 \
  --staggered-ratio 0.7 \
  --device cuda \
  --out-dir outputs/toy_tts_streaming \
  --visualize
```

Async token arrival:

```bash
python3 -m sequence_fm.train_async_toy_tts \
  --vocab-size 8 \
  --src-len 4 \
  --prompt-len 4 \
  --frames-per-token 8 \
  --n-mels 16 \
  --steps 10000 \
  --batch-size 128 \
  --hidden-dim 128 \
  --layers 6 \
  --heads 4 \
  --device cuda \
  --out-dir outputs/toy_tts_async
```

## Sample Streaming

```bash
python3 -m sequence_fm.sample_streaming_toy_tts \
  --ckpt outputs/toy_tts_streaming/toy_tts_streaming_fm.pt \
  --prompt-tokens 0,3,5,6 \
  --tokens 1,4,2,7,7,2,4,1,0,3,5,6,6,5,3,0 \
  --stream-stride 1 \
  --prompt-update rolling \
  --device cuda \
  --out-dir outputs/toy_tts_streaming_long \
  --plot \
  --save-trajectory
```

## Sample Async

Regular arrivals:

```bash
python3 -m sequence_fm.sample_async_toy_tts \
  --ckpt outputs/toy_tts_async/toy_tts_async_fm.pt \
  --prompt-tokens 0,3,5,6 \
  --tokens 1,4,2,7,7,2,4,1,0,3,5,6,6,5,3,0 \
  --arrival-interval 8 \
  --prompt-update rolling \
  --device cuda \
  --out-dir outputs/toy_tts_async_long \
  --plot \
  --save-trajectory
```

Irregular arrivals:

```bash
python3 -m sequence_fm.sample_async_toy_tts \
  --ckpt outputs/toy_tts_async/toy_tts_async_fm.pt \
  --prompt-tokens 0,3,5,6 \
  --tokens 1,4,2,7,7,2,4,1,0,3,5,6,6,5,3,0 \
  --arrival-pattern 0,3,17,19,36,41,42,64,70,71,95,103,104,130,137,138 \
  --prompt-update rolling \
  --device cuda \
  --out-dir outputs/toy_tts_async_long_irregular \
  --plot \
  --save-trajectory
```

## Visualize Streaming

```bash
python3 -m sequence_fm.visualize_streaming_toy_tts \
  --ckpt outputs/toy_tts_streaming/toy_tts_streaming_fm.pt \
  --prompt-tokens 0,3,5,6 \
  --tokens 1,4,2,7,7,2,4,1,0,3,5,6,6,5,3,0 \
  --stream-stride 1 \
  --prompt-update rolling \
  --device cuda \
  --out-dir outputs/toy_tts_streaming_long
```

## Visualize Async

```bash
python3 -m sequence_fm.visualize_async_toy_tts \
  --ckpt outputs/toy_tts_async/toy_tts_async_fm.pt \
  --prompt-tokens 0,3,5,6 \
  --tokens 1,4,2,7,7,2,4,1,0,3,5,6,6,5,3,0 \
  --arrival-pattern 0,3,17,19,36,41,42,64,70,71,95,103,104,130,137,138 \
  --prompt-update rolling \
  --device cuda \
  --out-dir outputs/toy_tts_async_long_irregular
```

## Evaluate

Training-window evaluation:

```bash
python3 -m sequence_fm.eval_streaming_toy_tts \
  --ckpt outputs/toy_tts_streaming/toy_tts_streaming_fm.pt \
  --num-samples 256 \
  --batch-size 64 \
  --stream-stride 1 \
  --prompt-update rolling \
  --device cuda \
  --out-dir outputs/toy_tts_streaming
```

Long-sequence evaluation:

```bash
python3 -m sequence_fm.eval_streaming_long_toy_tts \
  --ckpt outputs/toy_tts_streaming/toy_tts_streaming_fm.pt \
  --target-len 32 \
  --prompt-tokens 0,3,5,6 \
  --num-samples 32 \
  --batch-size 4 \
  --stream-stride 1 \
  --prompt-update rolling \
  --device cuda \
  --out-dir outputs/toy_tts_streaming_long
```

Async evaluation:

```bash
python3 -m sequence_fm.eval_async_toy_tts \
  --ckpt outputs/toy_tts_async/toy_tts_async_fm.pt \
  --prompt-tokens 0,3,5,6 \
  --tokens 1,4,2,7,7,2,4,1,0,3,5,6,6,5,3,0 \
  --arrival-pattern 0,3,17,19,36,41,42,64,70,71,95,103,104,130,137,138 \
  --prompt-update rolling \
  --device cuda \
  --out-dir outputs/toy_tts_async_long_irregular
```

## Metrics

- `toy_wer`: edit distance between target tokens and tokens decoded from generated main bands.
- `token_exact_match`: fraction of samples where every decoded token is correct.
- `speaker_sim`: cosine similarity between handcrafted timbre features from prompt and generated mel.
- `speaker_sim_reference_ceiling`: prompt vs synthetic reference target with the same timbre.
- `target_mse`: pixel MSE against the synthetic reference target.

These are toy metrics, not real ASR or real speaker verification metrics.

## Design

See [Streaming Staggered Flow Matching Design](docs/streaming_staggered_fm_design.md) for the architecture plan.
