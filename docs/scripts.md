# Script Guide

当前代码只保留 streaming staggered toy TTS 主线。旧的同步 chunk baseline 入口已经删除，避免脚本混淆。

新增 async 分支用于测试 token 输入流和 mel 解码流完全异步的场景。async 分支不会覆盖 streaming staggered baseline。

## 推荐使用顺序

```text
1. train_streaming_toy_tts.py
2. sample_streaming_toy_tts.py
3. visualize_streaming_toy_tts.py
4. eval_streaming_toy_tts.py 或 eval_streaming_long_toy_tts.py
```

异步 token 到达实验使用：

```text
1. train_async_toy_tts.py
2. sample_async_toy_tts.py
3. visualize_async_toy_tts.py
4. eval_async_toy_tts.py
```

## 入口脚本

### `sequence_fm.train_streaming_toy_tts`

训练 frame-level time 的阶梯式流匹配模型。

模型输入为：

```text
prompt mel + rolling target window
prompt frame tokens + target frame tokens
known mask
per-frame t
```

常用命令：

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

重要参数：

```text
--src-len
  训练时 target window 覆盖多少个 token。

--frames-per-token
  每个 token 对应多少帧 mel。

--stream-stride
  每次 rolling 输出多少帧。1 最流式，但推理步数最多。

--staggered-ratio
  训练 batch 中使用阶梯式 per-frame t 的比例。
  剩余样本使用 uniform t，帮助稳定训练。
```

输出：

```text
toy_tts_streaming_fm.pt
toy_tts_streaming_config.json
toy_tts_streaming_loss.png
toy_tts_streaming_generated_<tokens>.png
toy_tts_streaming_buffers_<tokens>.png
```

### `sequence_fm.sample_streaming_toy_tts`

用 streaming checkpoint 生成 mel。支持 target tokens 比训练窗口更长。

短句：

```bash
python3 -m sequence_fm.sample_streaming_toy_tts \
  --ckpt outputs/toy_tts_streaming/toy_tts_streaming_fm.pt \
  --prompt-tokens 0,3,5,6 \
  --tokens 1,4,2,7 \
  --stream-stride 1 \
  --prompt-update rolling \
  --device cuda \
  --out-dir outputs/toy_tts_streaming \
  --plot
```

长句：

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

重要参数：

```text
--prompt-update static
  始终使用初始 prompt mel，speaker 条件更稳定，但局部连续性弱。

--prompt-update rolling
  用已输出 mel 更新 prompt，更像流式系统，但可能积累误差。

--save-trajectory
  保存 rolling window buffer、frame-level t、全局 frame index。
```

输出：

```text
toy_tts_streaming_generated_<tokens>.npy
toy_tts_streaming_generated_<tokens>.png
toy_tts_streaming_reference_<tokens>.npy
toy_tts_streaming_prompt_<prompt_tokens>.npy
toy_tts_streaming_buffers_<tokens>.npy
toy_tts_streaming_t_<tokens>.npy
toy_tts_streaming_frame_indices_<tokens>.npy
```

### `sequence_fm.visualize_streaming_toy_tts`

生成最终结果图和 rolling 过程图。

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

主要图：

```text
toy_tts_streaming_generated_<tokens>.png
  prompt、reference、streaming generated 三行对比。

toy_tts_streaming_buffers_<tokens>.png
  rolling window 过程图。
  左侧是当前 window mel buffer。
  右侧是 frame-level t。
  标题显示该 window 覆盖的全局 frame/token 范围。
```

### `sequence_fm.eval_streaming_toy_tts`

评估训练窗口长度内的生成质量。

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

输出：

```text
toy_wer
token_exact_match
speaker_sim
speaker_sim_reference_ceiling
target_mse
first_frame_latency_frames
num_streaming_steps
```

### `sequence_fm.eval_streaming_long_toy_tts`

评估长句 streaming 能力。target token 数可以远大于训练 `src_len`。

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

### `sequence_fm.train_async_toy_tts`

训练支持 inactive slot 的异步模型。训练时 target window 中随机一部分 slot active，另一部分 slot 使用 PAD token，不参与 loss。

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
  --active-ratio-min 0.35 \
  --active-ratio-max 1.0 \
  --device cuda \
  --out-dir outputs/toy_tts_async
```

### `sequence_fm.sample_async_toy_tts`

异步推理状态机。decode tick 一直运行，新 token 按 arrival tick 到来；没有新 token 时，pipeline 中已有 active slot 继续解码。

```bash
python3 -m sequence_fm.sample_async_toy_tts \
  --ckpt outputs/toy_tts_async/toy_tts_async_fm.pt \
  --prompt-tokens 0,3,5,6 \
  --tokens 1,4,2,7,7,2,4,1 \
  --arrival-pattern 0,2,9,11,20,21,29,35 \
  --prompt-update rolling \
  --device cuda \
  --out-dir outputs/toy_tts_async \
  --plot \
  --save-trajectory
```

如果不指定 `--arrival-pattern`，会按 `--arrival-interval` 等间隔输入 token。

### `sequence_fm.visualize_async_toy_tts`

画异步推理过程图：

```bash
python3 -m sequence_fm.visualize_async_toy_tts \
  --ckpt outputs/toy_tts_async/toy_tts_async_fm.pt \
  --prompt-tokens 0,3,5,6 \
  --tokens 1,4,2,7,7,2,4,1 \
  --arrival-pattern 0,2,9,11,20,21,29,35 \
  --prompt-update rolling \
  --device cuda \
  --out-dir outputs/toy_tts_async
```

过程图包含：

```text
mel buffer
slot t
active slots
tick
已输出 frame 数
```

### `sequence_fm.eval_async_toy_tts`

评估异步推理结果：

```bash
python3 -m sequence_fm.eval_async_toy_tts \
  --ckpt outputs/toy_tts_async/toy_tts_async_fm.pt \
  --prompt-tokens 0,3,5,6 \
  --tokens 1,4,2,7,7,2,4,1 \
  --arrival-pattern 0,2,9,11,20,21,29,35 \
  --prompt-update rolling \
  --device cuda \
  --out-dir outputs/toy_tts_async
```

streaming 长句也可以显式指定长 token：

```bash
python3 -m sequence_fm.eval_streaming_long_toy_tts \
  --ckpt outputs/toy_tts_streaming/toy_tts_streaming_fm.pt \
  --tokens 1,4,2,7,7,2,4,1,0,3,5,6,6,5,3,0 \
  --prompt-tokens 0,3,5,6 \
  --num-samples 32 \
  --batch-size 4 \
  --stream-stride 1 \
  --prompt-update rolling \
  --device cuda \
  --out-dir outputs/toy_tts_streaming_long
```

async 长句测试示例：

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

在 `outputs/toy_tts_async` 的已训练模型上，16-token 不规则 arrival 测试结果示例：

```text
toy_wer: 0.000000
token_exact_match: 1.000000
speaker_sim: 0.999418
target_mse: 0.000184
```

## 支撑模块

### `sequence_fm.streaming_toy_tts_model`

定义 `StreamingToyTTSVelocityTransformer`。

特点：

```text
使用 frame-level token ids
使用 frame-level t
prompt frames 和 target window 在同一个 Transformer 中处理
只对 target window 的 velocity 计算 loss 或做 ODE 更新
```

### `sequence_fm.streaming_toy_tts`

streaming 训练和推理的公共 helper：

```text
build_staggered_target_t
build_mixed_target_t
build_streaming_train_view
fixed_streaming_target_t
load_streaming_model_from_config
```

### `sequence_fm.async_toy_tts_model`

定义 `AsyncToyTTSVelocityTransformer`。

相对 streaming baseline，新增：

```text
PAD token
active_mask embedding
inactive target slot
```

### `sequence_fm.async_toy_tts`

async 训练 helper：

```text
build_async_train_view
build_random_active_mask
masked_mse
load_async_model_from_config
```

### `sequence_fm.toy_tts_data`

合成 toy TTS 数据：

```text
sample_toy_tts_batch
render_tokens_to_mel
sample_timbre
parse_tokens
build_token_batch
```

### `sequence_fm.toy_tts_metrics`

toy 指标：

```text
decode_tokens_from_mel
speaker_embedding_from_mel
levenshtein
```

这些不是真实 ASR 或真实 speaker encoder，只是用于 synthetic toy task 的可解释指标。

### `sequence_fm.toy_tts_plots`

公共画图 helper：

```text
plot_loss
draw_mel
default_tokens
default_prompt_tokens
```

### `sequence_fm.utils`

通用工具：

```text
set_seed
get_device
ensure_dir
tensor_to_numpy
save_checkpoint
load_checkpoint
```

## 已删除的旧脚本

下面这些旧同步 chunk baseline 文件已删除：

```text
sequence_fm/train_toy_tts.py
sequence_fm/sample_toy_tts.py
sequence_fm/eval_toy_tts.py
sequence_fm/visualize_toy_tts.py
sequence_fm/toy_tts_model.py
```

原因：

```text
1. 当前实验主线已经切到 streaming staggered。
2. 旧 checkpoint 和新模型不兼容。
3. 旧入口会和当前推荐流程混淆。
4. 必要的 helper 已迁移到 toy_tts_data / toy_tts_metrics / toy_tts_plots。
```
