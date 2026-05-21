# Streaming Staggered Flow Matching Design

本文档设计一个新的 toy TTS 流式 Flow Matching 模型。目标是在当前 prompt-conditioned toy TTS 的基础上，把同步 chunk 去噪改造成阶梯式 rolling 去噪，使模型更接近流式 TTS 的在线合成过程。

## 目标

当前任务保持不变：

```text
prompt tokens + prompt mel + target tokens -> target mel
```

新增目标是让推理支持低延迟流式输出：

```text
历史 prompt mel 固定作为条件
当前 target window 中的每个 mel frame 处在不同去噪进度
每一步推进 window 内所有 frame 的去噪进度
输出最前面已完成的 frame
尾部加入新的噪声 frame
```

这样每个 frame 仍然经过多次去噪，但这些去噪步骤在时间轴上流水线化。warmup 后，模型可以每个 streaming step 输出一小段 mel，而不是等待整个 chunk 完全生成后再输出。

## 当前模型的问题

当前 `ToyTTSVelocityTransformer` 是单流 FM decoder，输入为：

```text
tokens:    concat(prompt_tokens, target_tokens)
mel input: concat(prompt_mel, noisy_target_mel)
mask:      prompt frames known, target frames unknown
t:         每个样本一个 scalar time
```

训练时 target window 内所有 frame 共享同一个 `t`：

```text
xt = (1 - t) * x0 + t * x1
```

这适合离线或 chunk 推理，但不适合阶梯式流式推理。因为阶梯式推理中，同一个 target window 内不同 frame 的噪声程度不同：

```text
frame:  1     2     3     4
t:      0.75  0.50  0.25  0.00
```

如果训练仍然只见过 scalar `t`，推理时改成 per-frame `t` 会造成训练和推理分布不一致。

## 新模型

新模型命名建议：

```text
StreamingToyTTSVelocityTransformer
```

它仍然是单流 Transformer FM decoder，但把全局 scalar time 改成 frame-level time。

### 输入

```python
x_full:     [B, prompt_frames + window_frames, n_mels]
t_frame:    [B, prompt_frames + window_frames]
all_tokens: [B, prompt_tokens + window_tokens]
known_mask: [B, prompt_frames + window_frames, 1]
```

语义：

```text
prompt_frames:
  x_full 是 clean prompt mel
  t_frame 固定为 1
  known_mask 为 1

target/window_frames:
  x_full 是不同去噪进度下的 noisy mel
  t_frame 是每个 frame 自己的 flow time
  known_mask 为 0
```

### 嵌入

每个 frame 的 hidden state 由以下信息相加：

```text
mel projection
frame-level token embedding
known mask embedding
segment embedding: prompt or target
absolute / local position embedding
frame-level time embedding
```

原来的：

```python
time_embed(t).unsqueeze(1)
```

需要改成：

```python
time_embed(t_frame.reshape(-1)).reshape(B, L, hidden_dim)
```

然后对 target 和 prompt 都提供 time embedding。prompt 的 `t_frame=1` 可以让模型明确知道 prompt 是完全干净的已知条件。也可以保留 `known_mask` 作为更强的显式条件。

### 输出

```python
velocity: [B, prompt_frames + window_frames, n_mels]
```

训练 loss 只计算 target/window frames：

```python
loss = mse(pred_v[:, prompt_frames:], target_v)
```

prompt frames 不参与 FM loss，也不会在推理时更新。

## 阶梯式训练

训练时不能再用一个 scalar `t` 给整个 target window。需要构造 frame-level schedule。

设：

```text
window_frames = src_len * frames_per_token
stream_stride = 每次输出的 frame 数
denoise_steps = window_frames / stream_stride
dt = 1 / denoise_steps
```

如果 `window_frames=4` 且 `stream_stride=1`：

```text
base schedule: [0.75, 0.50, 0.25, 0.00]
```

训练中可以随机采样一个 global offset，让模型看到不同整体阶段：

```text
t_frame = clamp(base_schedule + offset, 0, 1)
```

更简单的第一版可以固定使用 rolling schedule：

```text
t_frame[j] = 1 - (j + 1) / window_frames
```

每个 target frame 的 noisy input：

```python
xt = (1 - t_frame) * x0 + t_frame * x1
target_v = x1 - x0
```

其中 `t_frame` broadcast 到 mel 维度：

```python
xt = (1 - t_frame[..., None]) * x0 + t_frame[..., None] * x1
```

### 推荐训练策略

第一阶段建议混合两种 time schedule：

```text
70% staggered rolling schedule
30% uniform scalar schedule
```

原因：

```text
staggered schedule 让模型适配流式推理
uniform schedule 保留普通 chunk 采样能力，也能稳定早期训练
```

后续如果只关心 streaming，可以逐渐提高 staggered schedule 比例。

## 阶梯式推理

推理维护三个状态：

```text
prompt_mel_buffer: 已输出的最近历史 mel，作为音色和上下文 prompt
target_mel_buffer: 当前 rolling window 的 noisy/generated mel
target_token_buffer: 当前 rolling window 覆盖的 token
```

每一步：

```text
1. 构造 all_tokens = concat(prompt_tokens, target_token_buffer)
2. 构造 x_full = concat(prompt_mel_buffer, target_mel_buffer)
3. 构造 t_frame = concat(prompt_t=1, target_t_schedule)
4. 预测 velocity
5. target_mel_buffer += dt * velocity
6. 输出最前面的 stream_stride 个 frame
7. 把输出 frame 追加到 prompt_mel_buffer
8. target_mel_buffer 左移 stream_stride
9. 尾部补入新的 Gaussian noise frame
10. target_token_buffer 根据 frame 位置同步右移
```

以 `window_frames=4`、`stream_stride=1` 为例：

```text
初始:
  frame slot: [A, B, C, D]
  t:          [0.75, 0.50, 0.25, 0.00]

推进一步:
  t:          [1.00, 0.75, 0.50, 0.25]
  输出 A

滑动后:
  frame slot: [B, C, D, E]
  t:          [0.75, 0.50, 0.25, 0.00]
```

这里每个 frame 从尾部进入，到头部输出前，会经历多次 velocity update。

## Token 和 frame 对齐

toy TTS 当前假设固定 duration：

```text
每个 token 对应 frames_per_token 个 mel frames
```

因此 streaming 时可以用 frame index 直接映射 token：

```python
token_index = frame_index // frames_per_token
```

window 内 `target_token_buffer` 的长度仍然是 token 级，但模型内部会用 `repeat_interleave(frames_per_token)` 展开到 frame 级。

如果后续要模拟真实 TTS 的非固定 duration，需要额外引入 duration predictor 或显式 alignment。这个设计文档暂不处理。

## Prompt 更新策略

有两种可选策略。

### Static prompt

推理时始终使用初始 prompt mel：

```text
prompt_mel = 用户给定 prompt
```

优点是稳定，音色条件不会被模型自身生成误差污染。

缺点是缺少最新局部上下文，跨 chunk 连续性较弱。

### Rolling prompt

推理时把已输出 mel 追加进 prompt，并保留最近一段：

```text
prompt_mel = 最近 N 个已知或已生成 frame
```

优点是更接近真实流式系统，可以增强局部连续性。

缺点是生成误差会进入后续条件，长序列可能漂移。

第一版建议支持参数：

```text
--prompt-update static|rolling
```

默认使用 `rolling`，同时保留 `static` 便于对比。

## 当前文件结构

当前实现只保留 streaming staggered 主线。旧同步 chunk baseline 入口已经删除。

入口脚本：

```text
sequence_fm/train_streaming_toy_tts.py
  - 训练 streaming staggered FM 模型

sequence_fm/sample_streaming_toy_tts.py
  - 短句/长句 streaming 推理
  - 支持保存 rolling buffer 轨迹

sequence_fm/visualize_streaming_toy_tts.py
  - 画 prompt/reference/generated
  - 画 rolling window 过程图和 frame-level t

sequence_fm/eval_streaming_toy_tts.py
  - 评估训练窗口长度内的 toy_wer / speaker_sim

sequence_fm/eval_streaming_long_toy_tts.py
  - 评估长 target token 序列的 streaming 能力
```

支撑模块：

```text
sequence_fm/streaming_toy_tts_model.py
  - StreamingToyTTSVelocityTransformer
  - frame-level t embedding
  - frame-level token embedding

sequence_fm/streaming_toy_tts.py
  - staggered t schedule
  - training view 构造
  - checkpoint model loader

sequence_fm/toy_tts_data.py
  - synthetic toy TTS 数据和渲染

sequence_fm/toy_tts_metrics.py
  - toy_wer / speaker_sim 相关 helper

sequence_fm/toy_tts_plots.py
  - 公共画图 helper
```

更完整的脚本说明见 `docs/scripts.md`。

## CLI 设计

训练示例：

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

流式推理示例：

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

评估示例：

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

## 配置字段

checkpoint config 需要新增：

```json
{
  "model_type": "streaming_staggered_toy_tts",
  "stream_stride": 1,
  "staggered_ratio": 0.7,
  "time_mode": "frame",
  "prompt_update": "rolling"
}
```

加载 checkpoint 时应检查：

```text
model_type == streaming_staggered_toy_tts
```

避免把旧模型 checkpoint 误加载到新模型。

## 可视化要求

新增图建议包括：

```text
1. prompt mel
2. reference target mel
3. streaming generated mel
4. rolling buffer snapshots
5. 每个 snapshot 对应的 t schedule
```

rolling buffer 图应能直观看到：

```text
窗口左侧更接近干净 mel
窗口右侧更接近噪声
每一步输出左侧 frame，右侧补入新噪声
```

## 评估指标

沿用当前 toy 指标：

```text
toy_wer
token_exact_match
speaker_sim
speaker_sim_reference_ceiling
target_mse
```

新增 streaming 相关指标：

```text
first_frame_latency = window_frames - stream_stride
frames_per_emit = stream_stride
num_streaming_steps
```

toy 版本里 latency 只用 frame 数表示，不换算真实毫秒。

## 风险和取舍

主要风险：

```text
1. stream_stride 太小会增加推理调用次数
2. rolling prompt 会积累生成误差
3. per-frame t 后模型学习难度略高，需要更多 step 或更大 hidden_dim
4. window 太短时音色和 token 条件可能不稳定
```

建议默认参数：

```text
frames_per_token = 8
src_len = 4
window_frames = 32
stream_stride = 1 或 2
hidden_dim = 128
layers = 6
heads = 4
steps >= 10000
```

如果训练不拟合，优先调整：

```text
1. steps 增加到 20000
2. hidden_dim 增加到 192 或 256
3. layers 增加到 8
4. stream_stride 从 1 改为 2，降低阶梯难度
5. staggered_ratio 从 0.7 降到 0.5，保留更多 uniform 训练样本
```

## 实现顺序

建议按以下顺序实现：

```text
1. 新增 StreamingToyTTSVelocityTransformer，支持 t_frame
2. 新增 staggered t schedule 构造函数和单元 smoke test
3. 新增 train_streaming_toy_tts.py，完成 2 step smoke train
4. 新增 sample_streaming_toy_tts.py，完成 rolling 推理
5. 新增 streaming 可视化
6. 新增 streaming eval
7. 更新 README 命令
```

验收标准：

```text
1. CPU 上 2 step train/sample/eval 可以跑通
2. 生成图能看到 rolling buffer 阶梯去噪过程
3. 新模型 checkpoint 不会被旧 sampler 误加载
4. 训练足够 step 后 toy_wer 下降，speaker_sim 接近 reference ceiling
5. streaming 生成结果和 chunk 生成结果在主频带 token 对齐上保持一致
```
