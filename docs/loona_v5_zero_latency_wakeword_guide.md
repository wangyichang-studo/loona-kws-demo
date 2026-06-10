# Loona V5-zero-latency 纯唤醒模型技术说明

更新时间：2026-06-09

面向读者：刚开始接触 Loona 唤醒模型的新同学。本文只讲当前最新的**纯唤醒**技术路径，不讲移动端安装、不讲降噪并版、不讲对话链路。

## 1. 一句话结论

当前最新可测试版本是：

```text
最新训练权重 + V5-zero-latency 运行时误唤醒保护
```

其中：

- 最新训练权重：`models/checkpoints/v4_short_recovery_micro_20260601_165000/best.pt`
- 对应配置：`reports/v4_short_recovery_micro_20260601_165000/config.yaml`
- 当前运行版本：`V5-zero-latency-kws-only`
- 核心目标：在不降低灵敏度、不增加推理等待的前提下，减少连续人声里的误唤醒。

要特别区分两件事：

| 名称 | 含义 |
| --- | --- |
| `v4_short_recovery_micro_20260601_165000/best.pt` | 最新训练出来的 KWS 模型权重 |
| `V5-zero-latency` | 包在 KWS 模型外面的运行时策略，主要收紧 ASR 文本接受规则和连续说话保护 |

所以 V5 不是重新训练出的新 checkpoint，而是：

```text
最新 KWS checkpoint
  + 短音/弱音灵敏参数
  + 一次 ASR 二验
  + 更严格的文本 gate
  + 连续说话 guard
```

## 2. 当前线上测试状态

从 `/api/status` 验证到的当前纯唤醒运行参数如下：

| 项目 | 当前值 |
| --- | --- |
| runtime | `V5-zero-latency-kws-only` |
| wake word | `loona` |
| sample rate | `16000` |
| checkpoint | `models/checkpoints/v4_short_recovery_micro_20260601_165000/best.pt` |
| config | `reports/v4_short_recovery_micro_20260601_165000/config.yaml` |
| device | `mps` |
| denoise | `enabled=false` |
| main threshold | `0.85` |
| smoothing window | `3` |
| min consecutive hits | `2` |
| cooldown | `1200ms` |
| short candidate ASR threshold | `0.18` |
| input target RMS | `0.035` |
| input max gain | `18.0` |
| wake logit bias | `1.55` |
| short audio branch | `enabled=true` |
| short audio window | `820ms` |
| short max boost | `0.28` |
| ASR verifier | `enabled=true` |
| ASR high confidence bypass | `1.1`，等价于关闭 bypass |
| speech context guard | `30s` 内 3 次拒绝后进入 `60s` 严格模式 |

`high_confidence_score=1.1` 很关键：KWS 的 softmax 分数最高通常不会超过 `1.0`，所以这相当于禁止“高 KWS 分数直接通过”。候选必须经过 ASR 文本确认。

## 3. 先认识几个词

| 词 | 新人理解方式 |
| --- | --- |
| KWS | Keyword Spotting，关键词检测。这里只判断最近音频像不像 `Loona`。 |
| checkpoint | 训练后保存的模型权重文件，例如 `best.pt`。 |
| config | 训练和推理配置，包含采样率、特征、模型结构、后处理默认值等。 |
| log-mel | 把原始波形变成一张“声音纹理图”，神经网络实际吃这个特征。 |
| DS-CNN | 轻量卷积神经网络，用来做 `wake / unknown / silence` 三分类。 |
| wake score | 模型认为当前窗口是唤醒词的概率分数。 |
| candidate | KWS 觉得“可能像 Loona”的候选，不等于最终唤醒。 |
| ASR 二验 | 对候选片段做语音识别，再看识别文本是不是目标词。 |
| target-dominant | 文本必须主要就是目标词，而不是一句长句里夹了类似词。 |
| prompt echo | ASR 把提示词复读出来，例如 `The wake word is Luna or Loona.`，这是误接，必须拒绝。 |
| speech context guard | 连续说话环境下的轻量状态保护，重复出现非目标候选后临时收紧文本规则。 |
| zero-latency | 不多跑第二遍 ASR，不加新的等待时间；只在已有 ASR 结果后做字符串和状态判断。 |

## 4. 总体技术路径图

```mermaid
flowchart TD
    A["输入音频<br/>麦克风或音频文件"] --> B["统一成 16 kHz mono PCM"]
    B --> C["后端 WebSocket /ws/detect<br/>持续收到小 chunk"]
    C --> D["StreamingWakewordDetector<br/>维护最近 1.5s 环形窗口"]
    D --> E["弱音增益<br/>target_rms=0.035, max_gain=18"]
    E --> F["Log-Mel 特征<br/>40 mel bins, 30ms window, 20ms hop"]
    F --> G["DS-CNN 三分类模型<br/>wake / unknown / silence"]
    G --> H["wake logit +1.55<br/>softmax 得到 base_score"]
    D --> I["短音分支<br/>截取 820ms 活跃片段再打分"]
    I --> J["short_score 受 base_score 和 max_boost 限制"]
    H --> K["final_score = max(base_score, gated_short_score)"]
    J --> K
    K --> L["后处理<br/>平滑 3 帧 + 连续命中 2 次 + 冷却 1200ms"]
    K --> M{"final_score >= 0.18<br/>短候选?"}
    L --> N{"触发阈值 0.85<br/>正式候选?"}
    M --> O["一次 ASR 二验"]
    N --> O
    O --> P["V5 文本 gate<br/>target-dominant + prompt echo 拒绝"]
    P --> Q["连续说话 guard<br/>必要时严格模式"]
    Q --> R{"最终接受?"}
    R -->|"是"| S["trigger=true<br/>唤醒成功"]
    R -->|"否"| T["trigger=false<br/>继续监听"]
```

可以把整条链路记成 5 层：

1. 音频层：收到 16 kHz mono PCM。
2. 声学模型层：1.5s 窗口转 log-mel，DS-CNN 输出 wake 分数。
3. 灵敏补强层：弱音增益、wake logit bias、短音分支。
4. 候选层：阈值、平滑、连续命中、冷却，把模型分数变成候选事件。
5. V5 保护层：一次 ASR 后做严格文本判断和连续说话保护。

## 5. 模型本体：音频如何变成 wake score

代码主路径：

```text
wakeword/features.py
wakeword/models/dscnn.py
wakeword/stream.py
wakeword/postprocess.py
```

### 5.1 输入窗口

推理时后端维护一个滚动缓冲区：

- 采样率：`16000`
- 单声道：`mono`
- 窗口长度：`1500ms`
- 样本点数：`24000`

每次收到新音频 chunk 后，把 chunk 放入缓冲区，再取最近 1.5 秒作为一次模型输入。

### 5.2 Log-Mel 特征

`LogMelExtractor` 把波形转换为 log-mel 特征：

| 参数 | 值 |
| --- | --- |
| n_mels | `40` |
| STFT window | `30ms` |
| hop | `20ms` |
| f_min | `20Hz` |
| f_max | `7600Hz` |
| normalize | `true` |

输出形状大致是：

```text
[B, 1, 40, 76]
```

直观理解：

```text
原始波形：一条随时间上下抖动的曲线
Log-Mel：一张时间 x 频率的声音纹理图
```

KWS 模型更容易从这张声音纹理图里识别 `Loona` 的发音形状。

### 5.3 DS-CNN 三分类模型

当前模型是轻量 DS-CNN：

```text
Input [B, 1, 40, T]
  -> Conv2d(1 -> 32, 3x3)
  -> BatchNorm + ReLU
  -> DepthwiseSeparableConv x 3
  -> AdaptiveAvgPool2d(1, 1)
  -> Linear(32 -> 3)
  -> logits [wake, unknown, silence]
```

推理时取 `wake` 类：

```text
wake_score = softmax(logits + wake_logit_bias)[wake]
```

当前 `wake_logit_bias=1.55`，作用是提高 Loona 类的敏感度。它不改模型权重，只在推理时对 wake 类 logit 加一个固定偏置。

## 6. 短音和弱音补强

当前版本为了保住短促、轻声的 `Loona`，有两个补强：

### 6.1 弱音增益

如果输入 RMS 低于目标值，会做有限放大：

```text
input_target_rms = 0.035
input_max_gain = 18.0
```

这不是无限放大。最高只放大到 `18x`，避免把纯底噪放得过大。

### 6.2 短音分支

很多真实唤醒很短，完整 1.5 秒窗口里可能大部分都是空白。短音分支会：

1. 在最近 1.5 秒里找能量最高的位置。
2. 截取约 `820ms` 活跃片段。
3. 把这个短片段居中补齐到 1.5 秒。
4. 用同一个 KWS 模型再打一次分。

短音分支不是无条件抬分，有保护限制：

```text
short_min_base_score = 0.06
short_max_boost = 0.28
```

含义：

- 基础分太低时，不信任短音分支。
- 短音分最多只能相对基础分补强 `0.28`。

最终模型分数：

```text
final_score = max(base_score, gated_short_score)
```

## 7. 后处理：从分数到候选

模型每次只输出一个分数，不能看到高分就立刻触发。`WakewordPostProcessor` 做三件事：

1. 平滑最近 `3` 次分数。
2. 要求连续 `2` 次命中。
3. 触发后冷却 `1200ms`。

当前正式触发阈值：

```text
threshold = 0.85
```

另有一个短候选阈值：

```text
short_candidate_threshold = 0.18
```

注意：`0.18` 不是最终唤醒阈值。它只是说“这个短音/弱音候选值得交给 ASR 看一眼”。最后能不能唤醒，还要过 ASR 和 V5 文本 gate。

## 8. ASR 二验：为什么 KWS 后还要识别文本

KWS 只判断声音形状像不像 `Loona`，它可能把连续说话里的某些片段打高分。所以当前系统在候选后做一次 ASR 二验：

```text
候选音频片段 -> faster-whisper tiny -> transcript -> 文本规则判断
```

当前 ASR 配置：

| 参数 | 值 |
| --- | --- |
| model | `tiny` |
| device | `cpu` |
| compute_type | `int8` |
| language | `en` |
| initial_prompt | `The wake word is Luna or Loona.` |
| timeout | `2500ms` |
| high_confidence_score | `1.1` |
| vad fallback | `false` |

候选通过 ASR 的基本条件：

1. ASR 没超时。
2. ASR 文本非空。
3. 文本不是 prompt echo。
4. 文本是目标主导的短文本。

## 9. V5-zero-latency 的核心

V5 这一版不改 KWS 模型，不改灵敏参数，不新增第二遍 ASR。

它只在“一次 ASR 已经拿到文本之后”做更严格的接受策略：

```mermaid
flowchart TD
    A["KWS 候选进入 ASR"] --> B["ASR 输出 transcript"]
    B --> C{"空文本或超时?"}
    C -->|"是"| X["拒绝"]
    C -->|"否"| D{"prompt echo?"}
    D -->|"是"| X
    D -->|"否"| E{"是否目标主导短文本?"}
    E -->|"否"| X
    E -->|"是"| F{"当前 guard 严格模式?"}
    F -->|"否"| Y["接受"]
    F -->|"是"| G{"是否更短更干净的目标词?"}
    G -->|"是"| Y
    G -->|"否"| X
```

### 9.1 接受哪些文本

普通模式接受目标主导短文本：

```text
loona
luna
runa
lona
hey loona
hi luna
露娜
鲁娜
路娜
卢娜
璐娜
```

严格模式更保守，仍接受：

```text
Luna.
Loona
Runa
露娜
```

但严格模式会拒绝礼貌前缀：

```text
hey loona
hi luna
```

### 9.2 拒绝哪些文本

拒绝 prompt echo：

```text
The wake word is Luna or Loona.
The wake word is Luna and Loona.
Luna or Loona
Luna and Loona
```

拒绝长句夹带：

```text
please say Luna
露娜过来
I talked about lunar calendar today
normal conversational speech
```

核心思想：

```text
不是“文本里包含 Luna 就通过”
而是“整段文本必须主要就是 Luna/Loona”
```

这能解决连续说话中的一类典型误唤醒：ASR 把普通人声或 prompt echo 识别成带 `Luna/Loona` 的长句。

## 10. 连续说话 guard

连续说话环境里，KWS 可能反复产生“有点像 Loona”的候选。V5 加了一个轻量状态机：

```mermaid
stateDiagram-v2
    [*] --> Normal: 初始
    Normal --> Normal: ASR 接受目标词
    Normal --> Counting: ASR 拒绝非目标候选
    Counting --> Counting: 30s 窗口内累计拒绝 < 3
    Counting --> Strict: 30s 内拒绝 >= 3
    Strict --> Strict: 60s 内继续严格文本二验
    Strict --> Normal: strict_until_ms 到期
    Strict --> Strict: 明确目标词仍可通过
```

具体参数：

```text
window_ms = 30000
rejection_threshold = 3
strict_duration_ms = 60000
```

会被计数的拒绝原因：

```text
no_target_match
prompt_echo
strict_target_not_dominant
```

严格模式只改变文本接受规则：

- 不改 KWS 模型分数。
- 不改主阈值 `0.85`。
- 不改短候选阈值 `0.18`。
- 不关闭短音分支。
- 不新增第二遍 ASR。

这就是它叫 `zero-latency` 的原因：它不增加新的模型推理等待，只是做字符串判断和状态判断。

## 11. 代码实现路径

新人从代码入手时，可以按下面顺序读：

### 11.1 服务入口

```text
scripts/frontend_demo.py
```

重点看：

- `create_app(...)`：创建 FastAPI 服务。
- `/api/status`：返回当前 checkpoint、阈值、ASR、guard 状态。
- `/ws/detect`：实时检测 WebSocket。
- `SpeechContextGuard`：连续说话保护状态机。
- `verify_frontend_candidate(...)`：把候选音频写成临时 wav，然后调用 ASR verifier。

### 11.2 流式 KWS

```text
wakeword/stream.py
```

重点看：

- `StreamingWakewordDetector.push(...)`
- 1.5 秒滚动窗口。
- 弱音增益。
- `base_score`。
- 短音分支 `short_score`。
- `final_score`。

### 11.3 特征

```text
wakeword/features.py
```

重点看：

- `LogMelExtractor`
- STFT
- mel filterbank
- log
- normalize

### 11.4 模型结构

```text
wakeword/models/dscnn.py
```

重点看：

- `DSCNN`
- `DepthwiseSeparableConv`
- 三分类输出

### 11.5 后处理

```text
wakeword/postprocess.py
```

重点看：

- `WakewordPostProcessor.update(...)`
- 平滑
- 连续命中
- 冷却

### 11.6 ASR 文本 gate

```text
wakeword/asr_verifier.py
```

重点看：

- `TargetPronunciationMatcher.matches_target_dominant(...)`
- `looks_like_prompt_echo(...)`
- `verify_candidate(...)`

## 12. 运行纯唤醒版本

在项目根目录运行：

```bash
.venv/bin/python scripts/frontend_demo.py \
  --runtime_version V5-zero-latency-kws-only \
  --config reports/v4_short_recovery_micro_20260601_165000/config.yaml \
  --checkpoint models/checkpoints/v4_short_recovery_micro_20260601_165000/best.pt \
  --threshold 0.85 \
  --wake_logit_bias 1.55 \
  --input_target_rms 0.035 \
  --input_max_gain 18 \
  --frontend_cooldown_ms 1200 \
  --short_candidate_threshold 0.18 \
  --short_candidate_cooldown_ms 1200 \
  --enable_short_audio_branch \
  --short_audio_window_ms 820 \
  --short_audio_target_rms 0.035 \
  --short_audio_max_gain 18 \
  --short_min_base_score 0.060 \
  --short_max_boost 0.28 \
  --enable_asr_verifier \
  --disable_asr_vad_fallback \
  --asr_model tiny \
  --asr_device cpu \
  --asr_compute_type int8 \
  --asr_language en \
  --asr_initial_prompt "The wake word is Luna or Loona." \
  --asr_timeout_ms 2500 \
  --asr_high_confidence_score 1.1 \
  --recording_dir data/recordings/frontend_demo \
  --host 127.0.0.1 \
  --port 7860
```

检查状态：

```bash
curl -s http://127.0.0.1:7860/api/status | python3 -m json.tool
```

应该重点确认：

```text
runtime_version = V5-zero-latency-kws-only
checkpoint = models/checkpoints/v4_short_recovery_micro_20260601_165000/best.pt
denoise.enabled = false
threshold = 0.85
short_candidate_threshold = 0.18
input_max_gain = 18.0
wake_logit_bias = 1.55
speech_context_guard.enabled = true
```

## 13. 测试与验收

### 13.1 单元测试

重点测试：

```bash
.venv/bin/python -m pytest tests/test_asr_verifier.py tests/test_frontend_demo.py -q
```

覆盖内容：

- `Luna.`、`Loona`、`Runa`、`露娜` 应接受。
- `hey loona` 普通模式接受，严格模式拒绝。
- `The wake word is Luna or Loona.` 应拒绝为 `prompt_echo`。
- `I talked about lunar calendar today` 应拒绝为 `no_target_match`。
- 30 秒内 3 次非目标拒绝后，guard 进入 60 秒严格模式。

### 13.2 人工前端测试

目标：

```text
连续人声误唤醒：从约 1 次 / 2 min 降到 <= 1 次 / 5 min
正常 Loona：不能明显低于 C7 baseline
弱音/短音 Loona：不能明显低于 C7 baseline
```

建议流程：

1. 连续说不含 Loona 的普通话或英文 5 分钟。
2. 记录最终 accepted false wake 次数，目标 `<= 1`。
3. 正常说 `Loona` 10 次。
4. 弱音/短促说 `Loona` 10 次。
5. 保存误唤醒、漏唤醒和成功样本到 `data/recordings/frontend_demo/`。

### 13.3 常见事件原因

| reason | 含义 |
| --- | --- |
| `target_match` | ASR 文本是目标主导短文本，接受 |
| `prompt_echo` | ASR 复读了提示词或类似 `Luna or Loona`，拒绝 |
| `no_target_match` | ASR 文本不是目标词，拒绝 |
| `strict_target_not_dominant` | 严格模式下文本不够干净，拒绝 |
| `timeout` | ASR 超时，拒绝 |
| `empty_transcript` | ASR 没识别出文本，拒绝 |

## 14. 新人最容易混淆的点

### 14.1 V5 不是新训练权重

当前最新训练权重是：

```text
models/checkpoints/v4_short_recovery_micro_20260601_165000/best.pt
```

V5-zero-latency 是运行时策略。它复用这个 checkpoint。

### 14.2 `0.18` 不是唤醒阈值

`short_candidate_threshold=0.18` 只是让短音/弱音候选进入 ASR 二验。最终是否唤醒仍要满足 ASR 文本 gate。

### 14.3 ASR 不是越宽松越好

老规则里“包含 Luna/Loona 就通过”会误接长句和 prompt echo。V5 改成 target-dominant，要求整段文本主要就是目标词。

### 14.4 严格模式不等于降低灵敏度

连续说话 guard 不动 KWS 分数和阈值。它只是在连续出现非目标候选时，临时要求 ASR 文本更干净。

### 14.5 `denoise.enabled=false` 是纯唤醒版本的正常状态

本文讲的是纯 KWS 唤醒。看到 `denoise.enabled=false` 不代表服务异常，反而说明没有混入降噪链路。

## 15. 后续迭代方向

V5-zero-latency 是第一阶段，优点是实现快、不增加等待、不牺牲当前灵敏参数。

如果它还达不到 `<= 1 次 / 5 min`，下一阶段再考虑：

1. 只对高风险候选加第二遍 ASR，普通清晰候选仍不加等待。
2. 从连续说话误唤醒中挖 hard negative。
3. 基于 `v4_short_recovery_micro_20260601_165000/best.pt` 做保守回滚训练。
4. 推广前必须确认短音/弱音 Loona 召回没有明显下降。

推广标准建议：

```text
连续人声 false accept <= 12/hour
内部推广目标 <= 10/hour
短音/弱音 Loona accepted count 不明显低于 C7 baseline
prompt echo false accept = 0
灵敏度参数不变
```
