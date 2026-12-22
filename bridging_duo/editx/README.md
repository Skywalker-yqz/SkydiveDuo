# Bridging DUO-EditX speech dialogue / 五塔语音对话

Section 4.3 connects a frozen recognizer R to a listening tower A, two language histories L1 and L2, and a frozen voice model V. The companion `Bridging DUO-EditX` checkpoint combines the listening and voice branches. It contains the learned interfaces, the A tower and control heads. See the [external file list](../README.md) before running a model.

第 4.3 节将冻结识别器 R、听入塔 A、两路语言历史 L1 与 L2 以及冻结发声模型 V 连接起来。配套 `Bridging DUO-EditX` 权重合并了 听入与发声分支，包含已学习的接口、A 塔及控制头。运行前请参阅[外部文件清单](../README.md)。

## Run from the code repository root / 从代码仓库根目录运行

Set `DUO_LANGUAGE` and `DUO_VOICE` to the local language and voice model directories. To generate codes from a short plan, run the first command. For a reply to your own 16 kHz mono PCM16 WAV, set `DUO_RECOGNIZER` and run the second command. The examples use short output budgets to check the forward pass.

将 `DUO_LANGUAGE` 和 `DUO_VOICE` 分别设为本地语言与发声模型目录。第一条命令从简短文本生成音码。若要根据自己的 16 kHz 单声道 PCM16 WAV 生成回复，请再设置 `DUO_RECOGNIZER`，运行第二条命令。示例使用较短的输出预算检查前向过程。

```bash
python -m bridging_duo.editx "../Model/Bridging DUO-EditX" \
  --parent "$DUO_LANGUAGE" --editx "$DUO_VOICE" --text "你好。" --steps 10

python -m bridging_duo.editx "../Model/Bridging DUO-EditX" \
  --parent "$DUO_LANGUAGE" --editx "$DUO_VOICE" --recognizer "$DUO_RECOGNIZER" \
  --wav question.wav --max-tokens 16 --steps 50
```

The result is a JSON object with `text` and `codes`. For WAV input it also reports the plan length, the listening gate probability and `text_nats` (null for greedy generation). An empty reply produces no audio codes. The gate is reported for analysis. This offline example does not wait for a live turn boundary.

结果是含 `text` 和 `codes` 的 JSON 对象。WAV 输入还会返回规划长度、听入门控概率和 `text_nats`（贪心生成时为 null）。空回复不输出音码。门控值用于分析，离线示例不会等待实时轮次边界。

- `--device cuda:0` selects an accelerator. The default is CPU. Add `--resident` on a large-memory device to share one expanded language backbone across planning and rendering. On-demand loading is much slower for repeated steps.
- `--device cuda:0` 选择加速器，默认使用 CPU。大内存设备可以追加 `--resident`，让规划和发声共用一份展开后的语言基座。按需加载在多步解码时较慢。
- `--prefix` reads a local JSON list of raw DuoCodec IDs. Omit `--text` and `--wav` to continue the prefix alone. The total `--steps` includes the prefix and must exceed its length. Five codes span 120 ms. Two IDs in `0..1023` precede three in `1024..5119`. Use a multiple of five for complete frames. A matching external decoder converts codes to a waveform.
- `--prefix` 读取本地 JSON 数组中的原始 DuoCodec ID。省略 `--text` 和 `--wav` 即可仅依据前缀续写。总步数 `--steps` 包含前缀且必须大于前缀长度。每五个码覆盖 120 毫秒，前两个在 `0..1023`，后三个在 `1024..5119`。若需完整帧，请使用五的倍数。音码转波形需要外部配套解码器。
- For WAV input, `--mute-l1` suppresses decoded L1 text feedback. `--cut-bridge` disables L1→L2 but retains L2→L1. Compare runs with the same input, prompts and budget.
- 对 WAV 输入，`--mute-l1` 关闭 L1 解码文本的回填，`--cut-bridge` 切断 L1→L2 并保留反向连接。比较时请保持输入、提示词和预算一致。

## Inputs and controls / 输入与参数

After installation, `bridging-duo editx` accepts the same arguments as the module command above. Explicit paths override `DUO_LANGUAGE`, `DUO_RECOGNIZER` and `DUO_VOICE`. The text, text file and WAV options are mutually exclusive. To use a prefix alone, leave all three unset. The command requires a source or a prefix.

安装后可用 `bridging-duo editx` 代替上面的模块命令。显式路径优先于 `DUO_LANGUAGE`、`DUO_RECOGNIZER` 和 `DUO_VOICE`。直接文本、文本文件与 WAV 三种输入互斥，仅用前缀时可全部省略。至少应提供一个输入来源或音码前缀。

| Option / 参数 | Meaning / 含义 |
|---|---|
| `--text-file FILE` | UTF-8 plan. Use this for text that should stay out of shell history. / 读取 UTF-8 规划文本，避免原文出现在终端命令历史中。 |
| `--history FILE` | WAV mode only. JSON pairs such as `[["Hello", "Hi"]]`. / 仅 WAV 模式使用的历史问答对数组。 |
| `--reference FILE` | JSON array of earlier voice codes. It conditions the voice independently of the prefix. / 历史音色参考码的 JSON 数组，独立于续写前缀。 |
| `--instruction TEXT` | Rendering instruction / 发声指令 |
| `--no-voice-text` | Withhold explicit voice text while keeping L2 features / 保留 L2 特征，关闭显式文本提示 |
| `--max-tokens N` | WAV plan budget, default 64 / WAV 规划长度上限，默认 64 |
| `--steps N` | Total audio code count, default 50 / 总音码数，默认 50 |
| `--output FILE` | Create a new JSON file. The parent directory must exist. / 新建 JSON 输出文件，父目录须存在。 |

```bash
mkdir -p local outputs
printf '%s\n' '[12,13,1050,1051,1052]' > local/prefix.json
bridging-duo editx "../Model/Bridging DUO-EditX" --prefix local/prefix.json \
  --steps 10 --output outputs/continuation.json
```

## Architecture and API / 架构与接口

| Module / 模块 | Computation / 计算 |
|---|---|
| [recognition.py](recognition.py) | The frozen 36-layer recognizer packs three 80 ms frontend frames into one 240 ms step. R→A is active, A→R is disabled. / 冻结的 36 层识别器每步打包三个 80 毫秒前端帧。开启 R→A，关闭 A→R。 |
| [hearing.py](hearing.py) | A↔L1 and L1↔L2 exchange activations. The two language streams share 64 layers and keep separate histories. / A↔L1 与 L1↔L2 交换激活。两路语言流共用 64 层，分别维护历史。 |
| [dialogue.py](dialogue.py) | `plan` accepts `history=[(user, assistant), ...]`. Supplying `target` switches to teacher forcing and returns the summed plan NLL including the end marker. / `plan` 接收历史问答对。指定 `target` 后使用教师强制，返回包含终止标记的规划负对数似然总和。 |
| [language.py](language.py) | Shared language embeddings, projections and special listen/continue slots / 共享语言嵌入、投影和听入或续写专用槽 |
| [voice.py](voice.py) | Sixteen L2→V links couple every fourth language layer to every second voice layer at the QKV, attention output and two feed-forward projections. / 16 条 L2→V 桥每隔四个语言层和两个发声层连接一次，作用于 QKV、注意力输出和两处前馈投影。 |

The renderer recomputes L2 features from the plan. Each ten-code block advances by at most two text tokens, followed by continuation slots after the end marker. The voice prompt also receives the plan by default. Pass `include_text=False` to remove this explicit input while retaining continuous L2 features. `reference` accepts a prior speaker's DuoCodec sequence of at least 25 codes and uses at most the first 200.

发声模块按文本规划重新计算 L2 特征。每十个音码最多推进两个文本词元，终止标记后使用续写槽。默认也把规划文本传给发声提示。设 `include_text=False` 可移除这条显式输入，同时保留连续 L2 特征。`reference` 接收至少 25 个码的历史说话人 DuoCodec 序列，最多取前 200 个。

```python
import os
from bridging_duo.editx.voice import Voice

voice = Voice("../Model/Bridging DUO-EditX", os.environ["DUO_LANGUAGE"], os.environ["DUO_VOICE"])
prefix = [12, 13, 1050, 1051, 1052]
codes = voice.generate(steps=15, prefix_codes=prefix)
scores = voice.score_with_heads(codes)
assert scores["logits"].shape == (15, 5120)
assert scores["eos_v_logits"].shape == (15,)
assert scores["eos_t_logits"].shape == (2,)
assert scores["gate_t_logits"].shape == (2, 2)
```

`voice.score(codes)` returns the audio logits alone. `voice.score_with_heads(codes)` also returns the raw stopping and gate logits in the same teacher-forced pass. Both methods accept the same prompt arguments as generation. Reuse the original prompt when scoring a generated sequence. Set `full=True` to score the entire vocabulary. For `N` codes, including the prefix, there are `K = (N + 9) // 10` language anchors. All outputs are FP32.

`voice.score(codes)` 仅返回音码 logits。`voice.score_with_heads(codes)` 在同一次教师强制前向中，还返回停声与门控头的原始 logits。两者均支持生成时使用的提示参数，给已生成的序列打分时应传入相同提示。设置 `full=True` 可使用完整词表。含前缀共 `N` 个音码时，语言锚点数为 `K = (N + 9) // 10`。所有输出均为 FP32。

| Key / 键名 | Shape / 形状 | Alignment / 对齐方式 |
|---|---|---|
| `logits` | `[N, 5120]` or `[N, 74752]` | One prediction per target code, starting at the last prompt token / 每个目标码一行，从提示末词元开始预测 |
| `eos_v_logits` | `[N]` | Voice stop score at the same positions as `logits` / 发声端停声分数，与音码预测逐行对齐 |
| `eos_t_logits` | `[K]` | Language stop score at each block's final language slot / 每块最后一个语言槽的语言端停声分数 |
| `gate_t_logits` | `[K, 2]` | Two gate scores at each language anchor / 每个语言锚点的两个门控分数 |

This implementation uses a simple offline turn schedule, neutral prompts and greedy fixed-length decoding. The CLI uses the learned missing-speaker embedding. At the Python level, `plan` accepts optional aligned `cam` features of shape `[chunks, 1024]`. The renderer allows at most 960 codes, 512 language slots and 1,280 voice positions including prompt overhead. It does not implement live interruption, a speaker feature extractor or automatic stopping from the learned heads. See [evaluation](../evaluation/README.md) for teacher-forced likelihoods.

此实现使用简化的离线轮次调度、通用提示词及固定长度贪心解码。命令行使用模型学到的声纹缺失嵌入。Python 接口 `plan` 可传入形状为 `[chunks, 1024]` 的对齐 `cam` 特征。发声模块最多接收 960 个音码、512 个语言槽和含提示词在内的 1,280 个发声位置。示例未实现实时打断、声纹特征提取或依据已训练输出头自动停声。教师强制似然见[评测模块](../evaluation/README.md)。
