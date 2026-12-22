# Audio and joint likelihood / 音频与联合似然

This module scores local DuoCodec sequences with the [Bridging DUO-EditX five-tower model](../editx/README.md). Each row represents one utterance. The scorer conditions on previous codes and the optional prompt, then predicts the next code. It prints aggregate statistics only. A waveform decoder is unnecessary.

本模块使用 [Bridging DUO-EditX 五塔模型](../editx/README.md)为本地 DuoCodec 序列打分，每行代表一段语音。打分时根据前面的音码和可选提示预测下一个码。程序仅输出汇总统计，无需波形解码器。

## Continuation / 续写

Run from the code repository root with [local model paths](../README.md) set. This example creates a synthetic record and validates it without loading a model. Scoring then conditions on five codes and predicts the remaining five. The last command runs metric tests without any model files.

设置好[本地模型路径](../README.md)后，在代码仓库根目录运行下例。示例构造一条合成记录并先做无权重校验，再用前五个音码作条件，给后五个码打分。最后一条命令无需模型文件即可测试指标计算。

```bash
printf '%s\n' '{"codes":[12,13,1050,1051,1052,14,15,1053,1054,1055],"prefix_length":5}' > example.jsonl
python -m bridging_duo evaluate example.jsonl --validate-only
python -m bridging_duo.evaluation "../Model/Bridging DUO-EditX" example.jsonl \
  --parent "$DUO_LANGUAGE" --editx "$DUO_VOICE" --full
python -m unittest -v bridging_duo.evaluation.test_metrics
```

`bridging-duo evaluate` accepts the same options after installation. `--validate-only` checks the entire file, code phases, field names and WAV headers before any weights load. It reports counts only. It cannot check tokenizer limits or score quality. Use unique keys and only the fields below. Write to a new JSON file with `--output FILE` or read JSON on stdout.

安装后 `bridging-duo evaluate` 支持同样的参数。`--validate-only` 在加载权重前检查整份文件、音码相位、字段名及 WAV 文件头，只返回计数，无法判断分词后的长度和质量分数。键名须唯一，字段限于下表。默认向标准输出写 JSON，也可用 `--output FILE` 新建文件。

Use raw IDs without the 65,536 vocabulary offset. Each group starts with two linguistic IDs in `0..1023` followed by three acoustic IDs in `1024..5119`. The scorer maintains the phase across the prefix boundary. The paired acoustic outputs from `Bridging DUO-AudioMoT` use a different format.

使用未加 65,536 词表偏移量的原始 ID。每组先放两个 `0..1023` 范围内的语言码，再放三个 `1024..5119` 范围内的声学码。程序跨前缀边界保留相位。`Bridging DUO-AudioMoT` 输出的成对声学码使用另一种格式。

| JSONL field / 字段 | Meaning / 含义 |
|---|---|
| `codes` | Required nonempty list, including any prefix / 必填非空数组，包含前缀 |
| `prefix_length` | Number of unscored leading codes. Default 0. Leave at least one target. / 前面跳过打分的码数，默认 0，须保留至少一个目标码 |
| `text` | Reply plan. Omit for zero-text continuation. / 回复规划，零文本续写时省略 |
| `include_text` | Pass the plan to the voice prompt, default true. Setting false keeps L2 features. / 是否显式传入发声提示，默认开启，关闭时保留 L2 特征 |
| `reference` | Optional prior voice codes, at least 25. Use only earlier speech. / 可选历史音色参考，至少 25 个码，只取此前语音 |
| `system`, `instruction` | Optional strings for the rendering prompt / 可选发声系统提示和指令 |
| `wav`, `history` | Joint mode with a user WAV and optional prior turn pairs / 联合模式下的用户 WAV 和可选历史问答对 |
| `text_nats` | Alternative to `wav` in joint mode. Supply the summed reference plan loss in natural logarithms, including its end marker. / 联合模式下可用此项替代 `wav`，填写包含终止标记的参考规划负对数似然总和，使用自然对数 |

## Joint scoring / 联合评测

Use `--joint` with an entire reply and its nonempty `text`. Provide either the user's `wav` or the precomputed `text_nats` for that same turn. Each WAV path must be relative to the JSONL directory or to the directory specified with `--wav-root DIR`. Parent traversal and links outside that directory are rejected. The following schema example assumes a local mono 16 kHz PCM16 file. Replace the illustrative target with the actual reply codes. The online calculation of the text term allows 160 tokens including the end marker by default. Set `--max-tokens N` to change this limit.

使用 `--joint` 时请提供完整回复及非空的 `text`。用户输入 `wav` 和同一轮预先计算的 `text_nats` 二选一。WAV 必须使用相对于 JSONL 所在目录或 `--wav-root DIR` 指定目录的路径。拒绝向上跳转和指向目录外的链接。下例假定存在本地 16 kHz 单声道 PCM16 文件。实际评测请将示例目标替换为对应回复的真实音码。现场计算的文本项默认最多支持 160 个词元，含终止标记。可通过 `--max-tokens N` 调整。

```bash
printf '%s\n' '{"wav":"question.wav","history":[["您好。","你好！"]],"text":"你好。","codes":[12,13,1050,1051,1052,14,15,1053,1054,1055]}' > joint.jsonl
python -m bridging_duo.evaluation "../Model/Bridging DUO-EditX" joint.jsonl \
  --parent "$DUO_LANGUAGE" --editx "$DUO_VOICE" --joint --recognizer "$DUO_RECOGNIZER"
```

Omit `--recognizer` when every row uses `text_nats`. For a high-memory accelerator, add `--device cuda:0 --resident`. The calculation shares one language backbone between the listener and the renderer. The WAV path uses the offline schedule and missing-speaker embedding described in the Bridging DUO-EditX guide.

若每行都提供 `text_nats`，可省略 `--recognizer`。大显存加速器可加 `--device cuda:0 --resident`，听入和发声共用同一份语言基座。WAV 路径采用 Bridging DUO-EditX 说明中的离线调度与声纹缺失嵌入。

## Interpretation / 指标口径

- `codec_nll` normalizes over all 5,120 audio codes. `top1` is the fraction correct under this vocabulary. `linguistic_nll` and `acoustic_nll` separately normalize over their 1,024 and 4,096 valid classes. `--full` adds `full_nll` over all 74,752 tokens. Each perplexity is the exponential of the corresponding mean loss.
- `codec_nll` 在全部 5,120 个音码上归一化，`top1` 是该词表下的正确率，以小数表示。`linguistic_nll` 与 `acoustic_nll` 分别在 1,024 和 4,096 个有效类别上归一化。`--full` 增加全词表 74,752 个词元上的 `full_nll`。各困惑度为相应平均损失的指数。
- `joint_ppl = exp((sum(text_nats) + sum(codec_nats)) / sum(scored_VQ_tokens))`. Accumulate raw losses before division. The paper's 4.04 uses a teacher-forced reference text plan and prior assistant voice reference. It measures the joint score of that plan and the audio. The 5.52 result evaluates audio continuation after a prefix without a text plan or target speaker embedding. Keep these protocols separate.
- 联合指标先累加两部分损失，再除以目标音码总数并取指数。论文的 4.04 使用教师强制的参考文本规划和历史助手音色参考，衡量该规划与音频的联合得分。5.52 对应给出音频前缀后的续写，不提供文本规划或目标声纹。两种条件应分开评测。

The metric tests verify arithmetic on known totals. Synthetic records and the simplified prompt and speaker handling do not reproduce the original benchmark.

指标单测用已知汇总量验证计算公式。合成记录与简化的提示和声纹处理不能复现原始基准成绩。
