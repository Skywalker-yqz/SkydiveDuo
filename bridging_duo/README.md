# Shared language model and checkpoint loading / 共享语言模型与权重加载

[backbone.py](backbone.py) implements frozen projections, grouped-query attention, partial RoPE and the gated delta rule. The speech branches exchange activations at specific projections. Each stream keeps its own convolution state, recurrent memory and attention cache even when two streams share weights. The core operators support gradients through their inputs. Inference helpers disable gradients.

[backbone.py](backbone.py) 实现冻结投影、分组查询注意力、部分旋转位置编码与门控增量规则。语音分支在指定的投影位置交换激活。即使两个流共享权重，各自仍保留独立的卷积状态、递归记忆和注意力缓存。核心算子允许梯度通过输入传播，推理辅助函数会关闭梯度。

For the [task-specific setup and live connection checks](../BRIDGES.md), use `bridge` from the code root. [shards.py](shards.py) validates local shard paths and reads the requested tensors from the index. [bridge.py](bridge.py) checks the external architecture and provides optional CPU interventions.

请在代码根目录使用 `bridge`，参见[各任务的准备步骤与连接测试](../BRIDGES.md)。[shards.py](shards.py) 校验本地分片路径并按索引精确加载指定张量。[bridge.py](bridge.py) 检查外部架构并提供可选的 CPU 切桥实验。

## Local directories / 本地目录

Set these variables in the shell used for the examples. Only set the ones your task needs. For inference and scoring, explicit command-line paths take precedence over environment variables. The frontend diagnostic loads a model only with an explicit path. The code reads trusted local files and never downloads weights automatically.

在运行示例的终端中，按任务需要设置下列变量。推理和打分时，显式命令行路径优先于环境变量。前端自检仅在显式指定路径时加载模型。代码读取可信的本地文件，不会自行搜索机器或自动下载权重。

```bash
export DUO_LANGUAGE=local/language-export
export DUO_RECOGNIZER=local/recognizer
export DUO_VOICE=local/Step-Audio-EditX
```

| Entry point / 入口 | Companion checkpoint / 配套权重 | Additional files / 需另备 |
|---|---|---|
| [Acoustic encoder / 声学编码器](speech/README.md) | `Bridging DUO` | None / 无 |
| [Audio MoT](speech/README.md) | `Bridging DUO-AudioMoT` | `DUO_LANGUAGE`. For WAV input also supply the [audio tower](frontend/README.md) from `DUO_RECOGNIZER` / WAV 输入还需 `DUO_RECOGNIZER` 音频塔 |
| [Duplex / 双工](speech/README.md) | `Bridging DUO` | `DUO_LANGUAGE` |
| [Render or score / 发声或音码打分](editx/README.md) | `Bridging DUO-EditX` | `DUO_LANGUAGE` and `DUO_VOICE` |
| [Speech reply or joint scoring from WAV / 语音回复或从波形联合打分](evaluation/README.md) | `Bridging DUO-EditX` | `DUO_LANGUAGE`, `DUO_RECOGNIZER` and `DUO_VOICE` |

- `DUO_LANGUAGE` is the 64-layer, width-5,120 groupwise 8-bit export of `Qwen/Qwen3.8-27B`. Expect `embed_norm_head.safetensors`, `layer_00.safetensors` through `layer_63.safetensors` and `tokenizer.json`. A blockwise signed Hadamard transform rotates groups of 128 channels. The quantizer reads high bits of each eight-bit code and applies the matching lookup table and group scale.
- `DUO_LANGUAGE` 是 `Qwen/Qwen3.8-27B` 的 64 层、宽度 5,120 的分组量化导出版本。目录应包含 `embed_norm_head.safetensors`、`layer_00.safetensors` 至 `layer_63.safetensors` 及 `tokenizer.json`。带符号哈达玛变换每组旋转 128 个通道。量化算子读取每个八位码的高位，使用对应的查找表与组缩放系数。
- `DUO_RECOGNIZER` is the matching 15B recognition model. The full recognition path requires `config.json` with expert selection, `tokenizer.json`, `model.safetensors.index.json` and all referenced thinker and audio shards. `DUO_VOICE` requires `model-00001.safetensors` and `tokenizer.model` from `stepfun-ai/Step-Audio-EditX`.
- `DUO_RECOGNIZER` 对应配套 15B 识别基座。完整识别路径需要含专家选择信息的 `config.json`、`tokenizer.json`、`model.safetensors.index.json` 以及索引指向的推理和音频分片。`DUO_VOICE` 需要 `stepfun-ai/Step-Audio-EditX` 的 `model-00001.safetensors` 和 `tokenizer.model`。

The experimental dense loader accepts compatible indexed Hugging Face SafeTensors with `model.` or `model.language_model.` layer names and a separate `lm_head.weight`. It casts the embedding and output head to BF16. Dense weights bypass quantized precision selection. The architecture and token IDs must still match. The original 18-shard BF16 export passed 64-layer Audio MoT and Bridging DUO forward checks as well as EditX listening and voice scoring with synthetic inputs. These checks do not establish parity with the quantized export.

实验性稠密加载器支持按 Hugging Face 索引分片的兼容 SafeTensors，层名前缀为 `model.` 或 `model.language_model.`，输出头为单独的 `lm_head.weight`。加载器将嵌入与输出头转为 BF16。稠密权重跳过量化位宽选择，架构和词元 ID 仍须匹配。原版 18 个 BF16 分片已用合成输入通过 Audio MoT 和 Bridging DUO 的 64 层前向，以及 EditX 听入和发声打分测试。尚未验证其与量化导出数值等价。

## Integrity and memory / 校验与内存

[verify.py](verify.py) pins each manifest to this code revision and checks each asset’s SHA-256 digest, tensor count, dtype, stored value count and the Bridging DUO Mel filter bank. Use `--headers-only` for a quicker layout check without SHA-256. Add `--strict` to reject extra files, subdirectories and links inside selected checkpoint directories. Verify the external bases separately using the digests in the corresponding model README.

[verify.py](verify.py) 核对本版代码固定的清单摘要，并检查各文件的 SHA-256、张量数量、数据类型、存储数值总数和 Bridging DUO 的 Mel 滤波器。使用 `--headers-only` 快速检查结构时，会跳过 SHA-256。追加 `--strict` 可拒绝选中权重目录内的额外文件、子目录和链接。外部基座请按相应模型 README 中的摘要单独核验。

Language layers load on demand by default. Repeated decoding may spend most of its time reading and unpacking weights. The speech modules offer `cache_parent()` for the compressed weights. The EditX tools offer `--resident` to expand and retain the eight-bit projections in BF16. Allow roughly 55 GB for those language weights alone, plus model branches, temporary buffers and session state. Use short utterances first.

默认按需读取语言层。多步解码时，读取和展开权重可能占用大部分时间。语音模块提供 `cache_parent()` 缓存压缩权重。EditX 工具提供 `--resident`，将八位投影展开为 BF16 并常驻内存。仅语言权重就需要约 55 GB，另需分支模型、临时缓冲与会话状态的空间。建议先用短音频测试。
