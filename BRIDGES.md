# Connecting the frozen models / 接入冻结基座

Start in the code directory with the [environment set up](ENVIRONMENT.md). Keep the three checkpoints under `../Model` and the external models in separate local directories. A checkpoint supplies the learned bridge projections and task-specific branches. At each coupled layer the code reads a frozen projection, computes a residual from another stream and adds it to the destination activation. Keep the weights separate at runtime. There is no adapter merge step.

按[安装说明](ENVIRONMENT.md)配置好环境后，从代码根目录开始。将三组权重放在 `../Model` 中，外部基座分别放在其他本地目录。配套权重提供学习到的桥接投影与任务分支。每个耦合层读取冻结投影，用另一条流的特征计算残差，再加到目标激活上。运行时各组权重保持独立，无需合并适配器。

## 1. Select a route / 选择运行路径

| `bridge --task` | Checkpoint / 配套权重 | External inputs / 外部模型 | Next step / 接下来运行 |
|---|---|---|---|
| `encoder` | Bridging DUO | None / 无 | `speech encoder` |
| `duplex` | Bridging DUO | `DUO_LANGUAGE` | `speech duplex` or `speech probe` / 全层检查或门控探测 |
| `features` | Bridging DUO-AudioMoT | `DUO_LANGUAGE` | `speech asr --features local/aut.npy` with compatible 80 ms features / 使用匹配的特征 |
| `tts` | Bridging DUO-AudioMoT | `DUO_LANGUAGE` | `speech tts` |
| `asr` | Bridging DUO-AudioMoT | `DUO_LANGUAGE` + `DUO_RECOGNIZER` audio tower / 音频塔 | `speech asr` |
| `render` | Bridging DUO-EditX | `DUO_LANGUAGE` + `DUO_VOICE` | `editx` with text or a code prefix, or code scoring / 文本发声、音码续写或打分 |
| `reply` | Bridging DUO-EditX | `DUO_LANGUAGE` + `DUO_VOICE` + `DUO_RECOGNIZER` recognizer / 识别器 | `editx --wav` or joint scoring with WAV rows / 波形输入或含波形的联合打分 |

### Start with Bridging DUO / 从主模型开始

The first two checks need only the bundled encoder and companion files. For the last two, point `DUO_LANGUAGE` to a local copy of [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) with the original indexed BF16 shards and tokenizer. Alternatively point it to the reference groupwise 8-bit export if available. Keep the formats in separate directories. The loader selects the quantized export when it finds `embed_norm_head.safetensors`.

前两条检查只需主模型包。运行后两条时，将 `DUO_LANGUAGE` 指向包含原版 BF16 索引分片与分词器的 [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) 本地目录。若具备参考分组量化导出，也可指向该目录。两种格式请分目录保存。加载器检测到 `embed_norm_head.safetensors` 时优先使用量化版本。

```bash
export MODELS=../Model
bridging-duo bridge "$MODELS" --task encoder
bridging-duo speech encoder "$MODELS/Bridging DUO"
export DUO_LANGUAGE=local/Qwen3.8-27B
bridging-duo bridge "$MODELS" --task duplex
bridging-duo speech duplex "$MODELS/Bridging DUO"
```

Expect one 2,048-dimensional acoustic frame, then 64 layers with finite outputs and shapes `codes=[5,5120]`, `gate=[5]` and `reply=[5,4]`. Add `--device cuda:0` to the speech commands for a compatible accelerator. A quiet gate can produce zero codes in `speech probe`.

预期先得到一帧 2,048 维声学特征，再通过 64 层前向，输出均为有限值，形状为 `codes=[5,5120]`、`gate=[5]` 和 `reply=[5,4]`。兼容加速器可在语音命令后添加 `--device cuda:0`。运行 `speech probe` 时，静音门控可能使输出音码为空。

### Additional branches / 扩展运行路径

Run only the checks for the models you have. Explicit `--parent`, `--recognizer` and `--editx` paths override the respective environment variables. `bridge` takes the collection root. Inference takes the selected checkpoint directory. Replace the relative path examples with trusted local exports.

按已有基座选择检查项。显式指定的 `--parent`、`--recognizer` 和 `--editx` 优先于对应环境变量。`bridge` 接收整个权重仓库的根目录，推理时则传入单个权重目录。请将示例相对路径替换为可信的本地导出目录。

```bash
bridging-duo bridge "$MODELS" --task tts
bridging-duo speech tts "$MODELS/Bridging DUO-AudioMoT" --text "Hello" --max-ticks 4
export DUO_VOICE=local/Step-Audio-EditX
bridging-duo bridge "$MODELS" --task render
bridging-duo editx "$MODELS/Bridging DUO-EditX" --text "Hello" --steps 10
export DUO_RECOGNIZER=local/recognizer
bridging-duo bridge "$MODELS" --task asr
bridging-duo bridge "$MODELS" --task reply
```

## 2. Match files to interfaces / 核对文件和接口

- **Language L, `DUO_LANGUAGE`.** For text, supply `tokenizer.json`. The 64-layer, width-5,120 language model needs either an indexed BF16 export (`model.safetensors.index.json` with its shards) or the quantized head file plus `layer_00.safetensors` through `layer_63.safetensors`. The original BF16 distribution bypasses language quantization. Bit settings still apply to quantized speech projections. Use the quantized export for reference bit settings.
- **语言端 `DUO_LANGUAGE`。** 文本处理需提供 `tokenizer.json`。64 层、宽度 5,120 的语言基座还需 BF16 的 `model.safetensors.index.json` 及其分片，或量化的头部文件和 `layer_00.safetensors` 至 `layer_63.safetensors`。原版 BF16 路径跳过语言量化，语音投影仍按相应位宽运行。需要参考量化配置时请使用量化版本。
- **Acoustics and recognition, `DUO_RECOGNIZER`.** Audio MoT uses the `thinker.audio_tower.` weights from the matching 15B recognition model. EditX also needs the audio adapter, token embedding, 36 pruned recognizer layers, `config.json` with expert selection and `tokenizer.json`. Access to that export may be limited. With no matching recognizer, use an existing text plan or code prefix for EditX. For Audio MoT, use TTS or pass compatible `[T,2048]` features to [the Python API](bridging_duo/speech/audio.py). Bridging DUO features use a different clock and encoder.
- **声学与识别端 `DUO_RECOGNIZER`。** Audio MoT 读取配套 15B 识别基座中的 `thinker.audio_tower.` 分片。EditX 还需音频适配器、词嵌入、36 层裁剪后的识别器、含专家选择信息的 `config.json` 和 `tokenizer.json`。该导出的获取可能受限。缺少匹配识别器时，EditX 可用现成文本规划或音码前缀。Audio MoT 可运行 TTS，或向 [Python 接口](bridging_duo/speech/audio.py) 传入匹配的 `[T,2048]` 特征。Bridging DUO 的帧率与编码器均不同，不能直接替用。
- **Voice V, `DUO_VOICE`.** Supply `model-00001.safetensors` and `tokenizer.model` from [Step-Audio-EditX](https://huggingface.co/stepfun-ai/Step-Audio-EditX). The 32-layer decoder has width 3,072 and 74,752 vocabulary entries. The code handles the vocabulary offset internally.
- **发声端 `DUO_VOICE`。** 使用 [Step-Audio-EditX](https://huggingface.co/stepfun-ai/Step-Audio-EditX) 的 `model-00001.safetensors` 和 `tokenizer.model`。该解码器有 32 层、宽度 3,072、词表大小 74,752。词表偏移由代码内部处理。

For the local checkpoints inside `Model`, keep the manifest and all listed assets. The checker rejects symlinks, extra files and partial downloads in the selected checkpoint. The external models can use local files or a standard Hugging Face snapshot whose shards point to the same repository’s cache.

对于 `Model` 下的配套权重，请保留清单及所列全部文件。检查器会拒绝选中权重目录内的软链接、额外文件及不完整下载。外部模型可使用本地实体文件，也支持分片指向同仓库缓存的标准 Hugging Face 快照。

**15B availability.** No public download for the matching 15B export has been verified. Use `--task features` with saved Audio MoT frames, or choose `tts`, `render` or `duplex`. EditX joint scoring with only precomputed `text_nats` needs the `render` route. Any WAV row also needs the `reply` route. An unrelated 15B model with the same hidden size is insufficient.

**15B 获取条件。** 暂未核实匹配的 15B 导出有公开下载地址。已有匹配的 Audio MoT 特征时可使用 `--task features`，也可选择 `tts`、`render` 或 `duplex`。EditX 联合评分全部使用预计算的 `text_nats` 时只需 `render` 路径，含 WAV 的记录还需 `reply` 路径。相同隐藏维度不足以保证其他 15B 模型兼容。

## 3. Trace a forward pass / 跟踪桥接过程

**Bridging DUO.** The included encoder supplies S1 with one 2,048-dimensional frame every 120 ms. S2 receives the code and phase inputs. The graph is `S1 ↔ L1 ↔ L2 ↔ S2`. Each pair reuses the same speech and language weights with its own histories. The speech/language links use rank 64. The symmetric language links use rank 128 at the attention or gated delta output and both feed-forward stages. The [duplex loop](bridging_duo/speech/duplex.py) advances five code phases per tick. Compare `--cut none` with `--cut l1-l2` on the same WAV in `speech probe`.

**Bridging DUO。** 自带编码器每 120 毫秒给 S1 提供一帧 2,048 维特征。S2 接收音码和相位输入。连接为 `S1 ↔ L1 ↔ L2 ↔ S2`。两对流复用语言与语音权重，各自保存历史。语音与语言之间的桥秩为 64，语言流之间的对称桥秩为 128，作用在注意力或门控增量输出和两处前馈投影。[双工循环](bridging_duo/speech/duplex.py) 每步推进五个音码相位。可在 `speech probe` 中用同一个 WAV 对比 `--cut none` 和 `--cut l1-l2`。

**Audio MoT.** A 1,536-wide speech stream and the language stream exchange rank-64 residuals in [each layer](bridging_duo/speech/layers.py). In text prefill the code masks S→L and the audio adapters while keeping L→S active. ASR uses greedy text decoding without the speculative text adapters. For TTS, the first acoustic prediction conditions the second prediction through the audio MTP head.

**Audio MoT。** 宽度为 1,536 的语音流和语言流在[每一层](bridging_duo/speech/layers.py)通过秩为 64 的残差交换信息。文本预填充阶段屏蔽 S→L 与音频适配器，保留 L→S。识别采用贪心文本解码，跳过推测式文本适配器。合成时，首个声学码的预测经音频 MTP 头控制第二个码的预测。

**EditX.** [Listening](bridging_duo/editx/hearing.py) packs three 80 ms frames per chunk. Zero-based recognizer layers 20–35 feed the 16 A layers through rank-128 links. The reverse A→R path is disabled. A exchanges rank-192 residuals with L1 at layers 3, 7, …, 63. L1 and L2 communicate through rank-128 links across 64 layers. The offline planner passes text to the [renderer](bridging_duo/editx/voice.py), which recomputes L2 activations from the plan with a fresh history. Each of the same 16 L2 layer positions feeds voice layers 1, 3, …, 31 via rank-256 projections into QKV, output, gate/up and down. The first anchor also predicts a 192-dimensional voice vector. Ten codes advance by up to two text tokens. `--resident` keeps weights in memory without transferring planning caches.

**EditX。** [听入分支](bridging_duo/editx/hearing.py)每三帧 80 毫秒特征合为一块。按零起始编号，识别器第 20 至 35 层经秩 128 桥向 16 层 A 塔单向传递信息，A→R 关闭。A 与 L1 在第 3、7、…、63 层通过秩 192 桥双向连接。L1 与 L2 在全部 64 层通过秩 128 桥交换信息。离线规划器将文本传给[发声分支](bridging_duo/editx/voice.py)，后者使用新历史根据规划重新计算 L2 激活。L2 的这 16 个层位分别连接 V 的第 1、3、…、31 层，通过秩 256 投影注入 QKV、输出和前馈的门控、上投影与下投影。首个锚点还预测 192 维音色向量。每十个码最多推进两个文本词元。`--resident` 使权重常驻内存，规划缓存不会随之传入发声分支。

In both speech stacks the low-rank speech links use rank 64. The two gated delta gates have independent linear projections. The language-side audio adapters use rank 16. The [rotation table](bridging_duo/speech/rotation_seeds.py) fixes the signed transforms for the quantized speech projections.

两种语音架构中的语音低秩桥均为秩 64，门控增量层的两个门各自使用独立线性投影。语言侧音频适配器的秩为 16。[旋转参数表](bridging_duo/speech/rotation_seeds.py)固定量化语音投影所需的符号变换。

## 4. Verify the connections / 验证连接

By default, `bridge` checks the selected manifest, package headers, external tensor names, dtypes and shapes. It checks the tokenizer digest when text conversion is used. The duplex check needs no tokenizer. ASR can return IDs alone if no tokenizer is present. For TTS with `--token-ids`, check with `--ids-only`. ASR and TTS accept a separate `--tokenizer FILE`. The ASR audio tower can use a single `model.safetensors` with the original `thinker.audio_tower.` prefix or an indexed export. EditX listening needs the indexed recognizer.

默认情况下，`bridge` 检查所选模型的清单和文件头，以及外部张量名、类型、形状。需要文本转换时还会校验分词器摘要。双工检查无需分词器。缺少分词器时，识别可仅返回 ID。若 TTS 通过 `--token-ids` 输入，请用 `--ids-only` 检查。识别与合成可另传 `--tokenizer FILE`。识别音频塔支持保留 `thinker.audio_tower.` 前缀的单个 `model.safetensors` 和索引分片。EditX 听入需要带索引的识别基座。

For a functional CPU check use the commands below. At layers 0 and 3 the checker changes the source stream, holds the destination fixed and repeats the forward pass with that direction cut. A working connection produces a positive `active_norm` and zero `cut_norm`. These checks read two real layers and use synthetic activations. Use these checks to verify routing. Transcript accuracy and audio quality require separate evaluation.

使用下方命令在 CPU 实测桥接。在第 0 层与第 3 层，检查器改变源流、保持目标流输入不变，再切断对应方向重复前向。连接正常时 `active_norm` 大于零，`cut_norm` 为零。检查使用两层真实权重和合成激活，用于验证路由，不能据此判断识别准确率或听感。

```bash
OMP_NUM_THREADS=2 bridging-duo bridge ../Model --task duplex --test-links
OMP_NUM_THREADS=2 bridging-duo bridge ../Model --task features --test-links
```

Header checks do not hash tensor contents. Run `bridging-duo verify ../Model --strict` to verify every packaged file listed in a manifest. For byte-level comparison with the reference exports add `--reference` to the relevant `bridge` command. It requires the original quantized language directory with its tokenizer, and for recognition the complete eight-shard 15B export with configuration, index and tokenizer. A mismatch exits with status 2. See [bridge.py](bridging_duo/bridge.py) for fingerprints.

文件头检查无法发现张量数值改动。使用 `bridging-duo verify ../Model --strict` 核验清单内全部文件。若需核对参考导出的文件内容，在对应的 `bridge` 命令中加入 `--reference`。它要求原始量化语言目录及配套分词器，涉及识别时还要求完整的 15B 八个分片、配置、索引和分词器。检查失败时退出码为 2，参考指纹见 [bridge.py](bridging_duo/bridge.py)。

## 5. Decode the correct format / 选择匹配的解码格式

Bridging DUO and EditX use DuoCodec. Each 120 ms group contains two linguistic IDs in `0..1023`, then three acoustic IDs in `1024..5119`. Keep the raw IDs in order. The separate `DuoCodec` directory accepts EditX JSON and duplex timelines. It preserves silent ticks. Its waveform interface uses external flow and HiFT weights. The duplex input encoder returns continuous features, while the separate DuoCodec encoder returns discrete IDs.

Bridging DUO 与 EditX 使用 DuoCodec。每 120 毫秒依次为两个 `0..1023` 的语言码和三个 `1024..5119` 的声学码。请保留原始 ID 顺序。独立的 `DuoCodec` 目录支持 EditX JSON 与双工时间序列，保留静音周期。波形接口依赖外部 flow 和 HiFT 权重。主模型输入编码器返回连续特征，独立 DuoCodec 编码器返回离散 ID。

Audio MoT emits pairs of `0..4095` acoustic IDs every 80 ms. Playback requires a matching 25 Hz acoustic-only decoder. Adding an offset cannot supply the missing linguistic codes.

Audio MoT 每 80 毫秒输出两个 `0..4095` 的声学 ID。播放需要匹配的 25 Hz 纯声学解码器，增加偏移量无法补齐缺失的语言码。
