# Speech models / 语音模型

This package implements `Bridging DUO-AudioMoT` (the two-stream Audio MoT in §4.1) and `Bridging DUO` (the four-stream duplex model in §4.2). Both accept token IDs and return logits or codes. The streaming encoder bundled with Bridging DUO also accepts a waveform.

本包实现 `Bridging DUO-AudioMoT`（第 4.1 节的双流 Audio MoT）和 `Bridging DUO`（第 4.2 节共享权重的四流双工模型）。两者都可接收词元 ID，输出 logits 或音码。Bridging DUO 随附的流式编码器还能直接接收波形。

| Module / 模块 | Function / 功能 |
|---|---|
| [rotation_seeds.py](rotation_seeds.py) | Fixed per-layer seeds for the speech projections / 语音投影的逐层固定种子 |
| [layers.py](layers.py) | Bidirectional grouped CrossLinks, speech quantization and state updates / 双向分组低秩桥、语音量化与状态更新 |
| [audio.py](audio.py) | ASR, synthesis and second-code prediction / 语音识别、合成与第二个音码的预测 |
| [encoder.py](encoder.py) | Causal 16 kHz waveform encoder for Bridging DUO / Bridging DUO 的因果波形编码器 |
| [duplex.py](duplex.py) | Four aligned streams, speech gate, phase masks and link cuts / 四流对齐、发声门控、码相位约束和切桥实验 |
| [adaptation.py](adaptation.py) | Selective CrossLink tuning / 指定低秩桥的微调 |
| [gate.py](gate.py) | Local fine-tuning of the playback decision / 本地微调发声判定 |

## Check the installation / 检查安装

Run all examples from the repository root. After installation, `bridging-duo speech` is equivalent to `python -m bridging_duo.speech`. The first command uses synthetic tensors. The second runs the Bridging DUO encoder on 120 ms of silence and requires only the Bridging DUO package. The last two run the full 64-layer models with a separately supplied language backbone.

以下命令均从代码仓库根目录运行。安装后可将 `python -m bridging_duo.speech` 简写为 `bridging-duo speech`。第一条使用合成张量，第二条只需要 Bridging DUO 模型包，用 120 毫秒静音验证编码器。最后两条需要另行准备语言基座，完整执行 64 层前向。

```bash
python -m unittest -v bridging_duo.speech.test_speech bridging_duo.speech.test_cli
python -m bridging_duo.speech encoder "../Model/Bridging DUO"
export DUO_LANGUAGE=local/language-export
python -m bridging_duo.speech audio-mot "../Model/Bridging DUO-AudioMoT" --parent "$DUO_LANGUAGE"
python -m bridging_duo.speech duplex "../Model/Bridging DUO" --parent "$DUO_LANGUAGE"
```

Use Python 3.10+, PyTorch with BF16 support, NumPy, SafeTensors and tokenizers. The commands default to CPU. Pass `--device cuda:0` on a compatible accelerator.

使用 Python 3.10 以上版本、支持 BF16 的 PyTorch、NumPy、SafeTensors 和 tokenizers。命令默认在 CPU 上执行，兼容的加速器可加 `--device cuda:0`。

### Language backbone / 语言基座

Point `--parent` or `DUO_LANGUAGE` at one local export of `Qwen/Qwen3.8-27B`. The [shared loader](../backbone.py) selects the quantized export when `embed_norm_head.safetensors` exists. Keep the two formats in separate directories.

用 `--parent` 或 `DUO_LANGUAGE` 指定本地 `Qwen/Qwen3.8-27B` 目录。[共享加载器](../backbone.py) 检测到 `embed_norm_head.safetensors` 时会选择量化模式，请将两种格式分目录存放。

| Format / 格式 | Required weights / 所需权重 |
|---|---|
| Groupwise 8-bit / 分组量化 | `embed_norm_head.safetensors` and `layer_00.safetensors` through `layer_63.safetensors`. The model READMEs give the reference checksum. / 头文件和编号 00 至 63 的分层文件。校验摘要见模型说明。 |
| Original BF16 / 原版 BF16 | `model.safetensors.index.json` and the original dense SafeTensors shards listed in that index. / 索引文件及其指向的原版稠密 SafeTensors 分片。 |

Both Audio MoT and Bridging DUO passed the 64-layer forward shape and finite-value checks above with the original BF16 shards. Dense language projections bypass language quantization. Speech precision still follows `--bits` or `--speech-bits`. These checks establish loading and execution only. Numerical agreement with quantized and equivalent benchmark results remain unverified.

Audio MoT 与 Bridging DUO 使用原版 BF16 分片均已通过上面的 64 层前向检查，输出形状正确且数值有限。稠密语言投影跳过语言量化，语音精度仍由 `--bits` 或 `--speech-bits` 决定。这些检查只验证加载和执行，尚未验证与量化的数值一致性或同等评测表现。

The reference path loads language layers on demand, so decoding can be slow. With enough memory, call `model.cache_parent()` before decoding to keep up to 64 layers and three head tensors on the chosen device. Allow roughly 31 GB extra for the quantized parent, plus model and session memory. The eager code uses different floating-point kernels and a greedy decoding policy. It does not establish the paper's throughput, latency or benchmark scores.

参考实现按需加载语言层，逐步解码可能较慢。内存充足时可在解码前调用 `model.cache_parent()`，把最多 64 层和 3 个接口张量缓存在设备上。量化基座需额外预留约 31 GB，另计语音模型和会话状态。这里使用 PyTorch 算子和贪心解码，浮点实现存在差异。运行上述检查无法验证论文中的速度、延迟或评测分数。

## Run your own audio or text / 使用自己的音频或文本

The three commands below use local files. Choose a short mono 16 kHz PCM16 WAV for the first run. The example assumes the matching `tokenizer.json` is in the language directory. Use `--tokenizer local/tokenizer.json` to select a different location. Use `--help` after a command to inspect its options.

以下三条命令均使用本地文件。建议首次使用较短的 16 kHz 单声道 PCM16 WAV。示例假设语言目录内含匹配的 `tokenizer.json`，如在别处可传 `--tokenizer local/tokenizer.json`。在子命令后添加 `--help` 查看可用选项。

```bash
export DUO_LANGUAGE=local/language-export
export DUO_RECOGNIZER=local/audio-encoder
mkdir -p outputs

python -m bridging_duo.speech asr "../Model/Bridging DUO-AudioMoT" \
    --wav local/example.wav --max-tokens 32 --output outputs/transcript.json

python -m bridging_duo.speech tts "../Model/Bridging DUO-AudioMoT" \
    --text "Hello." --max-ticks 24 --output outputs/acoustic.json

python -m bridging_duo.speech probe "../Model/Bridging DUO" \
    --wav local/example.wav --max-ticks 8 --output outputs/gate.json
```

Each command writes one JSON object to standard output by default. With `--output FILE`, the containing directory must exist and the file must be new. Audio codes require a matching decoder to produce playable audio. The Bridging DUO probe leaves both text streams neutral and reports gating behavior only. For a complete conversation, the host must schedule the text streams and playback.

每条命令默认向标准输出写入一个 JSON 对象。传入 `--output FILE` 时，输出目录须存在且文件名必须未被使用。把音码变成可播放的音频需要另备匹配的解码器。Bridging DUO 探测时两条文本流保持中性，用于观察门控行为。完整对话仍需应用端调度文本流和播放。

| Scope / 范围 | Options / 参数 | Meaning / 说明 |
|---|---|---|
| All / 全部 | `--device`, `--output` | Use `cpu` by default or select `cuda` or `cuda:N`. Save JSON to a new file. / 默认使用 CPU，可指定 CUDA 设备及新的 JSON 输出文件。 |
| Except encoder / 除编码器检查 | `--parent DIR`, `--cache-parent` | Override `DUO_LANGUAGE` and optionally retain language weights after first use. / 显式指定语言基座可覆盖 `DUO_LANGUAGE`，还可选用首次加载后驻留权重。 |
| Audio MoT | `--bits` | Choose 2 (default) or 8 for the speech stream and quantized language path. / 语音流与量化语言路径共用 2 位（默认）或 8 位。 |
| Bridging DUO | `--language-bits`, `--speech-bits` | Choose 2 or 8 per stream type. Defaults are 2 for quantized language and 8 for speech. / 分别指定量化语言和语音精度，可选 2 或 8，默认依次为 2 和 8。 |
| ASR | `--wav FILE`, `--recognizer DIR` | Provide at least 80 ms. Use the 15B audio encoder directory from `--recognizer` or `DUO_RECOGNIZER`. / 音频至少 80 毫秒。通过 `--recognizer` 或 `DUO_RECOGNIZER` 指定 15B 音频编码器目录。 |
| ASR | `--features FILE` | Supply one local floating-point `.npy` array of shape `[T, 2048]`. Select exactly one of `--wav` and `--features`. / 传入一个形状为 `[T, 2048]` 的本地浮点 `.npy` 数组。与 `--wav` 二选一。 |
| ASR | `--max-tokens`, `--prompt-ids`, `--stop-ids` | Generate up to 128 tokens by default. Optional space-separated ID lists supply a prefix or replace the default stop IDs 248044 and 248046. / 默认最多生成 128 个词元。可传用空格分隔的 ID 列表作为前缀，或覆盖默认停止 ID 248044 和 248046。 |
| TTS | `--text`, `--text-file`, `--token-ids` | Choose one nonempty input. Read files as UTF-8. Space-separated IDs in `0..248319` bypass tokenization and exclude `--tokenizer`. / 三选一，内容不能为空。文本文件使用 UTF-8。直接传入用空格分隔的 ID 时范围为 `0..248319`，不能同时传入 `--tokenizer`。 |
| TTS | `--max-ticks`, `--min-ticks`, `--cam` | The default limit is 80 ticks. The minimum defaults to the smaller of 3 and the limit, and can range from 0 to the limit. Supply an optional finite `[192]` CAM++ vector as a NumPy `.npy` file. / 默认上限为 80 个周期。下限默认取 3 和上限的较小值，可指定为从 0 到上限的整数。可另传形状为 `[192]`、数值有限的 CAM++ 向量文件。 |
| Probe / 探测 | `--wav FILE`, `--max-ticks` | Stream 120 ms at a time. A tail of 40 ms or longer is padded. The default processes the full WAV. / 每次流式处理 120 毫秒。至少 40 毫秒的尾段会补零。默认处理整个 WAV。 |
| Probe / 探测 | `--mode`, `--cut` | `auto` allows playback. The other modes below mute playback. Use `none` (default), `l1-l2`, `l2-l1` or `both` to select which language links to disable. / `auto` 允许发声，下文列出的其他模式均静音。可选择保留全部连接（默认）、关闭从 L1 到 L2 的连接、关闭反向连接或关闭双向连接。 |

The ASR JSON has `token_ids` and decoded `text`. If the language directory lacks a tokenizer and none is specified, `text` is `null`. TTS returns a flat `codes` list with two acoustic IDs per 80 ms tick. The probe returns `ticks` with `start_ms`, gate `probability`, gate state `active` and zero or five `codes`. A stop control may suppress codes even when the gate is active. `truncated` indicates that the tick limit skipped available frames.

识别结果含 `token_ids` 和解码后的 `text`。若语言目录内没有分词器且未显式指定，`text` 为 `null`。合成结果的 `codes` 为一维列表，每 80 毫秒含两个声学码 ID。探测结果的 `ticks` 逐周期记录起始毫秒数、门控概率、门控状态及零个或五个音码。门控开启时停止控制仍可抑制音码输出。`truncated` 表示因周期上限而跳过部分可用帧。

### ASR from saved features / 用已保存的特征识别语音

With compatible features, you need only the Audio MoT checkpoint and the language backbone. This route skips the 15B encoder and ignores `DUO_RECOGNIZER` and `--recognizer`. Set `DUO_LANGUAGE` as above or pass `--parent`.

已有兼容特征时，只需 Audio MoT 权重与语言基座。此路径跳过 15B 编码器，忽略 `DUO_RECOGNIZER` 和 `--recognizer`。按上文设置 `DUO_LANGUAGE` 或传入 `--parent`。

```bash
bridging-duo speech asr "../Model/Bridging DUO-AudioMoT" \
    --features local/aut.npy --max-tokens 32
```

Use the 12.5 Hz output of `AuT15B` in `mode="audio-mot"`, before the donor's audio adapter. Keep one utterance per file and one chronological row per 80 ms. The loader requires at least one row of 2,048 real floating-point values, rejects pickled objects and checks that values remain finite in FP32. It transfers the FP32 frames to `--device` for the same normalization and projection used with WAV input. File checks cannot verify the frame rate or encoder revision. Bridging DUO frames and EditX adapter outputs are incompatible even though they also have width 2,048.

请使用 `AuT15B` 的 `mode="audio-mot"` 模式输出，即未经供体音频适配器的 12.5 Hz 特征。每个文件保存一段语音，每 80 毫秒一行，按时间顺序排列。数组至少含一行，每行 2,048 个实浮点值。加载器拒绝 pickle 对象，并检查转换为 FP32 后的数值是否有限。随后将 FP32 特征送入 `--device` 指定的设备，沿用 WAV 路径的归一化和投影。文件检查无法核实帧率及编码器版本。Bridging DUO 帧和 EditX 适配器输出虽然同为 2,048 维，仍与该接口不兼容。

To reuse the `features` tensor from the next example, save it locally once. Keep feature files private like the source recordings.

如需复用下例的 `features` 张量，可将其保存到本地。请像保护原始录音一样保护特征文件。

```python
import numpy as np

np.save("local/aut.npy", features.detach().float().cpu().numpy(), allow_pickle=False)
```

## Bridging DUO-AudioMoT at 12.5 Hz / 12.5 Hz 双塔

The Audio MoT model consumes one 2,048-dimensional AuT vector per 80 ms. Use the frozen 15B donor's audio encoder through [frontend](../frontend/README.md) or supply compatible features. The example assumes a local 16 kHz mono PCM16 WAV and a matching language tokenizer. With a quantized backbone, `bits=2` selects the 2-bit profile with 8-bit floors on language mixer outputs and delta-rule gates. Use `bits=8` for 8-bit projections.

Audio MoT 每 80 毫秒接收一个 2,048 维 AuT 向量。可通过[前端](../frontend/README.md)加载冻结的 15B 供体音频编码器，或直接提供兼容的特征。示例读取本地 16 kHz 单声道 PCM16 WAV，并使用匹配的语言分词器。搭配量化基座时，`bits=2` 选用 2 比特档，语言混合器输出与增量规则门控的精度下限为 8 位。8 比特档传入 `bits=8`。

```python
import os
from bridging_duo.frontend import AuT15B, read_wav16k
from bridging_duo.speech import AudioMoT

model = AudioMoT("../Model/Bridging DUO-AudioMoT", os.environ["DUO_LANGUAGE"], bits=2)
encoder = AuT15B.from_pretrained("local/audio-encoder", mode="audio-mot")
features = encoder(read_wav16k("local/example.wav"))
ids = model.recognize(features, max_tokens=32, stop_ids=(248044, 248046))
if ids:
    codes = model.synthesize(ids, max_ticks=24)
    print(ids, codes)
```

For synthesis, pass text IDs and optionally a 192-dimensional CAM++ vector. The text prefix keeps L→S active and disables both S→L and audio LoRA updates. The quantized export uses 8-bit language projections for this prefix. The audio head predicts the first code. The GRU predicts the second at phase 3 using the first code plus 1,024. Feedback uses two ordered embeddings. Each emitted pair contains local acoustic IDs in `0..4095`. Waveform playback needs an external 25 Hz acoustic decoder. Greedy ASR uses the language head directly and leaves the optional speculative text adapters unused.

合成时输入文本 ID，可另传 192 维 CAM++ 向量。文本前缀保留 L→S，关闭 S→L 和音频 LoRA 更新。量化版本在此前缀上使用 8 位语言投影。音频头预测第一个码，GRU 在相位 3 读入首码加 1,024 并预测第二个码，随后按顺序回填两组嵌入。每对码均为 `0..4095` 的局部 声学码 ID。播放波形需要外部 25 Hz 声学码解码器。贪心识别直接使用语言头，不启用可选的文本推测解码适配器。

## Bridging DUO duplex inference / Bridging DUO 双工推理

The Bridging DUO package includes its complete acoustic encoder. Its 24 Transformer layers remained frozen during Bridging DUO training. The convolution and projection weights received earlier updates. Use the bundled encoder and Mel filters together.

Bridging DUO 随包提供完整声学编码器。Bridging DUO 训练期间，编码器的 24 层 Transformer 保持冻结，卷积和投影权重曾在早期更新。请配套使用包内的编码器和 Mel 滤波器。

Each `StreamingEncoder` owns its convolution, peak-normalization and attention history. Start a separate encoder and `Session` for each conversation. Every 1,920 samples produce one 120 ms frame. `finish()` pads a final fragment of at least 40 ms, drops shorter tails and resets the encoder. With the quantized model, the Bridging DUO language and speech profiles default to 2 and 8 bits respectively.

每个 `StreamingEncoder` 独立维护卷积、峰值归一化与注意力历史。每个对话使用独立编码器和 `Session`。每 1,920 个采样点得到一个 120 毫秒帧。`finish()` 对至少 40 毫秒的尾段补零，丢弃更短的尾段并重置编码器。搭配量化版本时，Bridging DUO 的语言和语音分支默认分别使用 2 位与 8 位精度。

```python
import os
import torch
from bridging_duo.frontend import read_wav16k
from bridging_duo.speech import Duo, Session, Slot, StreamingEncoder

directory = "../Model/Bridging DUO"
encoder = StreamingEncoder(directory)
model = Duo(directory, os.environ["DUO_LANGUAGE"])
samples = read_wav16k("local/example.wav")
frames = torch.cat((encoder.push(samples), encoder.finish()))
session = Session()
for frame in frames:
    result, session = model.tick(frame, session, mode="auto")
    print(result["probability"], result["codes"])
```

The sample leaves the text streams neutral. Supply up to five aligned tokenizer IDs or `None` in each of `l1=` and `l2=` to drive them explicitly. `model.forward(slots, state)` supports arbitrary aligned prefixes, with one `Slot` per 24 ms. The output contains normalized states, audio logits, speaker features, three listening-control classes and four reply-control classes. Use `model.text_logits(out["l2"][-1])` for the next reply distribution. `model.generate_text(prefix_ids, state, stream="l2")` probes a contiguous text continuation. Full dialogue scheduling, speech endpoint detection, external tools and playback belong to the host application.

示例让两条文本流保持中性。显式驱动时，可在 `l1=`、`l2=` 各传入至多五个对齐的分词器 ID 或 `None`。`model.forward(slots, state)` 支持任意对齐前缀，每个 `Slot` 为 24 毫秒。输出包括归一化隐态、音码 logits、声纹特征、三类听端控制和四类回复控制。`model.text_logits(out["l2"][-1])` 可得到下一回复词元的分布，`model.generate_text(prefix_ids, state, stream="l2")` 可探测连续文本续写。完整对话调度、语音端点检测、工具与播放由调用方应用处理。

The model evaluates the gate at phase 0. Playback starts at probability 0.55 and remains enabled down to 0.35. Use mode `listen`, `think`, `tool_call`, `await_tool` or `barge_in` to suppress playback while all four histories advance. An audible tick emits two IDs in `0..1023` and three in `1024..5119`. A silent tick returns an empty list. Playback requires a compatible external DuoCodec decoder. Optional CAM++ features have width 512 for the listening frame and 192 for the voice reference.

第 0 相位计算发声门控。概率达到 0.55 时开启，低于 0.35 时关闭。传入 `listen`、`think`、`tool_call`、`await_tool` 或 `barge_in` 可以静音，四路历史仍然推进。有声周期依次输出两个 `0..1023` ID 和三个 `1024..5119` ID，静音周期返回空列表。播放需要外部兼容的 DuoCodec 解码器。可选 CAM++ 听端帧特征为 512 维，发声参考为 192 维。

A fresh `Session()` starts S2 with the learned no-output control (ID 1). Each later slot receives the preceding audio code or the no-output control. When building slots manually for `forward`, set `control=1` for the initial S2 input. An empty `Slot()` uses neutral embeddings.

新建 `Session()` 时，S2 首槽使用学到的无输出控制符（ID 1）。后续各槽回填上一槽的音码或无输出控制符。手动构造 `forward` 输入时，首槽应指定 `control=1`。空的 `Slot()` 使用中性嵌入。

## Link intervention and a training step / 切桥与单步训练

For a paired intervention, run the same slots from a fresh cache twice. Set `directions=(False, True)` to remove L1→L2 while keeping L2→L1. The example below uses one of your own frames, one silence label, and a fresh copy of the pretrained gate. Use five slots per label with label 1 for audible and 0 for silent. For a longer sequence, provide the corresponding previous S2 codes or controls at each position. The optimization updates only the gate in memory.

做配对干预时，从空缓存分别执行同一组输入。用 `directions=(False, True)` 切断 L1→L2 并保留反向连接。下例使用自己的一个音频帧、一个静音标签和预训练门控的独立副本。每五个槽对应一个标签，1 表示发声，0 表示静音。较长序列需逐槽填入对应的前一 S2 音码或控制。优化仅更新内存中的门控。

```python
from bridging_duo.speech import SpeechGate

slots = [Slot(frame=frames[0], control=1)] + [Slot(control=1)] * 4
with torch.no_grad():
    baseline, _ = model.forward(slots)
    cut, _ = model.forward(slots, directions=(False, True))
print((baseline["l2"] - cut["l2"]).float().norm().item())

gate = SpeechGate(model.w)
optimizer = torch.optim.AdamW(gate.parameters(), lr=1e-4)
loss = gate.update(baseline, labels=[0], optimizer=optimizer)
gate.apply_to(model)
print(loss)
```

For gradient studies, call `forward` with autograd enabled and a differentiable input. The `tick`, `recognize` and `synthesize` helpers target inference. The tests check the gradient across a live link and the effect of cutting one direction.

如需研究梯度，可开启自动求导并将可微输入传入 `forward`。`tick`、`recognize` 和 `synthesize` 用于推理。测试覆盖开启连接时的梯度与单向切桥效果。

## Tune a CrossLink / 微调指定的 CrossLink

`LinkTuner` copies the selected low-rank matrices into trainable FP32 parameters. It shares the frozen tensors with the original model. Gradients can travel through later frozen projections. Selecting an early layer can therefore require substantial memory. Pass a mapping from layer indices to port names. Bridging DUO uses the same `c_sym_o` factors in both directions. Other examples include `ffn_gu_s2l` and `down_l2s` in either model.

`LinkTuner` 将选中的低秩矩阵复制为可训练的 FP32 参数，其余冻结张量与原模型共享。梯度可以通过后续冻结投影回传，因此选择较浅的层可能需要较大内存。传入层号到投影名称的映射即可。Bridging DUO 在两个方向共享 `c_sym_o` 的低秩因子。两种模型还可以选择 `ffn_gu_s2l` 或 `down_l2s` 等投影。

Create the `outputs` directory if needed. The example uses the Bridging DUO `model` and `slots` above, with a synthetic first-phase code as the label. For your own aligned target, replace 12 with a valid first linguistic ID. Save the selected factors separately. To resume, reconstruct the same selection on the same base and load the saved tensors.

请先创建 `outputs` 目录。下例沿用上文的 Bridging DUO `model` 和 `slots`，以合成的第一相位音码作为标签。使用自己的对齐目标时，请将 12 换成有效的首个 语言 ID。示例单独保存选中的因子。恢复时使用相同的基座和投影选择，再加载已保存张量。

```python
from bridging_duo.speech import LinkTuner
from safetensors.torch import load_file, save_file

ports = {63: ("c_sym_o",)}
tuner = LinkTuner(model, ports)
opt = torch.optim.AdamW(tuner.parameters(), lr=1e-4)
opt.zero_grad(set_to_none=True)
out, _ = tuner(slots)
first = out["audio"][:1, :1024]
target = torch.tensor([12], device=first.device)
loss = torch.nn.functional.cross_entropy(first, target)
loss.backward()
opt.step()

save_file(tuner.state_dict(), "outputs/links.safetensors")
restored = LinkTuner(model, ports)
restored.load_state_dict(load_file("outputs/links.safetensors"))
adapted_model = restored.adapted()
```

Run `adapted_model` with a fresh session after updating its weights. The base checkpoint stays unchanged. This one-step example demonstrates gradient flow and saving the factors.

权重更新后请用新会话运行 `adapted_model`。原始权重保持不变。此单步示例演示梯度传播和低秩因子的保存。
