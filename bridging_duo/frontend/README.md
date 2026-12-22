# 12.5 Hz audio frontend / 12.5 Hz 音频前端

`AuT15B` maps one normalized, mono 16 kHz waveform to a PyTorch tensor of shape `[frames, 2048]`. Use it for Audio MoT (§4.1) or EditX (§4.3). For Bridging DUO (§4.2), use the [speech package](../speech/) and its separate 120 ms encoder.

`AuT15B` 将一段归一化的 16 kHz 单声道波形转换为形状为 `[frames, 2048]` 的 PyTorch 张量，适用于 Audio MoT（第 4.1 节）和 EditX（第 4.3 节）。Bridging DUO（第 4.2 节）请使用[语音模块](../speech/)中独立的 120 毫秒编码器。

## Load a local checkpoint / 加载本地权重

Supply the matching 15B recognition model, or a compatible acoustic export. This dependency is external. The loader reads `model.safetensors.index.json` and the indexed audio shards, or one `model.safetensors` file. It ignores text weights and never imports code from the checkpoint. Use the same directory for the EditX recognizer if it also contains the full thinker, configuration and tokenizer.

请另行准备 配套 15B 识别基座的权重或兼容的声学导出版本。加载器读取 `model.safetensors.index.json` 及索引指向的音频分片，也可读取单个 `model.safetensors` 文件。它跳过文本权重，不执行权重目录中的代码。若该目录还含完整的推理主干、配置和分词器，也可以交给 EditX 识别器使用。

| Mode / 模式 | SafeTensors prefixes / 张量前缀 | Output / 输出 |
|---|---|---|
| `audio-mot` | `thinker.audio_tower.` | Encoder features, one row per complete 80 ms / 每满 80 毫秒输出一行编码器特征 |
| `duo-editx` | `thinker.audio_tower.`, `thinker.audio_adapter.` | Features after the residual adapter / 经过残差适配器的特征 |

Run this example from the repository root. It generates a two-second sine wave. The encoder accepts a 1-D float tensor or NumPy array. Set `dtype=torch.bfloat16` on hardware with suitable support to use the evaluation precision. The default is FP32 on CPU.

在代码仓库根目录运行下例即可生成两秒正弦波。编码器接受一维浮点张量或 NumPy 数组。在支持的设备上可设置 `dtype=torch.bfloat16` 使用评测精度，默认配置为 CPU 上的 FP32。

```python
import torch
from bridging_duo.frontend import AuT15B

samples = 0.15 * torch.sin(torch.arange(32000) * (2 * torch.pi * 220 / 16000))
frontend = AuT15B.from_pretrained("local/audio-encoder", mode="audio-mot")
frames = frontend(samples)
print(frames.shape)
```

For your own mono 16 kHz signed PCM16 WAV, use `read_wav16k` from the same package. Pass `frames` to `AudioMoT.recognize`. For EditX, select `mode="duo-editx"` and pass its result to `Recognizer`. The two paths have equal feature width but differ in padding and projection.

如需读取自己的单声道 16 kHz 有符号 PCM16 WAV，可使用同一包内的 `read_wav16k`。将 `frames` 交给 `AudioMoT.recognize`。使用 EditX 时改为 `mode="duo-editx"`，再将输出传入 `Recognizer`。两条路径的特征宽度相同，补齐与投影规则不同。

## Timing / 时间对齐

The reference implementation processes a full utterance per call. It normalizes the first 320 ms together, tracks the running peak afterward, and applies two-frame block attention. It selects 100 centers from every 104 native rows after the encoder. Short final windows use their actual lengths. Attention memory grows quadratically with utterance length.

参考实现每次处理完整的一段音频。前 320 毫秒统一归一化，之后使用截至当前帧的峰值，并采用两帧分块注意力。编码后每 104 行原始特征按中心位置选取 100 行，末尾不足一个窗口时按实际长度选取。注意力内存占用随输入时长呈平方增长。

EditX rounds the waveform length to a multiple of 200 Mel frames before encoding and trims projected features back to the real duration. It retains one row for clips of 10–79 ms. Shorter clips produce zero rows. Audio MoT returns zero rows below 80 ms.

EditX 在编码前将波形长度对齐到 200 个 Mel 帧的整数倍，投影后按真实时长截取。长度为 10 至不足 80 毫秒的片段保留一行，更短的片段返回零行。Audio MoT 对不足 80 毫秒的输入返回零行。

## Checks / 验证

All checks use generated tones. With no directory, the command checks the Mel filters, spectral energies and frame selection without loading weights, even when `DUO_RECOGNIZER` is set. Supply the checkpoint directory as a positional argument or via `--recognizer` to check both frozen branches. Select one with `--mode audio-mot` or `--mode duo-editx`. The checks cover frame boundaries and the effect of changing future samples on early features.

所有检查均使用合成音调。未指定目录时，即使已设置 `DUO_RECOGNIZER`，也只验证 Mel 滤波器、频谱能量和帧选取，无需加载权重。通过位置参数或 `--recognizer` 传入权重目录时，默认检查两个冻结分支。可用 `--mode audio-mot` 或 `--mode duo-editx` 选择单个分支。检查覆盖帧长边界和未来采样变化对早期特征的影响。

```bash
python -m bridging_duo.frontend.check
python -m bridging_duo.frontend.check local/audio-encoder
mkdir -p outputs
python -m bridging_duo frontend --recognizer local/audio-encoder \
    --mode audio-mot --device cpu --output outputs/frontend.json
```

After installation, `bridging-duo frontend` runs the same checks. `--device` accepts `cpu` (default), `cuda` or `cuda:N`. A successful run writes one JSON report to standard output or to a new file specified by `--output`. The report includes `mel_filters` and `aligned_frames`. With a checkpoint, each branch in `encoders` reports the number of weight tensors and the output frame counts in the order of `input_samples`. A failed check exits with a nonzero status.

安装后也可使用 `bridging-duo frontend`。`--device` 可选 `cpu`（默认）、`cuda` 或 `cuda:N`。成功时向标准输出或 `--output` 指定的新文件写入一份 JSON 报告，含滤波器形状和对齐后的帧数。提供权重时，`encoders` 中每个分支会报告权重张量数，并按 `input_samples` 的顺序列出输出帧数。检查失败时返回非零退出码。
