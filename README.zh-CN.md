<h1 align="center"><img src="docs/assets/skydive-duo/header.png" alt="Skydive Duo" width="420" /></h1>

<p align="center"><a href="README.md">English</a> | 简体中文</p>

<h3 align="center">Bridge, Don’t Swallow – Differentiable&nbsp;Latent&nbsp;Bridging<br>for Drift-Free Multimodality and Full&#8209;Duplex&nbsp;Speech</h3>

<p align="center">
  <a href="#architecture"><img src="https://img.shields.io/badge/%F0%9F%8C%89%20Latent%20Bridging-7050ad?style=for-the-badge" alt="🌉 Latent Bridging" /></a>
  <a href="#duplex"><img src="https://img.shields.io/badge/%F0%9F%8E%99%EF%B8%8F%20Full%20Duplex-367ab5?style=for-the-badge" alt="🎙️ Full Duplex" /></a>
  <a href="#results"><img src="https://img.shields.io/badge/%E2%9A%A1%20Zero--Text%20Speech-548c38?style=for-the-badge" alt="⚡ Zero-Text Speech" /></a>
  <a href="#beyond-speech"><img src="https://img.shields.io/badge/%F0%9F%8C%90%20Beyond%20Speech-cb8625?style=for-the-badge" alt="🌐 Beyond Speech" /></a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.27098"><img src="https://img.shields.io/badge/%F0%9F%93%98%20Paper-b53f4c?style=flat-square" alt="📘 Paper" height="23" /></a>
  <a href="https://arxiv.org/pdf/2612.27098"><img src="https://img.shields.io/badge/%F0%9F%93%84%20PDF-b53f4c?style=flat-square" alt="📄 PDF" height="23" /></a>
  <a href="https://huggingface.co/Skywalker0410/SkydiveDuo"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Model-cb8625?style=flat-square" alt="🤗 HF Model" height="23" /></a>
  <a href="https://www.modelscope.ai/models/Skywalker0410/SkydiveDuo"><img src="docs/assets/skydive-duo/modelscope.svg" alt="ModelScope" height="23" /></a>
  <a href="https://skywalker-yqz.github.io/SkydiveDuo/"><img src="https://img.shields.io/badge/%F0%9F%8C%90%20Project%20Page-367ab5?style=flat-square" alt="🌐 Project Page" height="23" /></a>
  <a href="https://github.com/Skywalker-yqz/SkydiveDuo"><img src="https://img.shields.io/badge/%F0%9F%92%BB%20GitHub-30363d?style=flat-square" alt="💻 GitHub" height="23" /></a>
  <a href="https://github.com/Skywalker-yqz/DuoCodec"><img src="https://img.shields.io/badge/%F0%9F%8E%A7%20DuoCodec-7050ad?style=flat-square" alt="🎧 DuoCodec" height="23" /></a>
</p>

<p align="center">
  <a href="#quick-start"><img src="https://img.shields.io/badge/PyTorch-548c38?style=flat-square" alt="PyTorch" /></a>
  <a href="#models"><img src="https://img.shields.io/badge/SafeTensors-367ab5?style=flat-square" alt="SafeTensors" /></a>
  <a href="#deployment"><img src="https://img.shields.io/badge/CPU%20%C2%B7%20CUDA-7050ad?style=flat-square" alt="CPU · CUDA" /></a>
</p>

<p align="center"><a href="#demo">演示</a> · <a href="#speech-samples"><strong>🎧 语音试听</strong></a> · <a href="#quick-start">快速开始</a> · <a href="#models">模型</a> · <a href="#inference">推理</a> · <a href="#training">训练</a>&nbsp;·&nbsp;<a href="#evaluation">评测</a>&nbsp;·&nbsp;<a href="#citation">引用</a></p>

<p align="center"><img src="docs/assets/skydive-duo/teaser.png" alt="四流全双工语音、可微潜在桥接与多模态实验结果" width="100%" /></p>

<a id="news"></a>

## 📰 动态

- **2026-12-22** · [代码已在 GitHub 发布](https://github.com/Skywalker-yqz/SkydiveDuo)。
- **2026-12-22** · 模型权重已在 [Hugging Face](https://huggingface.co/Skywalker0410/SkydiveDuo) 和 [ModelScope](https://www.modelscope.ai/models/Skywalker0410/SkydiveDuo) 发布。
- **2026-12-16** · [论文已在 arXiv 发布](https://arxiv.org/abs/2612.27098)。
- **2026-12-16** · [演示视频](#demo)与[语音试听](#speech-samples)已上线。
- **2026-12-14** · [项目主页已上线](https://skywalker-yqz.github.io/SkydiveDuo/)。

<a id="contents"></a>

## 🧭 目录

- [主要贡献](#highlights) · [演示视频](#demo) · [语音试听](#speech-samples) · [快速开始](#quick-start) · [模型与下载](#models)
- [部署方式](#deployment) · [可微潜在桥接](#architecture) · [全双工语音](#duplex) · [推理](#inference)
- [DuoCodec 波形播放](#codec) · [训练与微调](#training) · [评测](#evaluation) · [论文结果](#results)
- [跨模态扩展](#beyond-speech) · [开发文档](#documentation) · [引用](#citation) · [许可](#license)

<a id="highlights"></a>

## ✨ 主要贡献

- **[桥接，而非吞噬](https://arxiv.org/pdf/2612.27098#page=10)**<br>
  基础语言模型获得新感官，无需强行修改权重或直接吸收原始信号。将专用边界接口桥接到冻结的大语言模型上，就能保留主干原有能力，以远低于单体模型的代价获得多模态能力。
- **[一个大脑，两条历史](https://arxiv.org/pdf/2612.27098#page=12)**<br>
  全双工交互可以通过双历史回路（Duo）实现，无需双主干单体模型。一个冻结的大语言模型与一座共享模态塔，就能以接近一半的适配开销，同时聆听、静默思考和说话。
- **[可微的潜在桥接框架](https://arxiv.org/pdf/2612.27098#page=15)**<br>
  用可微的潜在桥接框架替代单体模型对信号的直接吸收和离散文本封装，可以保留推理先验、连续语义带宽以及穿过冻结层的精确端到端梯度，使轻量的桥接专家超越更大的单体模型。

<p align="center"><img src="docs/assets/skydive-duo/overview.png" alt="CrossLink 架构、共享语言基座与语音评测对比" width="100%" /></p>

<a id="demo"></a>

## 🎬 演示视频

<p align="center"><a href="https://skywalker-yqz.github.io/SkydiveDuo/#demo"><img src="docs/assets/skydive-duo/demo-cover.jpg" alt="播放 Skydive Duo 全双工语音演示" width="100%" /></a></p>

<p align="center"><a href="https://skywalker-yqz.github.io/SkydiveDuo/#demo">▶ 观看演示（2:40）</a> · <a href="https://skywalker-yqz.github.io/SkydiveDuo/#examples">全双工对话片段</a> · <a href="https://github.com/Skywalker-yqz/SkydiveDuo/releases/download/demo/Skydive_Duo.mp4">下载原片</a></p>

<a id="speech-samples"></a>

## 🎧 语音试听

<p align="center"><strong><a href="https://skywalker-yqz.github.io/SkydiveDuo/#listen">▶ 在线试听全部 10 条语音，查看中英对照文本</a></strong></p>

| 类别 | Skydive Duo-27B | Skydive Duo-313B-MoE |
| --- | --- | --- |
| 语气与情绪 | [▶ 轻声安慰](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/warm.mp3)  ·  [▶ 依依惜别](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/farewell.mp3) | [▶ 沉稳语气](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/calm.mp3)  ·  [▶ 疲惫嗓音](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/tired.mp3) |
| 停顿与多音字 | [▶ 音乐与快乐 · 乐](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/music.mp3) | [▶ 句中停顿](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/pause.mp3)  ·  [▶ 重要与重复 · 重](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/stress.mp3) |
| 中英混读 | [▶ 语音对话](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/agent.mp3)  ·  [▶ 咖啡与计划](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/coffee.mp3) | [▶ 代码评审](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/code.mp3) |

<a id="quick-start"></a>

## 🚀 快速开始

在 Linux 上先用合成输入检查 CPU 环境，这一步无需下载模型权重。Python 包名为 `bridging_duo`，命令行入口为 `bridging-duo`。

```bash
git clone https://github.com/Skywalker-yqz/SkydiveDuo.git
cd SkydiveDuo
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c constraints-cpu.txt .
python -m pip check
bridging-duo doctor
bridging-duo frontend
```

运行环境报告中的 `"bf16_attention": true` 表示 BF16 注意力检查通过。前端检查使用合成音验证 Mel 滤波器与帧对齐。在本目录也可运行 `python -m bridging_duo --help`。[环境安装指南](ENVIRONMENT.md)

<a id="models"></a>

## 🤗 模型与下载

从 [Hugging Face](https://huggingface.co/Skywalker0410/SkydiveDuo) 或 [ModelScope](https://www.modelscope.ai/models/Skywalker0410/SkydiveDuo) 下载语音权重到 `../Model`。下表使用加载器实际读取的目录名，后续命令均从 `SkydiveDuo/` 执行。

| 权重目录 | 大小 | 任务 | 输出 |
| --- | ---: | --- | --- |
| `Bridging DUO` | 14.26 GB | 四流全双工语音 | 每 120 毫秒输出一组 DuoCodec 音码或静音 |
| `Bridging DUO-AudioMoT` | 6.23 GB | 语音识别与合成 | 文本词元或 25 Hz 成对声学码 |
| `Bridging DUO-EditX` | 5.80 GB | 语音对话与续写 | 文本规划与展平的 DuoCodec 音码序列 |

```bash
python -m pip install "huggingface_hub>=0.34,<1.0"
export MODELS=../Model
hf download Skywalker0410/SkydiveDuo --local-dir "$MODELS"
bridging-duo verify "$MODELS" --variant "Bridging DUO" --strict
bridging-duo speech encoder "$MODELS/Bridging DUO"
```

最后一条命令把 120 毫秒静音输入主权重中的声学编码器，返回 `"frames": [1, 2048]`。只下载这一分支时，可在 `hf download` 命令中加上 `--include "Bridging DUO/*"`。完整模型所需的外部组件见下表。[权重校验实现](bridging_duo/verify.py)

<a id="deployment"></a>

## 🧰 部署方式

用 `bridging-duo bridge "$MODELS" --task TASK` 在推理前检查权重和依赖。按输入类型选择下表中的任务名。

| 任务名 | 权重 | 外部模型 | 使用示例 |
|:---|:---|:---|:---|
| `encoder` | `Bridging DUO` | 无 | [检查语音编码器](#models) |
| `duplex` | `Bridging DUO` | 语言模型 | [查看发声门控](#duplex) |
| `features` | Audio MoT | 语言模型 | [转写预计算特征](#audio-mot) |
| `asr` | Audio MoT | 语言模型、识别器 | [转写 WAV](#audio-mot) |
| `tts` | Audio MoT | 语言模型 | [生成成对声学码](#audio-mot) |
| `render` | EditX | 语言模型、发声模型 | [从文本生成语音](#editx)或[续写语音](https://github.com/Skywalker-yqz/DuoCodec#editx) |
| `reply` | EditX | 语言模型、发声模型、识别器 | [回答语音问题](#editx) |

按任务设置所需路径。语言加载器支持 [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) 带索引的 BF16 分片与分词器，也支持配套量化导出。文件结构和版本要求见[桥接指南](BRIDGES.md)。命令默认使用 CPU。使用 CUDA 时，按[加速器指南](ENVIRONMENT.md)安装对应环境，并为推理命令加上 `--device cuda:0`。

```bash
export DUO_LANGUAGE=/path/to/Qwen3.8-27B
export DUO_RECOGNIZER=/path/to/recognizer
export DUO_VOICE=/path/to/Step-Audio-EditX
mkdir -p local outputs
bridging-duo bridge "$MODELS" --task duplex
```

<a id="architecture"></a>

## 🌉 可微潜在桥接

在每个耦合层，CrossLink 将源流的激活经过低秩瓶颈投影，再加到目标流上。冻结的投影仍向输入传递梯度。语言模型保留原生文本头，语音由独立的音码头预测。[层实现](bridging_duo/speech/layers.py) · [论文 §3.1](https://arxiv.org/pdf/2612.27098#page=6)

<p align="center"><img src="docs/assets/skydive-duo/audio-mot.png" alt="Audio MoT 的冻结语言塔、语音塔与低秩 CrossLink" width="100%" /></p>

<a id="duplex"></a>

## 🎙️ 全双工语音

`S1` 编码输入语音，`L1` 负责聆听与推理，`L2` 规划回复并控制发声，`S2` 生成音码。每个 120 毫秒周期包含五个 24 毫秒时隙。门控关闭时，播放静音，四路历史继续更新。

<p align="center"><img src="docs/assets/skydive-duo/duplex.png" alt="共享权重、独立历史与 120 毫秒双工时间线" width="100%" /></p>

把 16 kHz 单声道 PCM16 WAV 放到 `local/question.wav`。探测时两路文本流均使用中性输入。输出 JSON 逐周期记录起始时间、门控概率、发声状态和音码。每次运行请使用新的输出文件名。

```bash
bridging-duo speech probe "$MODELS/Bridging DUO" \
  --wav local/question.wav --mode auto --max-ticks 25 \
  --output outputs/duplex.json
```

使用 `--mode auto` 时，门控概率达到 0.55 开始发声，降到 0.35 以下转为静音。切换到 `--mode listen` 后，会话状态继续更新，每个周期输出 `[]`。要单独检验 L1 → L2 连接的作用，可对同一段 WAV 加上 `--cut l1-l2`，换一个输出路径再运行。

[门控实现](bridging_duo/speech/duplex.py) · [会话接口](bridging_duo/speech/README.md) · [校验时间线](#codec)

<a id="session"></a>

<details>
<summary>🐍 Python · 逐周期处理一段录音</summary>

每段对话各建一个 `StreamingEncoder` 和一个 `Session`。把返回的会话传给下一次 `tick`，保留缓存和门控状态。实时音频采集与播放由宿主应用调度。

```python
import os
import torch
from bridging_duo.frontend import read_wav16k
from bridging_duo.speech import Duo, Session, StreamingEncoder

directory = "../Model/Bridging DUO"
encoder = StreamingEncoder(directory)
model = Duo(directory, os.environ["DUO_LANGUAGE"])
samples = read_wav16k("local/question.wav")
frames = torch.cat((encoder.push(samples), encoder.finish()))
session = Session()
for frame in frames:
    result, session = model.tick(frame, session, mode="auto")
    print(result["probability"], result["codes"])
```

</details>

<a id="inference"></a>

## ⚡ 推理

<a id="audio-mot"></a>

### 🔊 Audio MoT · 语音识别与合成

识别可输入 WAV，也可把 `--wav` 换成 `--features local/frames.npy`，传入 12.5 Hz、形状为 `[T, 2048]` 的预计算特征。使用预计算特征时，将下方 `bridge` 命令中的 `--task asr` 换为 `--task features`。识别结果含 `token_ids`，有分词器时还会返回 `text`。

```bash
bridging-duo bridge "$MODELS" --task asr
bridging-duo speech asr "$MODELS/Bridging DUO-AudioMoT" \
  --wav local/question.wav --max-tokens 64 --output outputs/transcript.json

bridging-duo speech tts "$MODELS/Bridging DUO-AudioMoT" \
  --text "Hello" --max-ticks 80 --output outputs/acoustic.json
```

Audio MoT 合成输出 `acoustic-25hz`，每 80 毫秒两个声学码。播放需要匹配的纯声学码解码器。[Audio MoT 指南](bridging_duo/speech/README.md)

<a id="editx"></a>

### 💬 EditX · 对话与语音续写

可以直接输入文本规划，也可提供语音问题。WAV 路径先听入并生成回复规划，再由发声模型生成音码。将结果交给 DuoCodec 时，`--steps` 请取五的倍数。[EditX 指南](bridging_duo/editx/README.md)

```bash
bridging-duo bridge "$MODELS" --task render
bridging-duo editx "$MODELS/Bridging DUO-EditX" \
  --text "Hello" --steps 50 --output outputs/voice.json

bridging-duo bridge "$MODELS" --task reply
bridging-duo editx "$MODELS/Bridging DUO-EditX" \
  --wav local/question.wav --steps 50 --output outputs/reply.json
```

在 WAV 命令中加上 `--mute-l1` 可关闭 L1 的文本反馈。再用 `--mute-l1 --cut-bridge` 运行一次，同时切断 L1 到 L2 的投影。每组实验分别指定新的输出路径。

<a id="codec"></a>

## 🎧 DuoCodec 波形播放

将 [DuoCodec](https://github.com/Skywalker-yqz/DuoCodec#quick-start) 克隆到同级目录，继续使用当前环境。按实际生成的文件选择校验命令。双工时间线保留静音周期，EditX 回复需至少包含一个完整的[五码分组](https://github.com/Skywalker-yqz/DuoCodec#format)。[离线播放](https://github.com/Skywalker-yqz/DuoCodec#decode)还需单独获取 flow 和 HiFT 权重。

```bash
git lfs install
git clone https://github.com/Skywalker-yqz/DuoCodec.git ../DuoCodec
cd ../DuoCodec
python -m pip install -r requirements.txt
python -m duo_codec validate ../SkydiveDuo/outputs/duplex.json
python -m duo_codec validate ../SkydiveDuo/outputs/voice.json
cd ../SkydiveDuo
```

<a id="training"></a>

## 🏋️ 训练与微调

论文使用对齐的双轨对话训练。音码损失作用于发声区间，独立的门控学习何时发声。参考实现提供两种局部微调方法。[论文 §3.2](https://arxiv.org/pdf/2612.27098#page=7) · [单步训练示例](bridging_duo/speech/README.md)

- [`SpeechGate`](bridging_duo/speech/gate.py) 每个周期使用一个二值标签，训练发声门控头的 FP32 副本。
- [`LinkTuner`](bridging_duo/speech/adaptation.py) 只向优化器提供选定的低秩因子。单独保存其状态字典，用 `tuner.adapted()` 创建模型并开启新会话。

<details>
<summary>🏋️ Python · 用一个周期的标签更新发声门控</summary>

沿用 [Python 会话示例](#session)中的 `model` 和 `frames`。`0` 表示本周期静音，实际使用时换成与录音对齐的发声标签。更新只在内存中生效。

```python
from bridging_duo.speech import Slot, SpeechGate

slots = [Slot(frame=frames[0], control=1)] + [Slot(control=1)] * 4
with torch.no_grad():
    baseline, _ = model.forward(slots)
gate = SpeechGate(model.w)
optimizer = torch.optim.AdamW(gate.parameters(), lr=1e-4)
loss = gate.update(baseline, labels=[0], optimizer=optimizer)
gate.apply_to(model)
print(loss)
```

</details>

<a id="evaluation"></a>

## 📈 评测

[EditX 评测](bridging_duo/evaluation/README.md)的 JSONL 每行记录一段语音。下例用 `prefix_length=5` 将开头一组作为上下文，只对余下五个音码打分。

| 选项 | 输入 | 输出 |
|:---|:---|:---|
| `--validate-only` | JSONL，无需权重 | 记录数和待评分音码数 |
| 默认 | 参考音码，可选前缀 | `codec_ppl`、`top1` 和分码本困惑度 |
| `--full` | 与默认模式相同 | 额外报告全词表困惑度 `full_ppl` |
| `--joint` | 完整回复、`text`，另选 `wav` 或 `text_nats` 之一 | 额外报告文本规划与语音的联合困惑度 `joint_ppl` |

实际打分需要 EditX 权重，并设置 `DUO_LANGUAGE` 和 `DUO_VOICE`。联合评测使用 WAV 时还需设置 `DUO_RECOGNIZER`。

```bash
mkdir -p outputs
printf '%s\n' '{"codes":[12,13,1050,1051,1052,14,15,1053,1054,1055],"prefix_length":5}' > outputs/example.jsonl
bridging-duo evaluate outputs/example.jsonl --validate-only
bridging-duo evaluate "$MODELS/Bridging DUO-EditX" outputs/example.jsonl --full
```

指标归一化方式见[评测实现](bridging_duo/evaluation/metrics.py)。在仓库根目录运行以下 CPU 测试，无需外部权重。

```bash
OMP_NUM_THREADS=1 python -m unittest discover -v
```

<a id="results"></a>

## 📊 论文结果

| 实验 | 论文报告结果 |
| --- | --- |
| [27B-Fast · 12.5 Hz](https://arxiv.org/pdf/2612.27098#page=10) | 实时速度的 4.30 倍，纯文本路径漂移为 0 |
| [对称四流模型](https://arxiv.org/pdf/2612.27098#page=11) | 可训练参数从 6.58B 降至 3.63B，首次可听响应的平均延迟为 160 毫秒，中位数为 135 毫秒 |
| [27B 语言模型与 3B 发声模型](https://arxiv.org/pdf/2612.27098#page=13) | 使用参考规划的多轮对话联合困惑度为 4.04，无文本语音续写困惑度为 5.52 |

<p align="center"><img src="docs/assets/skydive-duo/latent-bridge.png" alt="零文本切桥实验与语音对话联合困惑度" width="100%" /></p>

<a id="beyond-speech"></a>

## 🌐 跨模态扩展

论文将潜在桥接扩展到视听推理、分割与深度估计，以及冻结视频扩散模型与冻结动作策略的耦合。[扩展模块](bridging_duo/extensions/README.md)提供这些实验中的部分投影层和注意力层。

<p align="center"><img src="docs/assets/skydive-duo/beyond-speech.png" alt="视听推理、视觉流、视频扩散与动作策略" width="100%" /></p>

<a id="documentation"></a>

## 📚 开发文档

| 指南 | 内容 |
|:---|:---|
| [环境配置](ENVIRONMENT.md) · [模型文件](bridging_duo/README.md) | 安装依赖、权重目录与完整性校验 |
| [外部模型](BRIDGES.md) · [音频前端](bridging_duo/frontend/README.md) | 模型版本、WAV 输入与特征提取 |
| [语音模型](bridging_duo/speech/README.md) · [EditX](bridging_duo/editx/README.md) | 流式会话、门控微调、对话与语音续写 |
| [评测](bridging_duo/evaluation/README.md) · [扩展](bridging_duo/extensions/README.md) | JSONL 打分与多模态模块 |

<a id="citation"></a>

## 📖 引用

```bibtex
@article{yu2026skydive,
  title={{Skydive Duo}: Bridge, Don't Swallow--A Differentiable Latent Harness for Frozen-LM Multimodality and Full-Duplex Speech},
  author={Yu, Qize and Cui, Ziteng and Chen, Yue and You, Alex and Zhang, Haojun and Chen, Duyu and Lu, Jiarui and Qin, Yan and Song, Wenxuan and He, Minghua and others},
  journal={arXiv preprint arXiv:2612.27098},
  year={2026}
}
```

<a id="license"></a>

## 📄 许可

Skydive Duo 自有代码、文档和模型权重均以 [CC0 1.0](LICENSE) 发布。可自由使用、修改和再分发，包括商业用途，无需署名。

我们对原始声学编码器及其他[上游组件](BRIDGES.md)不附加任何限制。请遵守各组件原有的许可条款。
