<h1 align="center"><img src="docs/assets/skydive-duo/header.png" alt="Skydive Duo" width="420" /></h1>

<p align="center">English | <a href="README.zh-CN.md">简体中文</a></p>

<h3 align="center">Bridge, Don’t Swallow – Differentiable&nbsp;Latent&nbsp;Bridging<br>for Drift-Free Multimodality and Full&#8209;Duplex&nbsp;Speech</h3>

<p align="center">
  <a href="#architecture"><img src="https://img.shields.io/badge/%F0%9F%8C%89%20Latent%20Bridging-7050ad?style=for-the-badge" alt="🌉 Latent Bridging" /></a>
  <a href="#duplex"><img src="https://img.shields.io/badge/%F0%9F%8E%99%EF%B8%8F%20Full%20Duplex-367ab5?style=for-the-badge" alt="🎙️ Full Duplex" /></a>
  <a href="#results"><img src="https://img.shields.io/badge/%E2%9A%A1%20Zero--Text%20Speech-548c38?style=for-the-badge" alt="⚡ Zero-Text Speech" /></a>
  <a href="#beyond-speech"><img src="https://img.shields.io/badge/%F0%9F%8C%90%20Beyond%20Speech-cb8625?style=for-the-badge" alt="🌐 Beyond Speech" /></a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.27098"><img src="https://img.shields.io/badge/%F0%9F%93%98%20Paper-b53f4c?style=flat-square" alt="📘 Paper" height="23" /></a>
  <a href="https://arxiv.org/pdf/2612.27098v2"><img src="https://img.shields.io/badge/%F0%9F%93%84%20PDF-b53f4c?style=flat-square" alt="📄 PDF" height="23" /></a>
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

<p align="center"><a href="#demo">Demo&nbsp;Video</a> · <a href="#speech-samples"><strong>🎧 Listen</strong></a> · <a href="#quick-start">Quick&nbsp;Start</a> · <a href="#models">Models</a> · <a href="#inference">Inference</a> · <a href="#training">Training</a>&nbsp;·&nbsp;<a href="#evaluation">Evaluation</a>&nbsp;·&nbsp;<a href="#citation">Citation</a></p>

<p align="center"><img src="docs/assets/skydive-duo/teaser.png" alt="Four-stream full-duplex speech, the differentiable latent bridge, and multimodal results" width="100%" /></p>

<a id="news"></a>

## 📰 News

- **2026-12-22** · We released [Skydive Duo](https://github.com/Skywalker-yqz/SkydiveDuo) and [DuoCodec](https://github.com/Skywalker-yqz/DuoCodec). Model weights are available on [Hugging Face](https://huggingface.co/Skywalker0410/SkydiveDuo) and [ModelScope](https://www.modelscope.ai/models/Skywalker0410/SkydiveDuo).
- **2026-12-16** · The [first preprint](https://arxiv.org/abs/2612.27098v1), [demo video](#demo), and [speech samples](#speech-samples) are available.
- **2026-12-14** · The [project page](https://skywalker-yqz.github.io/SkydiveDuo/) is live.

<a id="contents"></a>

## 🧭 Contents

- [Highlights](#highlights) · [Demo Video](#demo) · [Speech Samples](#speech-samples) · [Quick Start](#quick-start) · [Models & Download](#models)
- [Deployment Options](#deployment) · [Differentiable Latent Bridging](#architecture) · [Full-Duplex Speech](#duplex) · [Inference](#inference)
- [DuoCodec Playback](#codec) · [Training & Adaptation](#training) · [Evaluation](#evaluation) · [Paper Results](#results)
- [Beyond Speech](#beyond-speech) · [Developer Guides](#documentation) · [Citation](#citation) · [License](#license)

<a id="highlights"></a>

## ✨ Highlights

- **[Bridge, Don’t Swallow](https://arxiv.org/pdf/2612.27098v2#page=10)**<br>
  Foundation language models need neither brute-force weight mutation nor raw signal ingestion to gain new senses, because bridging specialized boundary interfaces onto a frozen LLM unlocks lossless-backbone multimodal competence at a fraction of monolithic cost.
- **[One Brain, Dual Histories](https://arxiv.org/pdf/2612.27098v2#page=12)**<br>
  Full-duplex interaction is a dual-history circuit (Duo) rather than a dual-backbone monolith, allowing one frozen LLM and one shared modality tower to listen, think silently, and speak concurrently at nearly half the adaptation footprint.
- **[The Differentiable Latent Harness](https://arxiv.org/pdf/2612.27098v2#page=15)**<br>
  Replacing monolithic swallowing and discrete text wrappers with a differentiable latent harness preserves reasoning priors, continuous semantic bandwidth, and exact end-to-end gradients across frozen layers, enabling compact bridged specialists to surpass monolithic scale.

<p align="center"><img src="docs/assets/skydive-duo/overview.png" alt="CrossLink architecture, shared language anchor, and speech benchmark comparisons" width="100%" /></p>

<a id="demo"></a>

## 🎬 Demo Video

<p align="center"><a href="https://skywalker-yqz.github.io/SkydiveDuo/#demo"><img src="docs/assets/skydive-duo/demo-cover.jpg" alt="Play the Skydive Duo full-duplex speech demo" width="100%" /></a></p>

<p align="center"><a href="https://skywalker-yqz.github.io/SkydiveDuo/#demo">▶ Watch the demo (2:40)</a> · <a href="https://skywalker-yqz.github.io/SkydiveDuo/#examples">Full-duplex video clips</a> · <a href="https://github.com/Skywalker-yqz/SkydiveDuo/releases/download/demo/Skydive_Duo.mp4">Download MP4</a></p>

<a id="speech-samples"></a>

## 🎧 Speech Samples

<p align="center"><strong><a href="https://skywalker-yqz.github.io/SkydiveDuo/#listen">▶ Listen to all 10 speech samples with transcripts</a></strong></p>

| Category | Skydive Duo-27B | Skydive Duo-313B-MoE |
| --- | --- | --- |
| Expressive speech | [▶ Reassurance](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/warm.mp3)  ·  [▶ A farewell](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/farewell.mp3) | [▶ Composure](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/calm.mp3)  ·  [▶ A tired voice](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/tired.mp3) |
| Pauses & pronunciation | [▶ Music and joy · 乐](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/music.mp3) | [▶ A pause in speech](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/pause.mp3)  ·  [▶ Two readings of 重](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/stress.mp3) |
| Code-switching | [▶ AI agent](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/agent.mp3)  ·  [▶ Coffee and a roadmap](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/coffee.mp3) | [▶ Code review](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/code.mp3) |

<a id="quick-start"></a>

## 🚀 Quick Start

Start with the CPU checks on Linux. They use synthetic inputs and run before you download a checkpoint. The Python package is `bridging_duo` and its command-line entry point is `bridging-duo`.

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

Look for `"bf16_attention": true` in the runtime report. The frontend check uses synthetic tones to verify the Mel filters and frame alignment. You can also run `python -m bridging_duo --help` from this directory. [Environment guide](ENVIRONMENT.md)

<a id="models"></a>

## 🤗 Models & Download

Download the speech checkpoints from [Hugging Face](https://huggingface.co/Skywalker0410/SkydiveDuo) or [ModelScope](https://www.modelscope.ai/models/Skywalker0410/SkydiveDuo) into `../Model`. The table uses the directory names expected by the loader. Run the following commands from `SkydiveDuo/`.

| Checkpoint directory | Size | Task | Output |
| --- | ---: | --- | --- |
| `Bridging DUO` | 14.26 GB | Four-stream duplex speech | 120 ms ticks with DuoCodec IDs or silence |
| `Bridging DUO-AudioMoT` | 6.23 GB | Recognition and synthesis | Text tokens or 25 Hz acoustic pairs |
| `Bridging DUO-EditX` | 5.80 GB | Speech dialogue and continuation | Text plan and a flat list of DuoCodec IDs |

```bash
python -m pip install "huggingface_hub>=0.34,<1.0"
export MODELS=../Model
hf download Skywalker0410/SkydiveDuo --local-dir "$MODELS"
bridging-duo verify "$MODELS" --variant "Bridging DUO" --strict
bridging-duo speech encoder "$MODELS/Bridging DUO"
```

The last command runs 120 ms of silence through the checkpoint’s own acoustic encoder and returns `"frames": [1, 2048]`. To download only this branch, add `--include "Bridging DUO/*"` to `hf download`. For the full model, connect the external components below. [Checkpoint verification](bridging_duo/verify.py)

<a id="deployment"></a>

## 🧰 Deployment Options

| Path | Required components | Check the connection |
| --- | --- | --- |
| Duplex probe | Duplex checkpoint + frozen 27B language model | `--task duplex` |
| Audio MoT | Language model + Audio MoT. WAV recognition also needs the 15B recognizer | `--task tts` · `--task features` · `--task asr` |
| EditX | Language model + EditX checkpoint + voice model. A spoken question also needs the recognizer | `--task render` · `--task reply` |
| Waveform playback | [DuoCodec](https://github.com/Skywalker-yqz/DuoCodec) + external flow and HiFT weights | [Validate the output](#codec) |

Set only the paths your task needs. The language loader accepts the indexed BF16 shards and tokenizer of [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) or a matching quantized export. See the [bridge guide](BRIDGES.md) for required revisions and file layouts. Commands default to CPU. For a compatible CUDA build, follow the [accelerator setup](ENVIRONMENT.md) and pass `--device cuda:0` to inference commands.

```bash
export DUO_LANGUAGE=/path/to/Qwen3.8-27B
export DUO_RECOGNIZER=/path/to/recognizer
export DUO_VOICE=/path/to/Step-Audio-EditX
mkdir -p local outputs
bridging-duo bridge "$MODELS" --task duplex
```

<a id="architecture"></a>

## 🌉 Differentiable Latent Bridging

At each coupled layer, a CrossLink projects a source activation through a low-rank bottleneck and adds the result to the destination stream. A frozen projection still passes gradients to its input. The language model keeps its native text head, while a separate head predicts speech codes. [Layer implementation](bridging_duo/speech/layers.py) · [Paper §3.1](https://arxiv.org/pdf/2612.27098v2#page=6)

<p align="center"><img src="docs/assets/skydive-duo/audio-mot.png" alt="Audio MoT with a frozen language tower, a speech tower, and low-rank CrossLinks" width="100%" /></p>

<a id="duplex"></a>

## 🎙️ Full-Duplex Speech

`S1` encodes incoming speech, `L1` listens and reasons, `L2` plans a response and controls vocalization, and `S2` emits audio codes. A 120 ms tick spans five 24 ms slots. A closed gate suppresses playback while all four histories advance.

<p align="center"><img src="docs/assets/skydive-duo/duplex.png" alt="Shared weights, isolated histories, and a 120 ms duplex timeline" width="100%" /></p>

Save a mono 16 kHz PCM16 WAV as `local/question.wav`. This probe uses neutral text streams. Each JSON tick records the start time, gate probability, active state, and emitted codes. Choose a new output name for each run.

```bash
bridging-duo speech probe "$MODELS/Bridging DUO" \
  --wav local/question.wav --mode auto --max-ticks 25 \
  --output outputs/duplex.json
```

For a link intervention, repeat the probe with `--cut l1-l2` and a new output path. In a host application, create one `StreamingEncoder` and `Session` per conversation and call `Duo.tick` for each frame. The host schedules live audio and playback. [Session API](bridging_duo/speech/README.md) · [Gate and tick logic](bridging_duo/speech/duplex.py)

### Python · One session per conversation

In `auto` mode the gate opens at 0.55 and closes below 0.35. This example processes a local recording one tick at a time. The returned session carries the cache, feedback token, and gate state to the next tick.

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

<a id="inference"></a>

## ⚡ Inference

### Audio MoT · Recognition and synthesis

For ASR, pass a WAV or replace `--wav` with `--features local/frames.npy` for precomputed `[T, 2048]` features at 12.5 Hz. The transcript includes token IDs and decoded text when a tokenizer is available.

```bash
bridging-duo bridge "$MODELS" --task asr
bridging-duo speech asr "$MODELS/Bridging DUO-AudioMoT" \
  --wav local/question.wav --max-tokens 64 --output outputs/transcript.json

bridging-duo speech tts "$MODELS/Bridging DUO-AudioMoT" \
  --text "Hello" --max-ticks 80 --output outputs/acoustic.json
```

Audio MoT synthesis emits `acoustic-25hz` pairs, two acoustic IDs per 80 ms. Playback requires a matching acoustic-only decoder. [Audio MoT guide](bridging_duo/speech/README.md)

### EditX · Dialogue and speech continuation

Start from a text plan or supply a spoken question. The WAV path adds a listening stage before the voice model renders the reply. Use multiples of five for `--steps` when sending the result to DuoCodec. [EditX guide](bridging_duo/editx/README.md)

```bash
bridging-duo bridge "$MODELS" --task render
bridging-duo editx "$MODELS/Bridging DUO-EditX" \
  --text "Hello" --steps 50 --output outputs/voice.json

bridging-duo bridge "$MODELS" --task reply
bridging-duo editx "$MODELS/Bridging DUO-EditX" \
  --wav local/question.wav --steps 50 --output outputs/reply.json
```

For a zero-text intervention, add `--mute-l1` to the WAV command. Repeat with `--mute-l1 --cut-bridge` to also disable the L1-to-L2 projections. Use a fresh output path for each condition.

<a id="codec"></a>

## 🎧 DuoCodec Playback

Clone [DuoCodec](https://github.com/Skywalker-yqz/DuoCodec#quick-start) next to Skydive Duo and keep the current environment active. Run the validation command for the output you generated. A duplex timeline can contain silence, while an EditX reply must contain at least one complete group. [Offline playback](https://github.com/Skywalker-yqz/DuoCodec#decode) uses separate flow and HiFT weights.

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

## 🏋️ Training & Adaptation

The paper trains on aligned two-track conversations. Speech-code loss applies to active spans, and a separate gate learns when to speak. The reference implementation exposes two local adaptation paths. [Paper §3.2](https://arxiv.org/pdf/2612.27098v2#page=7) · [Worked training steps](bridging_duo/speech/README.md)

- [`SpeechGate`](bridging_duo/speech/gate.py) takes one binary label per tick and trains an FP32 copy of the playback head.
- [`LinkTuner`](bridging_duo/speech/adaptation.py) exposes selected low-rank factors to the optimizer. Save its state dictionary separately and start a fresh session with `tuner.adapted()`.

The following gate update reuses `model` and `frames` from the [duplex example](#duplex). The label `0` marks one silent tick. Replace it with the aligned playback label for your recording. The update stays in memory.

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

<a id="evaluation"></a>

## 📈 Evaluation

This synthetic JSONL record uses the first five codes as a prefix and scores the next five. Validate the record before loading any model. The scoring command uses the EditX checkpoint with `DUO_LANGUAGE` and `DUO_VOICE` set.

```bash
mkdir -p outputs
printf '%s\n' '{"codes":[12,13,1050,1051,1052,14,15,1053,1054,1055],"prefix_length":5}' > outputs/example.jsonl
bridging-duo evaluate outputs/example.jsonl --validate-only
bridging-duo evaluate "$MODELS/Bridging DUO-EditX" outputs/example.jsonl --full
```

`--full` adds full-vocabulary loss. For `--joint`, provide a complete reference reply, its text, and either a user WAV or a precomputed plan loss in `text_nats`. The [scoring guide](bridging_duo/evaluation/README.md) specifies how the losses are normalized.

Run the CPU test suite with synthetic inputs from the repository root. No external checkpoints are required.

```bash
OMP_NUM_THREADS=1 python -m unittest discover -v
```

<a id="results"></a>

## 📊 Paper Results

| Experiment | Reported result |
| --- | --- |
| [27B-Fast · 12.5 Hz](https://arxiv.org/pdf/2612.27098v2#page=10) | 4.30× real time with zero text-path drift |
| [Symmetric four-stream model](https://arxiv.org/pdf/2612.27098v2#page=11) | 6.58B → 3.63B trainable parameters, 160 ms mean and 135 ms median first audio |
| [27B language + 3B voice](https://arxiv.org/pdf/2612.27098v2#page=13) | 4.04 joint dialogue PPL with a reference plan, 5.52 zero-text S2S continuation PPL |

<p align="center"><img src="docs/assets/skydive-duo/latent-bridge.png" alt="Zero-text bridge intervention and joint speech-to-speech perplexity" width="100%" /></p>

<a id="beyond-speech"></a>

## 🌐 Beyond Speech

The paper applies latent bridging to audio-visual reasoning, segmentation and depth, and a frozen video diffusion model paired with a frozen action policy. The [extension modules](bridging_duo/extensions/README.md) provide selected projection and attention layers for these experiments.

<p align="center"><img src="docs/assets/skydive-duo/beyond-speech.png" alt="Audio-visual reasoning, visual streams, video diffusion, and action policies" width="100%" /></p>

<a id="documentation"></a>

## 📚 Developer Guides

[Environment](ENVIRONMENT.md) · [Frozen models](BRIDGES.md) · [Model files](bridging_duo/README.md) · [Audio frontend](bridging_duo/frontend/README.md) · [Speech](bridging_duo/speech/README.md) · [EditX](bridging_duo/editx/README.md) · [Evaluation](bridging_duo/evaluation/README.md) · [Extensions](bridging_duo/extensions/README.md)

<a id="citation"></a>

## 📖 Citation

```bibtex
@article{yu2026skydive,
  title={{Skydive Duo}: Bridge, Don't Swallow--A Differentiable Latent Harness for Frozen-LM Multimodality and Full-Duplex Speech},
  author={Yu, Qize and Cui, Ziteng and Chen, Yue and You, Alex and Zhang, Haojun and Chen, Duyu and Lu, Jiarui and Qin, Yan and Song, Wenxuan and He, Minghua and others},
  journal={arXiv preprint arXiv:2612.27098},
  year={2026}
}
```

<a id="license"></a>

## 📄 License

We release our original code, documentation, and model weights under [CC0 1.0 Universal](LICENSE). You may use, modify, and redistribute them for any purpose, including commercial use, without attribution.

We impose no additional restrictions on the original acoustic encoder or other [upstream components](BRIDGES.md). Please follow their respective licenses.
