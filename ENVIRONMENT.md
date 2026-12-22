# Environment and setup / 运行环境与安装

Start with the CPU steps to check the installation without downloading any weights. For accelerator inference use one of the alternatives in Section 2. All examples assume a Linux shell in the code repository root.

无需下载权重就能用第一节的 CPU 步骤检查安装。若要使用加速器，请选择第二节中适用的方案。以下示例均从代码仓库根目录的 Linux 终端运行。

## 1. Tested CPU setup / 已验证的 CPU 环境

Tested on Ubuntu 22.04 x86-64, Python 3.10.13 and the standard PyTorch 2.5.1 CPU wheel. [constraints-cpu.txt](constraints-cpu.txt) pins the five direct dependencies for this setup. It leaves transitive packages to pip. Install PyTorch first from its CPU index, then install the project from this directory.

已在 Ubuntu 22.04 x86-64、Python 3.10.13 和标准 PyTorch 2.5.1 CPU 版上验证。[constraints-cpu.txt](constraints-cpu.txt) 固定这套环境的五个直接依赖版本，间接依赖由 pip 解析。请先从 CPU 软件源安装 PyTorch，再从本目录安装项目。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c constraints-cpu.txt .
python -m pip check
bridging-duo doctor
bridging-duo frontend
OMP_NUM_THREADS=1 python -m unittest discover -v
```

`doctor` prints a JSON summary including `"bf16_attention": true` after a small attention operation. `frontend` checks a 201 × 128 Mel filter bank and 112 aligned frames. The tests use synthetic inputs. For an editable checkout replace the project installation step with `python -m pip install -c constraints-cpu.txt -e .`. The equivalent source-tree entry point is `python -m bridging_duo`.

`doctor` 执行小型注意力计算并输出 JSON，成功时包含 `"bf16_attention": true`。`frontend` 检查 201 × 128 的 Mel 滤波器和 112 个对齐帧。单元测试使用合成输入。开发时可将项目安装步骤改为 `python -m pip install -c constraints-cpu.txt -e .`。也可从代码根目录用 `python -m bridging_duo` 调用。

## 2. Accelerator options / 加速器选项

### NVIDIA CUDA

Choose a PyTorch wheel supported by your NVIDIA driver. The example below follows the [official PyTorch 2.5.1 wheel table](https://pytorch.org/get-started/previous-versions/#v251) for CUDA 12.1. Use a fresh environment. This NVIDIA example has not been tested on NVIDIA hardware for this release.

请根据 NVIDIA 驱动选择匹配的 PyTorch 版本。下例依据 [PyTorch 官方 2.5.1 安装表](https://pytorch.org/get-started/previous-versions/#v251) 选用 CUDA 12.1。请使用独立环境。本次发布未在 NVIDIA 设备上实测这套安装命令。

```bash
python3.10 -m venv .venv-cuda
source .venv-cuda/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install .
python -m pip check
bridging-duo doctor --device cuda:0
```

### Existing BF16 environments / 已安装 BF16 环境

If your existing PyTorch runtime supports BF16 scaled dot-product attention, keep that installation. Install the other direct dependencies and run a device check. These examples use a single device. The reference implementation needs no custom kernels.

已有 PyTorch 支持 BF16 缩放点积注意力时，可保留原安装。安装其余直接依赖并执行设备检查。以下示例使用单个设备，参考实现无需自定义算子。

```bash
python -m pip install numpy==1.26.4 safetensors==0.5.2 tokenizers==0.21.0 sentencepiece==0.2.0
python -m pip install --no-deps .
bridging-duo doctor --device cuda:0
```

## 3. Model checks / 模型检查

Keep the companion model repository beside this repository, or change `MODELS` below. Supply the [external models](bridging_duo/README.md) only for the selected task. Use trusted local exports. The CLI does not download weights. For Git LFS, fetch the full blobs before running the checks.

将模型仓库与本代码仓库并排放置，也可修改下面的 `MODELS`。根据所选任务提供[外部模型](bridging_duo/README.md)。请使用可信的本地导出版本。命令行不会下载权重。若使用 Git LFS，请先拉取实际文件。

```bash
export MODELS=../Model
bridging-duo doctor --model-root "$MODELS" --variant "Bridging DUO"
bridging-duo verify "$MODELS" --variant "Bridging DUO" --strict
bridging-duo speech encoder "$MODELS/Bridging DUO"
```

The encoder needs only the Bridging DUO package. A successful run reports `"frames": [1, 2048]` for 120 ms of silence. Once `DUO_LANGUAGE` points to the 27B export, run `bridging-duo speech duplex "$MODELS/Bridging DUO"` for all 64 layers. Omit `--variant` from `verify` to check all three packages.

只需 Bridging DUO 权重即可检查编码器。成功时，120 毫秒静音的输出为 `"frames": [1, 2048]`。设置 `DUO_LANGUAGE` 指向 27B 导出版本后，可运行 `bridging-duo speech duplex "$MODELS/Bridging DUO"` 检查全部 64 层。去掉 `verify` 的 `--variant` 即可校验全部三组模型。

Run [the task-specific checks](BRIDGES.md) before allocating device memory. For example, run `bridging-duo bridge "$MODELS" --task duplex --parent local/Qwen3.8-27B`. This accepts the original indexed BF16 language model or the reference quantized export. Keep external models in trusted local directories. Indexed shards must reside under the selected export or in the same Hugging Face repository’s cache.

分配显存前可先执行[各任务依赖检查](BRIDGES.md)。例如运行 `bridging-duo bridge "$MODELS" --task duplex --parent local/Qwen3.8-27B`，支持原版索引 BF16 基座与参考量化导出。请使用可信的本地目录。索引中的分片须位于所选导出目录内，或位于同一 Hugging Face 仓库的缓存中。

### Observed memory / 实测显存

These examples report peak tensor memory from PyTorch with the groupwise quantized export and short synthetic inputs. The test WAV was a 480 ms mono 16 kHz tone. Reserve extra space for allocator overhead, longer sequences and other applications. Dense BF16 weights have a different memory footprint. Loading all language weights in BF16 alone takes about 55 GB.

下表记录分组量化版本在短合成输入下由 PyTorch 统计的张量显存峰值。测试 WAV 为 480 毫秒、16 kHz 的单声道音调。实际运行请为显存池、长序列及其他程序留出余量。稠密 BF16 版本的内存需求不同，仅语言权重全部常驻就需要约 55 GB。

| Command / 命令 | Options / 选项 | Peak / 峰值 |
|---|---|---:|
| `speech asr` | `--cache-parent --max-tokens 2` | 31.56 GiB |
| `speech tts` | `--cache-parent --max-ticks 2` | 32.40 GiB |
| `speech probe` | `--cache-parent --max-ticks 1 --mode listen --cut l1-l2` | 34.24 GiB |
| `editx` | `--resident --max-tokens 3 --steps 10`, one prior turn / 一轮历史 | 57.28 GiB |
| `evaluate` | `--joint --full --resident`, 10 target codes / 10 个目标音码 | 63.40 GiB |

Start without `--cache-parent` or `--resident` when memory is limited. The code then reads language layers on demand, which can make multi-step generation slow. Use short inputs and reduce the token or tick budget first. A successful device check alone does not establish that a full model fits.

显存有限时先省略 `--cache-parent` 和 `--resident`。语言层会按需读取，多步生成可能较慢。建议先用短输入，减少词元或时间步预算。设备自检通过只表明基础算子可用，仍需为完整模型留出空间。

## 4. Verify the extracted archives / 验证解压文件

Use the same release of `Code.zip` and `Model.zip`. The optional `DuoCodec.zip` provides audio tokenization and a separate waveform interface. Use a ZIP64-capable extractor and a filesystem that supports large files. The model archive and extracted models together take about 53 GB. Reserve additional space for the Python environment and the external models. From the directory containing the downloads, check the files you obtained, then unpack them into a fresh directory.

使用同一版本的 `Code.zip` 和 `Model.zip`。可选的 `DuoCodec.zip` 提供音频编码及独立波形接口。请使用支持 ZIP64 的解压工具和支持大文件的文件系统。模型压缩包与解压内容合计约占 53 GB，请另为 Python 环境及外部模型预留空间。在下载目录中校验已获取的文件，并解压到新目录。

```bash
sha256sum --ignore-missing -c SHA256SUMS
mkdir release
python -m zipfile -e Code.zip release
python -m zipfile -e Model.zip release
if test -f DuoCodec.zip; then python -m zipfile -e DuoCodec.zip release; fi
```

After installation, use `bridging-duo verify ../Model --strict` from `release/Code`. Open `release/DuoCodec/README.md` for the optional audio dependencies. Run each example with a fresh output filename. The time to the first audible waveform reported in the paper uses an offline measurement with a dedicated causal decoder. The bundled code does not reproduce live playback latency.

安装后从 `release/Code` 执行 `bridging-duo verify ../Model --strict`。可选音频依赖见 `release/DuoCodec/README.md`。重跑示例请使用新的输出文件名。论文首声时间来自专用因果解码器的离线测量，随包代码未复现实时播放延迟。

## 5. Troubleshooting / 常见问题

| Symptom / 现象 | Action / 处理 |
|---|---|
| Missing model assets / 缺失模型文件 | Pass the repository root to `verify` and a single checkpoint directory to inference commands. / 校验传入模型仓库根目录，推理传入具体模型目录。 |
| Manifest mismatch / 清单不匹配 | Use matching code and model revisions. Preserve LF line endings in `SHA256SUMS`. / 使用配套代码与模型版本，保持清单的 LF 换行。 |
| Missing language weights / 缺失语言权重 | Check the export layout and tokenizer in the [dependency guide](bridging_duo/README.md). / 对照[依赖说明](bridging_duo/README.md)核实导出格式及分词器。 |
| Empty codes / 没有音码 | A quiet Bridging DUO gate or an empty plan may intentionally produce no codes. Check the input format and selected mode. / Bridging DUO 静音门控或空规划都可能输出空音码。先检查输入格式和模式。 |
