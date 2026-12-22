# Beyond speech · 语音之外

Section 4.4 and Figure 6 of *Bridging Duo* explore visual streams and action prediction. This directory contains PyTorch implementations of selected layers from those experiments. The examples use synthetic tensors. The speech checkpoints do not include these branches.

论文第 4.4 节和图 6 讨论视觉流与动作预测。本目录提供相关实验中部分核心层的 PyTorch 实现，示例使用合成张量。语音检查点不含这两个分支的权重。

## Run the checks · 运行测试

From the repository root, run the following command with PyTorch installed. All seven tests run on CPU without downloads.

在安装了 PyTorch 的环境中，从代码仓库根目录运行下列命令。七项测试均在 CPU 上执行，无需下载模型。

```bash
OMP_NUM_THREADS=1 python -m unittest bridging_duo.extensions.test_extensions -v
```

## Visual streams · 视觉流

[vision.py](vision.py) contains two components used in different experiments.

- `ViTToVProjector` maps visual encoder features into the vision tower. The language stream receives information through cross-layer projections. The default projection maps 5,120 channels to 1,536.
- `SegDepthBridgeLayer` implements one full-attention layer from the discrete segmentation and depth experiment. Segmentation and depth share visual weights and have separate causal histories. The frozen language side reads an interleaved sequence. Each visual block begins with a start token followed by a row-major grid, normally 9 × 16 codes. The mask for one visual stream cannot read the other directly.

[vision.py](vision.py) 包含两个用于不同实验的组件。

- `ViTToVProjector` 将视觉编码器特征投影到视觉塔，默认把 5,120 维映射到 1,536 维。语言流通过跨塔投影读取视觉信息。
- `SegDepthBridgeLayer` 实现离散分割与深度实验中的一个全注意力层。两种视觉流共享参数，各自保留独立的因果历史，冻结语言塔读取交错排列的序列。每个视觉块以起始标记开头，随后是按行排列的网格，通常含 9 × 16 个码。两种视觉流不能通过自身注意力直接读取对方。

```python
import torch
from bridging_duo.extensions.vision import SegDepthBridgeLayer, TowerShape, frame_positions

layer = SegDepthBridgeLayer(
    TowerShape(16, 24, 4, 2), TowerShape(8, 12, 2, 1),
    head_dim=8, rot_dim=6, rank=4,
)
# Batch, frames, streams (segmentation then depth), start + grid, width
language = torch.zeros(1, 2, 2, 4, 16)
vision = torch.randn(1, 2, 2, 4, 8)
positions = frame_positions(2, height=1, width=3)
l_out, v_out = layer(language, vision, positions)
l_cut, v_cut = layer(language, vision, positions, read_vision=False)
```

`TowerShape` takes the hidden width, feed-forward width, query head count and KV head count. The layer uses dense projections and PyTorch attention. Its language parameters are frozen at initialization, so gradients still flow through language activations. Set `read_vision=False` to disable V→L while retaining L→V. The tests check this intervention, causal ordering and clip isolation. Reproducing AVQA or caption scores also needs trained towers, recurrent layers, encoders, tokenizers and task-specific heads outside this module.

`TowerShape` 依次接收隐藏维度、前馈层维度、查询头数和键值头数。此层使用稠密投影和 PyTorch 注意力。语言参数初始化后即冻结，梯度仍可通过语言激活传播。设置 `read_vision=False` 可关闭 V→L 并保留 L→V。测试覆盖这一干预、因果顺序和片段间隔离。要复现音视频问答或描述生成成绩，还需本模块以外的已训练模型、循环层、编码器、分词器和任务输出头。

## World to policy · 世界模型到策略模型

[world_policy.py](world_policy.py) implements the trainable policy bridge and its interfaces. The default 18-layer bridge has 128,800,272 parameters. Use the small working example in [test_extensions.py](test_extensions.py) for CPU experiments.

1. Run a frozen world model from the current frame, state and prompt. Keep future observations and target actions out of this step. Pass final bridge states, video states and latent samples into `pool_world`. The default layout combines 64 bridge tokens, 144 frame tokens and 128 future-minus-first latent differences. These features are detached.
2. Call `WorldPolicyBridge` with the initial action hidden states, a callable `expert_layer(index, hidden)`, noisy actions, time, state and pooled world features. The callable should apply one frozen expert layer with its native prefix cache and time conditioning. Keep input gradients enabled. After each layer the policy buffer reads the expert and world, then writes a residual to the expert. Zero-initialized writes preserve its initial output.
3. Apply the frozen final normalization and flow head to get velocity. Wrap these steps in `flow(x, time, world_valid)` for `sample_actions`. A false mask drops world inputs while keeping the policy buffer and a learned null token. Guidance combines the linked and dropped velocities. The paper's 15.0% improvement compares guidance 1.5 with world inputs dropped on the same trained policy. It measures open-loop normalized MSE on the first seven action channels over ten action steps.

[world_policy.py](world_policy.py) 实现可训练策略桥及其接口。默认的 18 层策略桥含 128,800,272 个参数。CPU 实验可直接参考 [test_extensions.py](test_extensions.py) 的小尺寸可运行示例。

1. 用当前帧、状态和提示词运行冻结的世界模型。此步骤不接收未来观测或目标动作。将最后的桥接状态、视频状态及潜变量样本传入 `pool_world`。默认得到 64 个桥接标记、144 个帧标记和 128 个未来帧相对首帧的潜变量差分标记。这些特征均停止梯度。
2. 向 `WorldPolicyBridge` 传入动作初始隐藏状态、可调用对象 `expert_layer(index, hidden)`、加噪动作、时间、状态和池化后的世界特征。该对象应使用原生前缀缓存和时间条件执行一层冻结的动作专家，同时保留输入梯度。每层之后，策略缓冲模块读取专家与世界特征，再以残差形式写回专家。写回端口零初始化，初始输出与原专家一致。
3. 通过冻结的最终归一化层和输出头得到速度。将上述步骤封装为 `flow(x, time, world_valid)` 后交给 `sample_actions`。掩码为假时，屏蔽世界输入，同时保留策略缓冲模块和可学习的空标记。引导采样组合接通和屏蔽世界输入时的速度。论文中 15.0% 的改善是在同一已训练策略上，将引导系数 1.5 与屏蔽世界输入进行对比，指标为十个动作步前七个通道的开环归一化均方误差。

The frozen video generator, action expert, task-specific preprocessing and trained extension weights are outside this release. The checks verify layer behavior and shapes. They do not measure benchmark scores or closed-loop robot performance.

此处未附带冻结视频生成器、动作专家、任务预处理及扩展分支的已训练权重。测试验证层的行为和张量形状，不评测基准成绩或机器人闭环表现。
