# ForgeRL GRPO

独立安装的 Algorithm 插件，通过 `forgerl.algorithm` 入口点注册为 `grpo`。
实现元数据、配置、生命周期、组内 Advantage、Clip 策略损失和 k3 KL 正则项。
输入模型计算好的 logprob，返回可反向传播的标量；模型加载和优化器更新由 Trainer 负责。

## 安装与查看

使用已安装 ForgeRL 和开发依赖的环境，在仓库根目录执行：

```powershell
python -m pip install --no-deps --no-build-isolation ./examples/grpo
forgerl plugin inspect grpo --kind algorithm
python -m build --no-isolation examples/grpo
```

安装后新启动的命令可发现插件，无需修改或重新构建核心源码；运行中的进程需重新发现或重启。
卸载 `forgerl-grpo` 后，新进程不再发现此插件；指定缺失插件时报告配置错误，不自动选择其他算法。

## 配置与业务方法

| 选项 | 约束 |
| --- | --- |
| advantage_epsilon | 默认 1e-6，有限正数 |
| clip_ratio | 默认 0.2，有限且在 (0,1) 内 |
| kl_coef | 必填、有限正数；不能默认为零或静默禁用 KL |

拒绝 bool、字符串和未知字段。配置取值仅由 `validate_plugin_options` 在上层校验，
`managed_plugin` 检查配置模型并管理生命周期；compute 不重复校验 config 或初始化状态。

```python
from typing import cast

from forgerl.config.models import PluginSelection
from forgerl.runtime.discovery import discover_plugins
from forgerl.runtime.lifecycle import managed_plugin
from forgerl.runtime.validation import validate_plugin_options
from forgerl.sdk import AlgorithmPlugin, PluginContext, PluginKind

registry = discover_plugins()
descriptor = registry.get(PluginKind.ALGORITHM, "grpo")
config = validate_plugin_options(
    PluginSelection(plugin="grpo", options={"kl_coef": 0.01}),
    kind=PluginKind.ALGORITHM,
    registry=registry,
)
with managed_plugin(descriptor, PluginContext(config)) as plugin:
    # trajectories 已评分，current_logprobs / reference_logprobs 为对齐的 [B,R] Tensor。
    # current_logprobs 来自当前模型前向，必须保留梯度；reference 固定为训练起点。
    loss = cast(AlgorithmPlugin, plugin).compute_loss(
        trajectories,
        new_logprobs=current_logprobs,
        ref_logprobs=reference_logprobs,
    )
    loss.backward()
```

Runtime/Trainer 通过 SDK `AlgorithmPlugin` 调用，不导入具体插件。算法不执行 optimizer.step()；
上述 0.01 是示例系数，不是内置默认值。每批只做一次优化器更新。

`compute_advantages(TrajectoryBatch) -> Tensor[B]` 按 `group_ids` 分组，返回
`(reward - group_mean) / (group_std(correction=0) + advantage_epsilon)`。
保留原顺序、float32 dtype 与设备，结果不参与奖励侧求导，不修改输入。
例如奖励 `[0, 10, 1, 12]`、组 ID `[10, 42, 10, 42]` 得到接近 `[-1, -1, 1, 1]` 的结果；
相同奖励返回零。epsilon 置于标准差之外，期望值应包含 epsilon 的影响。

调用方保证轨迹结构有效、组完整且组内 Prompt 相同。当前没有训练接纳入口，插件先负责拒绝
缺失奖励和不足两个回答的组；不在私有函数重复校验 Tensor 的类型、形状或输入有限性。
新计算结果非有限时抛 `ProtocolViolationError`。重复初始化抛 `PluginExecutionError`；
关闭可重复，关闭后可以重新初始化。计算调用必须发生在初始化与关闭之间；越过该前置条件
直接调用不保证友好错误分类，不为这种误用每次判断 config。异常时不返回部分结果。

`compute_loss(trajectories, *, new_logprobs, ref_logprobs) -> Tensor` 先计算 Advantage，再按
`ratio=exp(new-old)` 得到 Clip 策略项；令 `d=ref-new`，KL 使用 `expm1(d)-d`，
总损失为有效 Token 上 `mean(-min(ratio*A, clip(ratio)*A) + kl_coef*KL)`。
Prompt/Padding 不参与计算，首个实际 EOS 参与计算。old、reference 和奖励不接收梯度。
奖励全相同时策略项为零，但参考策略与当前策略不同时 KL 仍可能产生梯度。

Tensor 形状、设备、采样 Token 对齐和模型版本由 Trainer 保证，不在数学函数重复校验。
损失归约拒绝零有效 Token，并检查新 Ratio 和总 Loss 是否有限，避免指数溢出或 NaN 梯度。
当前没有实现实际模型版本接纳检查、模型前向、参考模型加载或训练恢复。

## 检查

```powershell
python -m pytest examples/grpo/tests -q
python -m pytest tests/integration/test_grpo_installed.py -q
```

安装集成测试复用当前依赖，在临时虚拟环境离线安装核心和本包，从仓库外验证真实发现、配置、
生命周期与 Advantage，并运行包内测试。需要 pip、setuptools >= 77.0.3、wheel 及主仓库开发依赖。

KL 是固定训练起点参考策略的采样 Token k3 正则项，不是完整词表的精确 KL；不声称任意离策略
条件下数值或梯度无偏。数学契约见 [ADR-0013](../../docs/adr/0013-grpo-loss-contract.md) 和
[CPU GRPO 契约](../../docs/design_notes/grpo最小实现.md)。真实模型概率对齐和完整训练尚未验证。
