# ForgeRL CPU PyTorch Trainer

独立安装的 CPU Trainer，通过 `forgerl.trainer:pytorch` 发现。实现当前/冻结参考模型初始化、
Response logprob 重算、算法调用、反向传播、Adam 更新、梯度裁剪、指标与当前模型导出。
版本协调、原子权重发布和 Checkpoint 恢复不在本插件当前实现中。

## 安装

在仓库根目录、已安装 ForgeRL 的环境中执行：

```powershell
python -m pip install -e "./examples/pytorch_trainer[models]"
forgerl plugin inspect pytorch --kind trainer
```

`models` 安装 Transformers；管理命令、构造函数与替身测试不会导入该可选引擎。
初始化只接受本地完整模型目录，CPU、float32 固定，不访问 Hub 下载。
| 配置 | 约束与消费位置 |
| --- | --- |
| weights_path | 必填非空字符串，本地完整模型目录，初始化时加载 |
| learning_rate | 默认 1e-6，有限正数，用于初始化一次 Adam |
| max_grad_norm | 默认 1.0，有限正数，用于更新前梯度检查与裁剪 |

配置拒绝未知字段及类型转换；路径原样保留，目录存在性由实际加载入口检查。
不提供 device、use_lora、policy_version、优化器类型或未实现功能的开关。

## 调用

```python
from typing import cast

from forgerl_pytorch_trainer import PyTorchTrainer

from forgerl.config.models import PluginSelection
from forgerl.runtime.discovery import discover_plugins
from forgerl.runtime.lifecycle import managed_plugin
from forgerl.runtime.validation import validate_plugin_options
from forgerl.sdk import AlgorithmPlugin, PluginContext, PluginKind, TrainerBackend

registry = discover_plugins()
config = validate_plugin_options(
    PluginSelection(plugin="pytorch", options={"weights_path": "本地模型目录"}),
    kind=PluginKind.TRAINER,
    registry=registry,
)
with managed_plugin(registry.get(PluginKind.TRAINER, "pytorch"), PluginContext(config)) as plugin:
    trainer = cast(PyTorchTrainer, plugin)
    current_logprobs = trainer.compute_logprobs(trajectories)
    reference_logprobs = trainer.compute_reference_logprobs(trajectories)
    # algorithm 是调用方通过 Registry 获取、配置并初始化的算法实例。
    metrics = cast(TrainerBackend, plugin).train_step(trajectories, algorithm)
    # 仅在上一步正常返回后协调版本与发布；下面只导出模型到尚不存在的目录。
    cast(TrainerBackend, plugin).save_model("outputs/new-model-directory")
```

SDK TrainerBackend 提供 train_step 和 save_model；Runtime 不导入具体插件。
具体 compute_logprobs 方法保留用于诊断，不属于所有 Trainer 都必须实现的额外接口。

train_step 自行计算两种 logprob 并调用 AlgorithmPlugin，不需要调用方提前计算。
上例前两次前向仅展示诊断用法，实际训练时可省略，直接调用 train_step。

每步执行 zero_grad -> reference/current 前向 -> 算法 Loss -> torch.autograd.backward ->
clip_grad_norm_(error_if_nonfinite=True) -> Adam.step，最后清理梯度。优化器只在初始化时创建，
不会每步丢失动量状态；参考参数不进入优化器。返回 loss、裁剪前 grad_norm、reward_mean、
response_tokens、learning_rate 与 step_seconds。loss 为更新前数值，返回指标不持有计算图。
Loss 或奖励相同不构成跳步条件；零梯度步骤正常完成也不保证参数改变。

## 数据和梯度

`response_logprobs(model, trajectories) -> Tensor[B,R]` 也从本包导出，方便独立概率核对。
Prompt 左 Padding、Response 右 Padding，以 `attention_mask.cumsum()-1` 构造位置编号，
无效位置设为零。拼接后前向使用 `use_cache=False`，取 logits 的 `[P-1:P+R-1]`，
逐词表 log_softmax 后 gather 实际 Response Token。首个实际 EOS 根据 mask 保留，PAD/EOS 可共用 ID。
输出 float32，Response Padding 为零。先屏蔽无效 logits 再计算 log_softmax，避免无效 NaN 污染梯度。

辅助函数内部不关闭梯度、不重新分词、不切换模型模式。初始化时两个模型均设置 eval；
当前模型可求导，参考模型参数冻结，参考计算入口还使用 no_grad。eval 不等于 no_grad。
两份模型分别从同一不可变快照加载；后续当前参数变化不会主动同步到参考模型。

调用方提供合法 CPU 轨迹与匹配的词表、Token 身份和模型来源，计算方法不重新校验配置、
生命周期或轨迹 Schema。新引擎输出的 logits 对齐错误或有效位置概率非有限时明确失败。
目录不存在、加载失败或不支持的 encoder-decoder 模型在初始化入口失败；重复初始化拒绝，
关闭幂等。只有双模型加载成功才发布实例状态，初始化中途失败可安全清理。

不重复校验上层配置、生命周期和合法输入；算法输出的有限标量及新梯度在使用边界检查。
更新前异常不改变模型参数，梯度仍会清理；优化器执行中的异常可能留下部分更新，调用方应终止
运行，不应盲目重试、递增版本或发布。save_model 拒绝已有目录，失败可能留下未发布的部分目录。
导出只包含当前模型，不是保存了优化器/参考模型/RNG 的 Checkpoint，supports_checkpoint 仍为 False。

本阶段不验证 RL policy_version 与实际权重的对应关系；调用方负责当前批次接纳、每批一次更新、
版本与发布。GPU、LoRA、恢复和并发访问尚未支持。安装/卸载后重新发现或重启，无需修改核心源码。

## 验证

```powershell
python -m pytest examples/pytorch_trainer/tests -q
python -m pytest tests/integration/test_pytorch_trainer_installed.py -q
python -m build --no-isolation examples/pytorch_trainer
```

安装集成测试使用临时环境离线安装并从仓库外执行 CLI 和包内测试，不修改日常开发环境。
需要现有 PyTorch、Pydantic、pytest、pip、setuptools >= 77.0.3 与 wheel；不需要模型或网络。
真实模型对齐使用 `check_logprobs.py --weights-path 本地快照目录`，与默认 CPU CI 测试分开执行。

在安装本包 models extra 和已有 Hugging Face Rollout 插件后，从仓库根目录运行：

```powershell
python examples/pytorch_trainer/check_logprobs.py --weights-path 本地快照目录 --output outputs/trainer-prob-check.json
```

使用 `--output` 时父目录需已存在；省略该选项则只打印结果。脚本不下载模型、不评分、不进行更新。
2026-12-08 使用缓存 SmolLM2-135M-Instruct、revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`，
PyTorch 2.14.1 / Transformers 5.24.0，在临时安装环境完成离线对齐：4 条回答、16 Token，
最大 logprob 误差 `9.775e-6`，ratio 范围 `[0.9999949, 1.0000098]`；初始参考与当前模型、
批量与逐条无 Padding 前向均对齐。这不是实际参数更新或训练效果验收。

## 单步更新与导出验证

安装数学 Reward、GRPO 和 HF Rollout 插件后运行：

```powershell
python examples/pytorch_trainer/train_smoke.py --weights-path 本地快照目录 --output outputs/trainer-step-check.json
```

脚本最多尝试四组问题，每组真实采样四个单 Token 回答，用严格匹配评分；没有奖励差异时明确失败。
只对选中批次做一次 GRPO 更新，核对非零梯度、当前 logprob 改变、参考不变和模型导出重载一致。
导出权重位于自动清理的临时目录，不保留大模型副本。诊断学习率显式取 1e-4、KL 系数 0.01，
只用于验证链路，不是训练效果或推荐超参数。该脚本不推进 policy_version、不做原子发布或恢复。

完整行为、失败边界和已知限制见 [ADR-0015](../../docs/adr/0015-cpu-trainer-step.md)。

2026-12-08 离线使用上述 SmolLM2-135M 快照完成一次实际更新：`0+0=` 的真实采样回答为
`5`、`im`、`0`、`5`，严格匹配奖励 `[0,0,1,0]`；裁剪前梯度范数 `37.96`，
更新后 logprob 最大绝对变化 `3.927`。参考输出不变，导出模型重载对齐。
结果位于 `outputs/trainer-step-check.json`。此前两次预检无奖励差异，均未执行更新；
保留失败记录，不将它们作为成功训练。单步诊断不证明模型效果提升。
