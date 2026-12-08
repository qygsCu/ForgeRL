# CPU GRPO 算法插件与训练契约

本次 MVP 使用 CPU、float32 和单进程串行执行，复用现有生成、奖励、轨迹与插件管理能力。GRPO 必须实现为通过 `forgerl.algorithm` 发现的插件，并在策略损失中启用 KL 正则项。

负责人已确认固定训练起点参考策略、k3 KL 正则项及每批一次优化器更新。已实现独立 GRPO 插件、组内 Advantage、Clip Policy Loss、k3 KL 和最小 SDK Loss 协议；实际 KL 系数由用户显式配置。CPU Trainer 和多步串行 Runtime 已接通生成、评分、更新、版本协调、完整权重发布与加载；Checkpoint 恢复尚未实现。

## 1 已确认的范围

| 项目 | 决定 |
| --- | --- |
| 执行方式 | CPU、float32、单进程串行 |
| 算法组织 | Algorithm 插件，复用 Registry、Entry Points、配置校验与生命周期 |
| 轨迹输入 | 复用 `TrajectoryBatch`，本阶段不新增持久化轨迹字段 |
| 分组 | 同一 Prompt 的回答使用相同 `group_ids`，组 ID 不要求连续，组员不要求相邻 |
| Advantage | 组内中心化并除以总体标准差加 epsilon；`correction=0`，epsilon 为 `1e-6` |
| 策略目标 | Token 级概率比与 Clip，裁剪范围 `[0.8, 1.2]` |
| KL | 必须启用；实际训练配置的 KL 系数必须为有限正值 |
| 归一化 | 有效 Response Token 的损失总和除以有效 Token 总数 |
| 评分失败 | 本次训练入口遇到无效评分时整批失败，不补零、不交付不完整组 |
| 梯度 | 当前策略 logprob 保留梯度；旧策略 logprob、奖励、Advantage 与参考策略输出固定 |

按有效 Token 归一化是本项目当前选择，和原始 GRPO 先按每条回答长度归一化、再按回答求均值的方式不同。回答长度不同时，二者赋予各条回答的权重不同。本阶段不提供多种 Loss 类型配置。

评分失败即整批终止沿用现有 smoke 的行为；ADR-0010 中训练侧丢弃失败组的方案不在本次实现范围，不能据此声称已支持组过滤。

## 2 插件位置与依赖边界

已采用现有独立示例包布局：

```text
src/forgerl/sdk/algorithms.py                 # 已实现的最小 Algorithm Protocol
examples/grpo/
  pyproject.toml                            # 独立构建、依赖与入口点
  README.md
  src/forgerl_grpo/
    __init__.py
    algorithm.py                            # 元数据、配置、生命周期、业务方法
    advantages.py                           # 已实现的内部数学函数
    loss.py                                 # Clip 策略损失与 k3 KL
  tests/
    test_advantages.py
    test_loss.py
tests/integration/test_grpo_installed.py      # 真实安装与发现验收
```

`src` 是 Python 源码布局，和是否为插件没有冲突。插件成立的依据是通过公共契约、独立配置、入口点及生命周期被调用，而不是目录名。`src/forgerl/builtin_plugins/algorithms/grpo.py` 也可以承载内置插件；独立示例包能直接复用 Reward 和 Rollout 已有的打包、安装与测试方式，因此建议本次选用独立包。

实际入口点声明如下：

```toml
[project.entry-points."forgerl.algorithm"]
grpo = "forgerl_grpo:GRPOAlgorithm"
```

依赖方向为 `GRPO 插件 -> SDK` 和 `Runtime/Trainer -> SDK`。Runtime 不导入 `forgerl_grpo`，不根据 `algorithm_name == "grpo"` 分支。插件只依赖公开契约，不调用 Runtime 私有方法。

## 3 三种策略与 logprob

| 策略 | 含义 | 使用位置 | 更新行为 |
| --- | --- | --- | --- |
| 生成策略 old | 本批轨迹实际采样时的策略 | Probability Ratio 的分母 | `old_logprobs` 在本批训练期间固定 |
| 当前策略 current | 正在优化的模型 | Ratio 分子、KL 正则项 | 优化器更新 |
| 参考策略 reference | 约束策略偏移的基准 | KL 正则项 | 固定为训练开始时的模型快照 |

参考策略不等于每轮的生成策略。即使初始时两者权重相同，后续也不能把 `old_logprobs` 当作参考 logprob 使用。

建议由 Trainer 持有参考模型，固定参数并关闭其梯度；对实际采样的相同 Prompt 和 Response Token 计算参考 logprob。模型加载与前向执行由后端负责，Algorithm 插件只接收计算好的张量，不加载 Transformers 模型、不创建优化器、不保存 Checkpoint。

参考模型固定为训练起点；恢复时必须识别和加载同一参考快照，不得把当前训练权重重新指定为参考权重。参考身份的具体持久化方式留到 Checkpoint 实现时落实。

## 4 Advantage 与策略目标

对组 g 中的回答 i：

```text
A_i = (reward_i - mean(rewards_g)) / (std(rewards_g, correction=0) + 1e-6)
ratio_i,t = exp(new_logprob_i,t - old_logprob_i,t)
surrogate_i,t = min(ratio_i,t * A_i, clip(ratio_i,t, 0.8, 1.2) * A_i)
policy_loss = -sum(surrogate[response_mask]) / num_valid_tokens
```

实现按组 ID 关联，不依赖 `reshape(-1, group_size)`。目前尚无训练接纳入口，插件在分组计算中拒绝少于两个回答的组，并在入口拒绝缺失奖励；组完整性、期望组大小及组内 Prompt 相同仍由调用方保证。算法不重复校验整份轨迹的结构与输入元素。

有效位置应先选出，再计算概率比和损失；Prompt 与 Response Padding 均不参与归一化。保留首个实际 EOS 及其概率，不能通过 `token_id != pad_id` 推断有效性，因为 PAD 与 EOS 可以相同。

有效 Token 总数为零时必须明确失败。现有 `TrajectoryBatch` 只校验部分结构与内容，构造成功不证明所有训练接纳条件成立。

## 5 KL 正则项方案

负责人已确认以下 k3 方案，现已实现；只消费参考 logprob，不在算法中创建参考模型。

### 采样 Token 的 k3 正则项

目标方向为当前策略到参考策略，即 `D_KL(current || reference)`。对实际采样 Token，令：

```text
d_i,t = ref_logprob_i,t - new_logprob_i,t
kl_sample_i,t = exp(d_i,t) - d_i,t - 1
kl_loss = sum(kl_sample[response_mask]) / num_valid_tokens
total_loss = policy_loss + kl_coef * kl_loss
```

数值实现使用 `expm1(d) - d`，减少 d 接近零时直接相减的误差。`ref_logprobs` 固定，`new_logprobs` 保留梯度；`kl_coef` 必填且必须为有限正值，不以未经验证的默认值替代实验决策。

该公式使用选中 Token 的概率，是 GRPO 常用的采样正则项，不是对完整词表求和得到的精确条件 KL。样本来自 old 策略；即使更新前 current 与 old 一致，更新后固定样本也不再来自 current。不能将其数值或直接反向传播的梯度，宣称为任意离策略条件下真实 KL 及其梯度的无偏估计。本次每批只执行一次优化器更新，不复用旧轨迹做多轮训练；精确词表 KL 和额外的重要性修正留待独立讨论。

另一方案是在每个采样前缀处对整个词表计算 `sum(p_current * (logp_current - logp_reference))`。它给出该前缀下的精确条件 KL，但需要两侧的词表分布，增加计算、内存与数据接口成本。若当前目标是验证训练闭环，建议先采用选中 Token 的 k3 方案，并准确记录其含义。

KL 超出可表示范围或损失非有限时应明确失败，不能静默截断 KL 或将其清零。

### 启用 KL 后的行为变化

同组奖励全相同时，Advantage 与策略梯度项为零，但当前策略偏离参考策略时，KL 仍可能产生梯度。因此不能因本批奖励相同就直接跳过整个训练步骤。初始 current、old、reference 完全相同时，KL 值和该正则项对当前 logprob 的梯度才为零。

CPU 训练需要增加参考模型前向和模型内存。可在同一轮内先用无梯度前向计算参考 logprob，再建立当前模型的训练计算图，避免同时保留两份前向图；实际耗时与内存仍需实测。

## 6 当前业务方法与后续 Algorithm 接口

已有 `PluginKind.ALGORITHM`、插件描述对象、Registry、发现和配置校验直接复用。SDK 已增量导出 `AlgorithmPlugin`，API 版本仍为 1.0；已有插件的接口和发现规则不变。

接口为 `compute_loss(trajectories, *, new_logprobs, ref_logprobs) -> Tensor`，输入既有轨迹与对齐的 `[B,R]` 当前/参考 logprob，返回可反向传播的标量。GRPO 自身还提供 `compute_advantages(TrajectoryBatch) -> Tensor[B]`。未引入 `AlgorithmServices`、`ModelCollection`、`TrainBatch` 或 `LossOutput`。

当前决策见 [ADR-0013](../adr/0013-grpo-loss-contract.md)。Trainer 从 Registry 获取实例并通过 SDK Protocol 调用。配置在上层校验一次，`managed_plugin` 管理初始化与关闭，计算方法用 cast 表达前置条件，不重复判断 config 类型、取值或 None。Tensor 对齐、设备与真实策略版本由 Trainer 保证；保留新计算结果的有限性检查，不把合法输入等同于计算不会溢出。

## 7 测试与验收

### 数学测试

- `[0, 1]` 的组内 Advantage 接近 `[-1, 1]`；相同奖励得到有限的零值。
- 组 ID 非连续、组员交错和样本重排不会改变对应关系。
- 与 Python 标量循环计算的参考值对齐，覆盖正负 Advantage 与两侧 Clip。
- 改变或增加 Padding 不影响损失和有效位置梯度，Padding 梯度为零。
- old、reference、奖励与 Advantage 不接收损失梯度。
- current 与 reference 相同时，k3 值与其对当前 logprob 的梯度为零。
- 令 `ref_logprob - new_logprob = log(2)`，k3 应为 `1 - log(2)`，梯度方向正确。
- Advantage 全零而 current 偏离 reference 时，KL 项仍能影响总损失与梯度。
- 总损失满足 `policy_loss + kl_coef * kl_loss`，系数取明确的正测试值。
- 零有效 Token 与有效位置非有限损失明确失败。

测试阈值需要写入用例。微小值、梯度检查与独立数学参考可使用 float64，实际执行仍使用 float32。

### 真实模型概率对齐

使用同一个已解析模型快照和 tokenizer，先逐条无 Padding 重算，再验证含不同 Prompt 长度的批量轨迹。训练前 current 与 old 权重相同，所有有效 Response Token 的 ratio 应接近 1。参考模型初始相同时还需核对 reference logprob，并验证初始 KL 接近零。

前向预测 Response 的 logits 切片为 `[P-1:P+R-1]`；左 Padding 时位置编号从 attention mask 累加构造。生成与重算均使用 eval 模式；eval 不关闭梯度。诊断调用可以使用 no_grad，正式训练的当前策略前向不能关闭梯度。

对比直接使用采样 Token ID，不解码后重新分词。绝对误差 `1e-4`、相对误差 `1e-5` 作为初始诊断阈值，实测失败时先检查语义与执行差异，不直接放宽阈值。

### 安装与插件接入

独立构建 GRPO 包，安装到临时环境，通过真实 entry point 发现、配置校验、初始化和业务调用。验证未知选项、非正或非有限 KL 系数、生命周期错误及关闭清理。Runtime 不得新增按算法名称分支，也不修改生成和奖励插件的公共契约来承载算法私有字段。

## 8 实施状态与决策记录

### 决策：CPU GRPO 使用算法插件并启用 KL

- 要解决的问题：把既有生成、奖励和轨迹数据接入可扩展且有明确数学语义的训练目标。
- 当前场景与约束：单人六小时 MVP，CPU、float32、串行运行，复用已存在的插件管理能力。
- 最简单替代方案：普通数学函数可先验证计算，但若由 Runtime 直接导入具体算法，将偏离已确认的插件边界；把函数作为插件内部实现即可保留简单性。
- 选择方案及理由：独立 Algorithm 插件、SDK 最小 Loss 协议、固定训练起点参考策略、k3 KL 和每批一次优化器更新。配置仅在上层校验，数学契约见 ADR-0013。
- 核心不变量：old、current、reference 语义分离；只有 current 接收梯度；有效 Token Mask 决定损失与归一化；插件只依赖公开 SDK。
- 验证证据：独立安装集成测试已通过，内部执行插件数学、Clip、KL、梯度、配置和生命周期测试，并通过 SDK 调用损失及 backward；CPU Trainer 框架已完成下方所记真实模型概率对齐。
- 已知代价和风险：参考模型增加 CPU 内存与前向耗时；采样正则项不等于精确词表 KL；新增业务 Protocol 涉及跨模块契约。
- 何时重新评估：引入多轮更新、第二个算法、LoRA、并发训练或测出真实资源瓶颈时。
- 状态：插件化、CPU 范围、GRPO、Trainer 更新及串行版本发布/加载为 Required 且已实现；恢复尚未实现。

参考：[TRL GRPO 的 KL 与损失公式](https://huggingface.co/docs/trl/grpo_trainer)、[PyTorch 标准差参数](https://docs.pytorch.org/docs/stable/generated/torch.std.html)。参考实现只用于核对数学语义，不要求引入 TRL 依赖。

### 早期插件骨架与 Advantage 验证记录（2026-12-08）

环境：Windows、ForgeRL Python 3.11 CPU 环境。

- `python -m pytest tests/integration/test_grpo_installed.py -q -p no:cacheprovider`：通过。临时环境安装核心和独立包，从仓库外验证 CLI 和业务方法，并运行包内测试；未安装到日常开发环境。
- `python -m pytest -q -p no:cacheprovider`：491 项通过；插件包内用例由安装集成测试另行执行。
- `python -m ruff check .` 与 `python -m ruff format --check .`：通过，74 个文件符合格式。
- `python -m mypy src examples/grpo/src`：23 个源文件通过。
- `python -m build --no-isolation --outdir outputs/grpo-build examples/grpo`：sdist 和 wheel 构建通过。
- 尚未验证或实现 KL、Policy Loss、真实模型概率对齐、GPU 或远端 CI；不据此宣称训练闭环完成。

### 完整 GRPO 损失验证记录（2026-12-08）

本轮补齐 Clip Policy Loss、k3 KL、最小 SDK Algorithm Protocol，并将配置及初始化前置条件留在上层。早期记录中的 Loss/KL 缺口已由本轮补齐。

- `python -m pytest tests/integration/test_grpo_installed.py -q -p no:cacheprovider`：通过。真实安装、配置、SDK 调用和 backward 验证成功，内部执行全部插件用例。
- `python -m pytest -q -p no:cacheprovider`：491 项通过，包内用例由集成测试另行执行。
- `python -m ruff check .`、`python -m ruff format --check .`：通过，78 个文件符合格式。
- `python -m mypy src examples/grpo/src`：25 个源文件通过。
- 临时副本中将 k3 的 `expm1(d) - d` 改为 `expm1(d) + d`，已知值与梯度测试失败；恢复后通过，未修改仓库源文件。
- 剩余缺口：真实模型概率对齐、参考模型加载、Trainer、Checkpoint、GPU 与远端 CI；当前验证不证明训练闭环完成。

### CPU Trainer 与真实概率对齐记录（2026-12-08）

本轮实现 `examples/pytorch_trainer` 框架及 `response_logprobs`，补齐早期记录中的参考模型加载和概率对齐缺口，未实现优化器更新。

- 本地快照：SmolLM2-135M-Instruct，revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`。
- 全程离线，临时环境安装核心、Rollout、Trainer，复用现有 PyTorch 2.14.1、Transformers 5.24.0；未修改日常开发环境。
- 4 条回答、16 个有效 Response Token；生成与重算 logprob 最大绝对误差 `9.775161743164062e-06`。
- 概率比范围 `[0.9999948740005493, 1.0000097751617432]`，通过 `atol=1e-4, rtol=1e-5` 的 logprob 对齐断言。
- 初始参考模型与当前模型对齐；批量含左 Padding 与逐条无 Padding 计算对齐。
- 替身测试验证梯度路径、PAD/EOS、提前 EOS、新引擎错误、冻结参考、部分加载失败与上层一次配置校验；真实安装集成测试通过。
- Ruff、格式检查通过（85 文件）；核心、GRPO、Trainer 共 27 源文件的 mypy 通过。
- 全量回归 `python -m pytest -q -p no:cacheprovider`：492 项通过，Trainer 包内用例由安装集成测试另行执行。
- 诊断结果保存在被 Git 忽略的 `outputs/trainer-prob-check.json`，复现入口见 Trainer 包 README。
- 这完成了最初 00:00–01:10 的概率对齐验收；真实模型 backward/参数更新、权重发布、恢复、GPU 与远端 CI 仍未验证。

### CPU Trainer 单步更新与导出记录（2026-12-08）

本轮实现 `TrainerBackend.train_step` 与 `save_model`，数学与边界见 [ADR-0015](../adr/0015-cpu-trainer-step.md)。初始化时创建一次 Adam，参考参数冻结，计算路径不重复校验配置。梯度在更新前检查并裁剪，步骤结束清理；优化器中途失败不承诺事务回滚。

- 先后使用四组聊天提示、四组简单算式进行单 Token 预检，未找到组内奖励差异，均停止且未宣称有效更新；第二次采样明细保留在 `outputs/trainer-step-check-failed.json`。
- 后续选择合法任务 `0+0=`、参考答案 `0`，真实采样回答为 `5`、`im`、`0`、`5`；现有 math_reward 严格匹配得到 `[0,0,1,0]`，没有修改评分规则或手填奖励。
- 使用同一 SmolLM2-135M 快照，learning_rate 显式取 1e-4，max_grad_norm 为 1.0，kl_coef 为 0.01，仅用于验证链路。
- 单步更新前 Loss 为 `-3.427267074584961e-07`，裁剪前梯度范数 `37.96367645263672`；Loss 近零不表示无梯度。
- 更新后有效 Token logprob 最大绝对变化 `3.926950454711914`，参考模型输出保持不变；导出后用 HF 独立重载，输出与更新后的模型对齐。
- 原始结果为 `outputs/trainer-step-check.json`；未推进 policy_version，未执行原子发布。临时完整权重已自动清理，保留小型 JSON 结果。
- 该单步诊断不证明训练效果、准确率提升或上述学习率适合正式实验；真实多步版本接纳、恢复、GPU 与远端 CI 仍待验证。
- 全仓回归 `python -m pytest -q -p no:cacheprovider`：492 项通过，Trainer 包内优化器、裁剪、失败与导出用例由安装集成测试另行运行。
- Ruff 与格式检查通过（89 文件）；核心、GRPO、Trainer 共 28 源文件的 mypy 通过。

### 多步串行 Runtime 验证记录（2026-12-08）

负责人确认采用 SDK `RolloutBackend.load_weights(WeightSnapshot)`，决策见 [ADR-0016](../adr/0016-serial-runtime-weight-loading.md)。核心不依赖具体后端，通过持续复用的四种插件完成生成、评分、训练、发布和加载；组装函数复用既有轨迹，只在责任入口验证动态版本和实际制品。

- `run_serial_training` 唯一维护确认的训练版本；初始 v0 由 Trainer 实际导出并加载到 Rollout，后续每次正常 optimizer.step 返回后递增版本。
- 本地完整模型 Manifest 绑定版本、文件集合与内容 SHA-256；加载完成前不切换实际模型版本。临时目录完成后原子重命名，再替换 latest.json；这不是可恢复 Checkpoint。
- 真实验证：SmolLM2-135M-Instruct 同一缓存 revision，CPU/float32，group_size=8，learning_rate=1e-6，三个顺序更新。
- 轨迹版本 `[0,1,2]`，更新后版本 `[1,2,3]`；发布和加载 v0、v1、v2、v3 共四份完整制品，最终状态 FINISHED，训练/发布/加载版本均为 3。
- 三步裁剪前梯度范数约 `[25.58685,38.82052,25.86075]`，平均奖励 `[0.125,0.375,0.125]`；初始与最终 model.safetensors 内容摘要不同，证明不只是改变版本标签。
- 运行日志、指标、默认参数配置与汇总分别复制到 `outputs/serial-runtime-events.jsonl`、`outputs/serial-runtime-metrics.jsonl`、`outputs/serial-runtime-config.json`、`outputs/serial-runtime-summary.json`。验收中的大权重临时目录已清理；普通运行不自动清理发布目录。
- 全仓 pytest：525 项通过；HF 包内生成和新权重加载用例由真实安装集成测试另行执行。覆盖错版、评分失败、部分优化器失败、发布失败、加载失败、关闭失败和非有限指标后的停止行为。
- Ruff 与格式检查通过（98 文件）；核心及三个模型/算法插件共 34 个源文件的 mypy 通过。核心和 HF Rollout 的 sdist/wheel 构建通过。
- 此前诊断工具的 subprocess 默认 GBK 解码曾导致进度条捕获错误；已显式使用 UTF-8 重新完成完整真实验收，Runtime 结果均为 FINISHED。
- 剩余范围：Checkpoint 恢复、进程隔离、并发、GPU、LoRA、远端 CI 和课程最终发布。三步验证不证明奖励质量提升或异步性能收益。
