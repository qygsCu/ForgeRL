# ADR-0013：完整 GRPO 损失与校验责任

- Status: Accepted（负责人授权完整 GRPO 插件，沿用已确认数学与 KL 方案）
- Date: 2026-12-08
- Scope: CPU 同步 MVP 的 Algorithm 业务协议、策略损失、k3 KL 与校验边界

## 场景与最小接口

Trainer 需要将已评分轨迹、当前模型和固定参考模型对相同采样 Token 的 logprob 交给算法，
获得一个可反向传播的标量。算法不加载模型、不执行优化器更新、不递增版本、不管理 Checkpoint。

SDK 新增 `AlgorithmPlugin(PluginLifecycle, Protocol)`，只要求：

```python
def compute_loss(
    self,
    trajectories: TrajectoryBatch,
    *,
    new_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
) -> torch.Tensor: ...
```

GRPO 自身保留 `compute_advantages` 便于数学验证，它不是所有算法必须实现的方法。
接口只使用既有轨迹和 Tensor，不引入 TrainBatch、模型角色容器、通用 LossOutput 或能力框架。
SDK 导出是增量变更，已有 Reward、Rollout 和元数据契约不变，SDK_API_VERSION 保持 1.0。
这是 CPU 同步 MVP 的首版业务接口，不保证尚未验证的第二种算法、离策略或分布式行为。

## 数学与配置

- Advantage：组内总体标准差，`(reward - mean) / (std(correction=0) + advantage_epsilon)`。
- Ratio：`exp(new_logprob - old_logprob)`，old 来自本批真实生成策略，固定不求导。
- 策略项：`-min(ratio * advantage, clip(ratio, 1-c, 1+c) * advantage)`。
- KL 项：令 `d = ref_logprob - new_logprob`，采用 `expm1(d) - d`。
- 总损失：在全部有效 Response Token 上求 `mean(policy_term + kl_coef * kl_term)`。
- 当前策略 logprob 保留梯度；old、reference、奖励和 Advantage 均固定。

配置系统一次校验冻结的 `GRPOConfig`：epsilon 默认为 1e-6，Clip Ratio 默认为 0.2 且在 (0,1) 内；
`kl_coef` 必填且必须为有限正数，没有静默关闭 KL 的默认值。0.01 仅为样例中的显式选择。
参考模型固定为训练起点，每批只执行一次优化器更新。k3 是采样正则项，不声称是任意离策略条件下
真实 KL 及其梯度的无偏估计。精确词表 KL、多轮更新和其他归一化方式不在本次范围。

## 校验责任

用户要求配置只在上层校验，计算方法不反复判断 config 类型、取值或 None：

1. 配置系统校验取值，`managed_plugin` 检查配置模型并管理初始化、清理。
2. `initialize` 拒绝重复初始化，`shutdown` 幂等；compute 仅在有效生命周期作用域内调用。
   compute 用 cast 表达前置条件，不新增运行时检查；越过生命周期直接调用不保证友好错误分类。
3. Trainer 负责 Tensor 对齐、dtype/device、完整组、实际权重身份与版本，不由数学函数重复检查。
4. 现有轨迹允许奖励为 None 且没有训练接纳入口，保留缺失奖励和不足两条组的算法接纳错误。
5. 只在归约时拒绝零有效 Token，避免未定义的平均值。
6. 保留新 Advantage、Ratio 和总 Loss 的有限性检查。有限输入不能证明 exp 或归约不会溢出；
   Ratio 溢出甚至可能产生有限裁剪值却在反向传播时出现 0*inf，因此不能只检查最终标量。

Mask 先选择有效 Token，再做指数和 KL 计算；Padding 即使含异常值也不参与数值或梯度。
这些输出检查不是对合法内部输入的重复防御，不添加全局 trusted 标记或通用校验框架。

## 验证与代价

验证独立 Python 标量参考、正负 Advantage 的 Clip 值与梯度、KL 已知值、当前/参考相等、
全零 Advantage 但非零 KL、Padding、梯度隔离、有限差分 gradcheck、数值溢出和上层配置校验。
真实安装集成测试通过 SDK Protocol 调用损失并执行 backward，包内测试随安装测试运行。

按组循环与布尔索引保持易读，性能没有基准数据；若后续梯度累积或分布式训练，每次局部 mean
不能直接代替全局有效 Token 归一化，届时必须审查契约。参考模型前向和恢复身份由后续 Trainer 实现。

状态：GRPO 数学插件为 Required；真实模型训练闭环、概率对齐、参考模型加载和恢复尚未验证。
