# ADR-0015：CPU Trainer 单步更新与模型导出

- Status: Accepted（负责人授权完成当前 CPU Trainer，沿用已讨论的算法注入与更新流程）
- Date: 2026-12-08
- Scope: 当前模型优化器、单步更新、指标与模型目录导出

## 场景与最小方案

现有 Trainer 已能计算当前与固定参考 logprob，现在需要让独立算法返回的 Loss 更新当前模型。
Trainer 接收 SDK AlgorithmPlugin，不导入 GRPO 包。SDK 新增 TrainerBackend，只包含
`train_step(trajectories, algorithm) -> dict[str, float]` 与 `save_model(directory) -> None`，
复用既有生命周期；不引入通用训练结果类、事件框架或模型容器。

## 更新与配置

初始化时创建一次 torch.optim.Adam，后续步骤持续复用状态。默认 learning_rate 为 1e-6，
max_grad_norm 为 1.0，两者由上层配置系统一次验证为有限正数。采用 Adam 默认零权重衰减，
避免未声明的正则项改变已确认的 GRPO 目标；不增加尚无需求的优化器选择机制。

每步顺序：清理旧梯度 -> 固定参考前向 -> 当前前向 -> 算法 Loss -> backward -> 梯度范数检查与裁剪
-> optimizer.step。两个模型保持 eval；这不会禁用当前模型的梯度，且避免 Dropout 破坏生成/训练概率一致性。
参考参数不进入优化器，始终冻结。成功或异常退出都清理梯度。

返回 loss、裁剪前 grad_norm、reward_mean、response_tokens、learning_rate 和 step_seconds。
数值均为分离计算图后的 float，loss 对应更新前的计算，step_seconds 对应本次调用实际耗时。
正常返回证明一次 optimizer.step 完成，不证明参数必然改变；全零梯度是合法情况，不按奖励或 Loss 为零自动跳步。

## 校验与失败边界

配置、初始化、轨迹结构与词表等上游保证不重复校验。算法返回值在首次消费处检查有限标量，
新梯度通过 clip_grad_norm_(error_if_nonfinite=True) 检查，避免带 NaN/Inf 更新参数。
Tensor.backward 在当前 PyTorch 注解中未完整标注，使用等价的 torch.autograd.backward(loss)，
不为类型检查增加运行时分支。

算法、前向或反向失败，在优化器更新之前保留当前参数并清理梯度；普通异常原样传播。
优化器内部失败可能发生部分更新，不承诺事务回滚；调用方必须终止该次运行，不能盲目重试或递增版本。
参考模型不受当前模型的成功或失败更新影响。

## 导出、版本与恢复边界

save_model 使用当前模型的 save_pretrained 写入新目录，已有目录拒绝覆盖，失败目录保留为未发布制品。
只导出模型与模型配置，不保存参考模型、优化器、数据位置或 RNG；因此 supports_checkpoint 仍为 False。
这不是原子发布，也不是可恢复 Checkpoint。文件清单、checksum、Manifest 和原子发布由协调方后续落实。

版本状态只应有一个责任方。本插件没有新增 policy_version 计数器或版本标签；协调方负责保证轨迹
来自当前权重、每批一次更新，并在确认 optimizer.step 成功后推进版本与后续发布。
尚未实现的版本接纳和恢复不能由这些前置条件说明冒充已验证能力。

## 验证与演进

替身测试验证真实 Adam 参数更新、参考不变、持续优化器状态、梯度清理与裁剪、异常传播、
非有限梯度阻断、零梯度步骤及导出失败。实际 GRPO/Reward/Rollout 接入由离线 train_smoke.py 验证：
只使用真实采样及规则评分；找不到组内奖励差异时停止，不注入手工奖励冒充有效更新。

多轮训练、学习率调度、AMP、梯度累积、GPU、版本接纳与 Checkpoint 发生实际需求时重新审查。
状态：单步更新和模型导出为 Required；原子发布、版本协调和恢复为 Deferred，尚未实现。
