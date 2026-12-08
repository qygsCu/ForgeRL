# ADR-0012：GRPO 插件骨架与组内 Advantage

- Status: Accepted（负责人授权插件及 Advantage 实现；KL 方案已确认，Loss 尚未实现）
- Date: 2026-12-08
- Deciders: ForgeRL 项目负责人
- Scope: 独立算法包、配置、生命周期及已评分轨迹到 Advantage 的计算

后续更新：完整 Loss、SDK Protocol 和计算路径的校验责任已由 [ADR-0013](0013-grpo-loss-contract.md) 补充并部分替代。以下保留 Advantage 阶段的决策背景。

## 问题与约束

Runtime 已支持 `PluginKind.ALGORITHM` 的发现、注册、配置及生命周期，但没有算法业务实现。
CPU MVP 需要在已有 `TrajectoryBatch` 上计算组内 Advantage；本次不实现完整 Loss 或 Trainer。
负责人确认固定训练起点参考策略、采样 Token 的 k3 KL 正则项及每批一次优化器更新，供后续 Loss 使用。

## 决定

1. 新增独立包 `examples/grpo`，入口点为 `forgerl.algorithm:grpo`，实现类为 `GRPOAlgorithm`。
   复用 SDK 元数据和生命周期，Runtime 不导入具体算法或增加算法名称分支。
2. 具体业务方法为 `compute_advantages(trajectories: TrajectoryBatch) -> torch.Tensor`。
   返回 `[B]`，保持原顺序、奖励 dtype 和设备，不修改输入，不建立奖励侧梯度。
3. 按真实组 ID 选择成员，采用 `(r - mean) / (std(correction=0) + epsilon)`。
   组 ID 和成员位置无需连续，相同奖励返回零，不将这些组标记为失败。
4. 配置只增加有实际消费者的 `advantage_epsilon`，默认 `1e-6`，要求有限正数，拒绝未知字段。
   `kl_coef` 和 `clip_ratio` 待 Loss 实现时加入，不提供无效开关或默认零 KL。
5. 不增加 SDK Algorithm Protocol。完整 Loss 输入输出尚未落实，不把 GRPO 特有的组归一化
   方法变成所有算法必须实现的公共接口，完整协议后续单独审查。

## 不变量与校验责任

调用方提供合法且未变更的轨迹，不重复调用 `TrajectoryBatch.validate()`。
组完整性、期望组大小和同 Prompt 身份由生产者/训练接纳入口保证，不新增相关配置字段。

现有轨迹允许奖励为 None，也不拒绝单条组，且训练接纳入口尚未实现。因此本插件作为首个
算法消费入口拒绝缺失奖励和少于两个回答的组。组基数检查随分组计算完成；后续 Runtime
真正承接这项责任时再迁移检查。

输入合法不证明 float32 新计算结果有限，因此检查输出 Advantage。非有限结果或组错误抛
`ProtocolViolationError`，不返回部分结果。生命周期错误抛 `PluginExecutionError`。
初始化信任配置系统和 `managed_plugin` 的类型校验，关闭幂等。

## 备选方案与代价

- 核心直接导入数学函数：打包文件少，但偏离算法扩展边界。
- 核心内置插件：同样可行；独立包能复用既有安装集成测试，明确构建与依赖边界。
- 提前增加 AlgorithmServices、TrainBatch、LossOutput：没有必要的消费者，暂不引入。

按组循环和布尔索引便于审查；组数很大时可能存在扫描成本，不声称已优化性能。
极端有限 float32 奖励可能使计算溢出；非有限新结果明确失败，不静默修复数值。

## 验证与演进

包内测试覆盖独立 Python 数学参考、交错分组、重排、相同奖励、epsilon、梯度隔离、输入只读、
生命周期、缺失奖励、单条组和配置失败。安装集成测试从仓库外执行 CLI 与算法方法并运行包内测试。
执行结果记录在设计笔记中；这些测试不替代真实模型概率、KL 或训练验收。

完整 Loss、第二个算法、跨设备训练或实际分组性能瓶颈出现时重新评估。
状态：插件骨架和 Advantage 为 Required；KL 计算、完整损失、Trainer 尚未实现。
