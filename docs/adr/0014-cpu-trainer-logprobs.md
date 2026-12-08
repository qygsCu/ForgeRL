# ADR-0014：CPU Trainer 框架与 Response 概率重算

- Status: Accepted（负责人授权 Trainer 框架与已讨论的辅助函数）
- Date: 2026-12-08
- Scope: 独立 Trainer 包、当前/参考模型初始化、可求导的 Response logprob

后续更新：单步优化器更新、Trainer SDK 协议和模型导出已由 [ADR-0015](0015-cpu-trainer-step.md) 补充；以下保留框架阶段背景。

## 场景与最小方案

GRPO 已能消费当前和参考 logprob，但还需要把实际模型前向接入既有 TrajectoryBatch。
本阶段新增独立包 `examples/pytorch_trainer`，入口点为 `forgerl.trainer:pytorch`。
复用配置校验与生命周期，不在 Runtime 增加具体后端分支。

仅实现 `compute_logprobs`、`compute_reference_logprobs` 与导出的辅助函数
`response_logprobs(model, trajectories)`。优化器更新、权重发布与 Trainer 公共训练协议
尚无本次消费者，不增加占位字段、NotImplemented 方法或通用 ModelCollection。

## 初始化与配置

配置唯一字段为本地完整模型目录 `weights_path`；CPU、float32 固定，拒绝未知字段。
Transformers 为可选依赖，初始化时才导入，且始终使用 `local_files_only=True`。
目录存在性和 decoder-only 资源能力由加载入口检查；配置类型与取值由上层一次验证。

当前模型和参考模型分别从同一不可变快照加载，均使用 eval 模式；当前参数允许求导，
参考参数冻结，参考入口还使用 no_grad。后续当前参数改变时，参考模型不会主动同步。
只有两份模型准备完成才发布实例状态，中途失败可由 managed_plugin 清理。
调用者保证快照不被并发改写；本阶段不提供文件清单核验或 policy_version 来源认证。

## Token 与梯度不变量

拼接左 Padding Prompt 与右 Padding Response，位置编号由完整 attention mask 累加得到。
Prompt 宽度为 P、Response 宽度为 R 时，取模型 logits 的 `[P-1:P+R-1]`：
最后一个 Prompt 位置预测第一个 Response Token。对实际 Response ID 做 log_softmax/gather，
输出 `[B,R]` float32，Padding 为零；EOS 是否有效由 mask 决定，不通过 PAD ID 推断。

辅助函数不关闭梯度、不重新分词、不改变模型模式。参考计算由上层方法关闭梯度，
当前计算可以用于后续 GRPO backward；eval 本身不会禁用自动求导。
无效 Response logits 在 log_softmax 前屏蔽，避免 NaN Padding 经零梯度回传仍污染计算图。

## 校验责任

合法 CPU Tensor、匹配词表、未变更轨迹、已初始化生命周期由调用方保证，不逐层重验。
引擎输出是新产生的数据，检查 logits 的 batch/sequence 对齐，以及有效选中概率的有限性；
否则可能把截断输出或 NaN 静默交给算法。辅助函数不校验评分、分组或实际模型版本，
它也可用于尚未评分的概率诊断批次。

## 备选方案与代价

直接在脚本加载一个模型可验证重算，但不能形成后续 Trainer 的当前/参考职责边界。
共享一个可变模型充当参考会在更新后失去训练起点基准，因此采用独立加载的两份模型。
CPU 内存与参考前向成本增加；当前使用完整序列、完整词表 logits，不预先引入分块前向或缓存。
是否优化以实际资源测量为依据，不声称吞吐收益。

## 验证与演进

独立数值参考验证预测错位、不同 Prompt 长度、提前 EOS、PAD/EOS 共用、Padding、
梯度、冻结参考、加载中途失败、配置责任和重复生命周期。真实安装测试从仓库外执行。
真实模型概率对齐使用显式本地快照，逐条无 Padding 与批量计算均需和生成 logprob 对齐。

状态：框架和概率重算为 Required；实际测试结果记录在包内说明和项目契约中。
后续接入真实优化器更新时再定义 Trainer SDK 公共训练协议、版本接纳与权重导出语义。
