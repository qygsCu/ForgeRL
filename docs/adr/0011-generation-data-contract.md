# ADR-0011：未 Padding 的生成数据与部分失败报告

- Date: 2026-11-21
- Status: Accepted（会话已确认数据边界与 Experimental 方向）
- Scope: 第五周 SDK 生成数据、调用配置及行为契约，以及 Runtime 同步有限重试原型；不实现真实推理模型。

### 决策：用一次尝试的报告表达成功结果和失败请求

- 要解决的问题：同一 Prompt 可以采样多次，其中部分请求可能失败。Runtime 需要保留成功结果，只重试符合条件的失败请求，并统一组装训练轨迹。
- 当前场景与约束：系统管理 tokenizer，插件接收未 Padding 的 Token IDs；`request_id` 标识一次逻辑采样，采样组与参考答案由 Runtime 保留。后端返回的成功记录与失败记录都保留该 ID。
- 最简单替代方案：任意失败使整批调用抛异常，但无法通过返回值保留成功结果；或者让每个后端直接生成 `TrajectoryBatch`，会重复维护 Padding、Mask 和奖励衔接规则。
- 选择方案及理由：增加四个冻结 dataclass，序列字段使用 tuple。构造时做轻量结构检查，显式 `validate()` 做完整内容检查（校验策略已按负责人后续决定调整，见下节）；非法数据统一抛 `ProtocolViolationError`，不转换、截断、补齐或修复生产者数据。

| 类型 | 字段 | 消费流程 |
| --- | --- | --- |
| `GenerateRequest` | `request_id`、`prompt_ids` | 后端生成；Runtime 保留身份映射 |
| `GenerationResult` | `request_id`、`response_ids`、`old_logprobs`、`finish_reason` | 解码、评分、轨迹组装及后续 Loss |
| `GenerationFailure` | `request_id`、`error_message`、`retryable` | 后续 Runtime 的错误报告与重试选择 |
| `GenerationBatch` | `policy_version`、`results`、`failures`、`schema_version` | 一次尝试的报告与后续重试合并 |

### 核心不变量

- 请求身份和错误消息必须是非空、非纯空白字符串；合法内容不做 strip。
- Prompt 和成功 Response 均为非空 Token tuple，每个 Token 为非负 Python int，拒绝 bool。实际词表上界依赖模型，留给后端检查。
- `old_logprobs` 是与 Response 等长的 float tuple，每项有限且不大于零。它表示旧策略对实际采样 Token 的自然对数概率。首版采样使用 temperature=1，不修改概率分布。
- 成功结果保留实际生成的第一个 EOS 及其概率，不添加 Padding。`finish_reason` 只接受 `eos` 和 `length`；EOS 身份与长度限制由后端按照初始化配置检查，数据对象和重试 Runtime 本身不掌握这些设置。
- 失败记录不伪造 Token、概率或奖励；`retryable` 必须是 bool，只声明重试资格，不承诺实际重试。
- 批次必须包含至少一条结果或失败，允许全部成功、全部失败和混合报告。两个 tuple 内及其之间的 `request_id` 都不能重复。
- 输出 Schema 初始为独立字符串版本 `"1.0"`，精确匹配。单条记录嵌套于进程内请求序列或版本化输出，不额外增加输入批次包装与版本。
- `policy_version` 是非负 int，声明本次尝试实际使用的同一权重版本；字段合法不能证明实际权重来源。
- Runtime 还需验证成功与失败 ID 的并集恰好覆盖本次输入。对象无法在缺少请求上下文时检查这一点，也不能单凭 Schema 通过认定数据可训练。

### 后续行为与本次实现边界

负责人选择首版即采用 Experimental 方案：成功结果在 Runtime 内暂存，只对明确可恢复的失败做有限重试，所有尝试保持同一权重版本。未知异常及协议错误终止；不可恢复失败或预算耗尽时，不交付不完整数据。数据类本身不提供重试保证；后续已补齐同步重试预算、报告校验与完整结果合并，见下节。实际权重锁定、异步迟到结果处理和训练交付尚未实现。

`GenerationBatch` 表示一次尝试的报告，所以允许 failures 非空；后续编排对下游交付的完整批次应当 failures 为空。不同尝试的结果不能仅因 ID 相同就静默覆盖。跨版本续写、可变组大小训练、丢组补题和自动 Worker 恢复不在当前实现中。

- 验证证据：`tests/unit/sdk/test_generation_schemas.py` 覆盖严格类型、非法数值、长度对齐、三种报告、重复和重叠 ID、嵌套重新校验、冻结字段及可信对象 pickle 往返。执行结果见下节。
- 已知代价和风险：增加四个公共类型与一个输出 Schema；适配器需把原生容器转换为 tuple。冻结约束防止普通误修改，不防止故意绕过 Python 对象限制。数据验证不证明概率数值或版本来源真实。
- 何时重新评估：接入真实后端、其他采样分布、流式/多模态生成或测出容器转换开销时，重新审查契约；不得为未来恢复需求预加字段。
- 状态：四个数据契约为 Required；部分失败恢复机制为 Experimental，当前提供同步原型。

### 决策：生成数据构造时仅做轻量检查

- 要解决的问题：Prompt 展开为多个请求、Result 放入 Batch 时，构造函数重复扫描全部 Token 和概率，开销随序列长度线性增长。
- 当前场景与约束：负责人确认信任已知系统生产者保证的逐元素属性；同进程中的冻结记录可以直接复用，但身份、结构和版本仍需检查。本条仅调整生成契约，作为 ADR-0003 构造时完整校验约定在生成契约中的明确例外；既有 Reward 和 Trajectory 不变。
- 最简单替代方案：继续在每次构造和传递时全量扫描；或者完全移除校验。前者重复工作，后者会丢掉低成本即可发现的对齐与身份错误。
- 选择方案及理由：`GenerateRequest` 构造只检查 ID、tuple 和非空；`GenerationResult` 构造只检查 ID、tuple、非空、长度对齐和停止原因；`GenerationFailure` 只有标量，仍全部检查；`GenerationBatch` 构造检查版本、容器、非空、记录类型、记录 ID 合法及唯一，不调用嵌套记录的完整校验。
- 核心不变量：合法数据的 Token、概率、ID 和版本语义不变。Token 的类型/范围和概率的有限性/符号在构造时由生产者保证，显式 `validate()` 仍逐元素完整检查；Batch 的 `validate()` 递归完整检查嵌套记录。构造成功不等于内容已被验证。
- 使用边界：已知 tokenizer 输出和已校验且未变更的内部冻结记录不重复逐元素扫描；不可信插件、文件/反序列化等入口按信任约定显式调用 `validate()`，测试与诊断也可调用。不增加 `trusted` 字段、全局开关或已验证状态缓存。Runtime 仍应检查输入输出 ID 覆盖、版本与分组；这些保证尚未由当前数据类提供。
- 验证证据：测试区分构造时拒绝的结构错误与完整校验拒绝的非法 Token/概率；用禁止遍历的长 tuple 验证构造不扫描内容，并验证显式完整校验、重复 ID、冻结及反序列化场景。见下节执行记录。
- 已知代价和风险：构造函数会接受结构正确但内容错误的记录；跳过必要入口的完整校验会推迟发现问题。冻结记录不防御故意修改，不是安全隔离机制。
- 何时重新评估：真实推理后端接入、可变共享 Tensor、跨进程输入或 Profile 显示剩余结构检查显著时，按具体边界重新审查。
- 状态：Required（负责人已明确授权调整）。

### 历史决策：单次生成配置与后端初始化配置分离（已被 2026-11-23 决策替代）

- 要解决的问题：生成上限与未来的采样参数需要由调用方控制，并在失败请求重试时复用同一份设置；模型路径、设备等后端初始化参数不应混入其中。
- 当前场景与约束：负责人授权完成 config 与 `sdk/rollout.py`，首版仍只支持 temperature=1 且不修改分布。暂不开放 temperature、top-k、top-p，避免先增加字段再猜测概率语义。
- 最简单替代方案：将每个参数直接写在 `generate()` 的签名中。只有生成上限时足够简单，但负责人已决定使用独立调用配置，集中校验并为后续经过评审的采样设置提供明确归属。
- 选择方案及理由：在 `sdk/rollout.py` 定义冻结 Pydantic `GenerationConfig`，唯一必填字段为 `max_new_tokens`，严格接受正 Python int，拒绝 bool、字符串、浮点数与未知参数。移除未使用、未导出的 `schemas.RolloutConfig` 占位 dataclass，不保留旧名代理。调用配置沿用项目配置模型的验证/JSON 导出方式，不新增独立 schema_version；实际持久化格式需要时另行评审。
- 接口：`RolloutBackend(PluginLifecycle, Protocol)` 提供 `generate(requests, *, config, expected_policy_version) -> GenerationBatch`，并从 SDK 公共入口导出 `GenerationConfig` 与 `RolloutBackend`。
- 核心不变量：每个请求对应一次采样；本次请求共享生成配置与实际权重版本。预期版本是执行约束，不是给输出贴标签。后端在执行前拒绝不匹配版本，并防止生成期间切换权重；每次 generate 只做一次尝试。初始化继续使用 `initialize(PluginContext)` 中后端声明的配置，关闭继续使用 `shutdown()`。
- 错误边界：后端明确识别的逐请求失败可进入 `GenerationFailure`；未知异常、协议错误与资源耗尽不自动变成可重试失败。输出身份覆盖和版本、EOS/长度上下文检查仍需 Runtime/后端实现。Protocol 和 Pydantic 配置不自动提供这些执行保证。
- 已知代价和风险：增加一个公共配置类型，调用方需显式传生成上限。后续增加采样字段需要同时定义 `old_logprobs` 与 Trainer 的分布一致性；配置冻结不替代版本锁或线程同步。
- 验证证据：`tests/unit/sdk/test_rollout.py` 覆盖正整数上限、非法范围/类型、必填项、未知或归属错误的参数、冻结与 JSON 往返。无需为纯 Protocol 声明编写模拟执行测试，执行语义待真实后端与 Runtime 测试验证。
- 何时重新评估：需要不同采样分布、逐请求参数或真实后端接入时，再审查接口；不为尚未支持的参数留空字段。
- 状态：Required；同步有限重试原型见下节，真实生成和权重加载仍未实现。

调用示例（backend 是已初始化的具体后端，SDK 本身不创建引擎）：

```python
from forgerl.sdk import GenerateRequest, RolloutBackend


def generate_once(backend: RolloutBackend):
    return backend.generate(
        (GenerateRequest("q1/s0", (10, 20)), GenerateRequest("q1/s1", (10, 20))),
        expected_policy_version=0,
    )
```

### 决策：生成参数统一归属用户提供的插件配置（2026-11-23）

- 要解决的问题：当前整个 Run 使用固定采样设置，没有逐次调用覆盖的实际需求；公共 GenerationConfig 与插件配置拆分使配置入口复杂，还迫使 Runtime 理解后端参数。
- 当前场景与约束：负责人明确取消 GenerationConfig，不再向 generate 传 max_new_tokens 等配置。用户通过 PluginSelection.options 填写所有后端设置，使用描述对象的 config_model 校验，再由 initialize(PluginContext) 接收。
- 最简单替代方案：保留独立生成配置，或在两处设置默认值与覆盖规则。选择直接移除共享配置类，不保留兼容代理，也不创建另一个共享配置类。
- 选择方案及理由：RolloutBackend.generate(requests, *, expected_policy_version) 与 generate_with_retries(backend, requests, *, expected_policy_version, max_attempts=3) 均不接收采样 config。各插件定义自己的配置模型并固定初始化后的设置；重试复用同一个后端实例。插件管理、配置校验与初始化流程不变。
- 核心不变量：Runtime 仍检查请求/结果结构、精确 ID 覆盖、版本、可重试资格与预算；不读取后端私有配置，不再执行 max_new_tokens 上限或 length 停止条件的上下文检查。长度和 EOS 规则由插件执行。expected_policy_version 是动态执行约束，max_attempts 是 Runtime 的重试预算，均不属于传给 generate 的采样配置。
- 概率契约：本次只改变配置归属，不改变 Token、old_logprobs、版本或首版采样分布语义。未来支持 temperature/top-k 等设置时，仍需明确分布与训练侧的一致性。
- 验证证据：删除已取消配置类的测试；迁移所有重试测试到无配置参数签名；用测试插件经 Registry 校验用户 options，初始化并执行失败重试，验证初始化配置在两次尝试中保持同一对象。测试确认 Runtime 不强加某个插件的长度限制，但结构错误仍被拒绝。
- 已知代价和风险：Runtime 无法独立证明插件遵守用户设置的生成上限；真实插件必须覆盖相关边界测试。目前尚未实现真实推理插件，因此没有声称已验证模型端长度检查。
- 何时重新评估：出现同一已初始化引擎必须逐请求切换采样设置的真实场景时，再审查调用配置需求。
- 状态：Required（负责人明确授权）。

### 决策：同步有限重试在完整校验后暂存成功结果

- 要解决的问题：负责人已写出 Runtime 循环框架，需要保留成功采样，只重试失败请求，同时避免请求 ID 与数组下标混淆、生成器被消耗、旧结果覆盖和部分交付。
- 当前场景与约束：调用方持有已初始化的后端与生命周期。生成调用同步串行、没有重叠；同一逻辑请求沿用 request_id，同一配置与预期权重版本贯穿所有尝试。
- 最简单替代方案：整批重新生成，但会丢弃已完成工作；使用异步任务表和 attempt ID 可接收迟到结果，但当前没有异步回调场景，不引入这套状态。
- 选择方案及理由：`runtime/rollouts.py` 提供普通函数 `generate_with_retries`。用 tuple 固定原始请求及顺序，用字典关联 ID 到请求、保存成功结果；每轮只提交 pending。max_attempts 必须是正整数，包含首次尝试，默认 3。无后台重试与自动插件发现/初始化。
- 核心不变量：先检查返回类型、轻量结构、版本、当前 pending 的精确 ID 覆盖、嵌套记录结构与失败标量，再暂存本轮成功结果；任一协议错误直接终止。只重试 retryable=True；存在不可重试失败或预算耗尽就抛 PluginExecutionError，不返回部分成功数据。最终按原始请求顺序返回 failures 为空的 GenerationBatch。
- 轻量校验入口：将 GenerateRequest、GenerationResult、GenerationBatch 的结构检查公开为 `validate_structure()`，构造和 Runtime 共用；原有 `validate()` 继续负责完整内容检查。无需从 Runtime 调用 SDK 私有方法，不增加校验模式开关。
- 失败语义：版本不一致抛 WeightSyncError；缺失/额外/重复 ID 或不合法结构抛 ProtocolViolationError；未知普通后端异常包装为 PluginExecutionError 并保留 cause，不自动重试；已有 ForgeRLError、MemoryError 及中断保留。只有整份报告通过校验后，才记录逐请求失败日志。
- 长度规则：成功 Response 不超过插件配置的 max_new_tokens；finish_reason=length 必须恰好达到上限。2026-11-23 起，上限与 EOS 身份/位置规则统一归后端检查，Runtime 不再持有这些配置。
- 验证证据：故障注入覆盖混合/全部失败、最后一次成功、预算耗尽、不可重试失败、版本变化、缺失/额外/重复 ID、旧成功结果再次出现、错误返回类型、非法输出结构、长度上限、未知异常与资源失败、调用方输入容器变化，以及生命周期清理。使用禁止遍历的 tuple 验证执行路径不扫描 Token/概率。
- 已知代价和风险：仅暂存当前调用的成功结果，调用失败或进程退出后不持久恢复。拒绝后续报告中的旧 ID 不等于跨进程恰好一次执行；当前不接收异步迟到回调。max_attempts 不限制阻塞调用的墙钟时间，超时/取消由后端或后续进程层提供。报告版本检查无法证明真实权重，版本锁定仍是后端义务。无真实模型或性能收益验证。
- 何时重新评估：接入远程引擎、并发权重更新、异步回调或实际超时数据时，重新审查截止时间、attempt 身份和恢复边界。
- 状态：Experimental（负责人明确选择并授权实现）。

### 初次实现验证

- 四个类型已从 `forgerl.sdk` 公共入口导出，未修改既有 Reward、Trajectory 或 SDK API 版本。
- 定向测试：90 项通过；全仓 Ruff 检查、格式检查和 18 个源文件的 mypy 检查通过。
- 全量回归：Windows / ForgeRL Conda 环境执行 `python -m pytest -q -p no:cacheprovider`，443 项通过，包含真实安装集成测试。未运行 GPU、真实推理引擎或远端 CI。

### 轻量检查调整验证

- 定向测试：93 项通过；全量 pytest 回归 446 项通过。最终类型标注调整后，93 项定向测试再次通过。
- 未完成的用户工作文件 `src/forgerl/sdk/rollout.py` 含语法错误，全量 `mypy src` 因此无法通过。保留该文件，使用 `--exclude 'sdk/rollout\.py$'` 检查其他 18 个源文件通过；Ruff 和格式检查排除该文件后通过（52 个文件符合格式）。本次没有修改该工作文件。
- 本机 CPU / Python 3.11.16 微基准：预先创建 Token 和概率 tuple，B=32，每项计时重复 5 轮取中位数。结果构造与批次构造各每轮 100 次，完整校验每轮 10 次，按单次换算如下；不包含 tuple 创建、模型执行或 IPC。

| Response 长度 R | 构造 32 条 Result 与一个 Batch 合计 | 显式 Batch 完整校验 |
| --- | --- | --- |
| 1,024 | 0.063 ms | 4.889 ms |
| 8,192 | 0.049 ms | 40.083 ms |

- 调整前同机测量的对应构造合计约 9.1 / 72.7 ms；该比较只说明移除了重复逐元素扫描，不代表真实训练吞吐提升。两个轻量结果之间的微小差异属于计时波动，不表示长序列更快。

### 生成配置与行为接口验证

- 新增配置测试 18 项，与生成数据测试合计 111 项通过。全仓 Ruff、格式检查（54 个文件）和 mypy（19 个源文件）均通过，不再排除 `sdk/rollout.py`。
- 全量回归：`python -m pytest -q -p no:cacheprovider`，464 项通过。未验证 GPU、实际推理模型、运行时重试或权重切换；本次仅实现配置模型及 Protocol 声明。

### 同步重试原型验证

- 新增 40 项 Runtime 故障注入测试，与生成数据测试合计 133 项通过。全仓 Ruff、格式（56 个文件）及 mypy（20 个源文件）检查通过。
- 全量回归：`python -m pytest -q -p no:cacheprovider`，504 项通过。未验证实际引擎、权重加载、GPU、异步回调或远端 CI。

### 后续路线：真实小模型与双推理插件

- 负责人决定不采用随机权重模型，下一阶段使用真实预训练小模型，分别实现 Hugging Face Transformers 与 vLLM 插件，继续复用当前 SDK 和重试编排。
- 两个后端需使用一致的模型 revision、系统管理的 tokenizer 与采样概率语义；对固定 Token 序列核对 logprob，不要求随机生成回答逐字相同。
- 具体模型尚未最终选定；vLLM 的 Linux/WSL2 运行环境仍待确定。当前仅有接口和同步重试原型，未安装这些引擎或实现真实推理插件。
- 状态：双插件实现为后续计划；权重热更新、GPU 实测与概率跨后端对照待验证。

### 插件统一配置调整验证（2026-11-23）

- 删除旧共享配置的 18 项测试，迁移重试测试并增加用户配置初始化/重试的贯通用例。相关 139 项测试通过；全量 pytest 回归 486 项通过。
- 全仓 Ruff、格式检查（55 个文件）、mypy（20 个源文件）及按仓库 CRLF 约定执行的 Git diff 空白检查通过。
- 没有实现或验证真实 Hugging Face/vLLM 插件。长度上限与 EOS 检查已明确归插件；Runtime 保留结构、身份和版本检查，不能替代插件端验收。
