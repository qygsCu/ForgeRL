# Hugging Face Rollout

独立可安装的 CPU/float32 Transformers 推理插件，入口点为 `forgerl.rollout:huggingface`。
实现了本地/Hub 权重加载、小 batch 生成、逐 Token 原始策略 logprob 提取及结果合并。
已通过确定性替身测试及一次真实预训练小模型 CPU 冒烟；独立前向概率核对尚未完成。

## 安装与配置

先安装 ForgeRL。在仓库根目录执行：

```bash
python -m pip install -e "./examples/huggingface_rollout[inference]"
forgerl plugin inspect huggingface --kind rollout
forgerl plugin validate huggingface --kind rollout --options examples/huggingface_rollout/options.example.json
```

`inference` extra 安装 Transformers。插件发现、配置校验和替身测试不需要该 extra；
初始化时才导入 Transformers。真实推理时应记录实测的 Transformers/PyTorch 版本组合。

所有设置由用户 `PluginSelection.options` 提供，校验为插件配置后经 `initialize(PluginContext)`
传入。generate 只接收请求及 expected_policy_version，不接收采样覆盖参数。

| 字段 | 约束 | 用途 |
| --- | --- | --- |
| weights_path | 与 model_name 二选一，非空字符串 | 本地完整模型目录；不存在时报错，不回退到 Hub |
| model_name | 与 weights_path 二选一，非空字符串 | Hugging Face Hub 模型 ID；允许标准下载及缓存 |
| policy_version | 必填非负 int，拒绝 bool/字符串 | 加载成功后声明的权重版本 |
| max_new_tokens | 必填正 int | 每条请求的生成上限 |
| batch_size | 正 int，默认 32 | 一次 model.generate 调用最多处理的请求数 |

配置冻结且拒绝未知字段。不会 strip 合法路径，也不会在配置校验时访问网络或加载模型。
本地选项见 `options.example.json`；Hub 选项见 `options.hub.example.json`。CPU 首次冒烟可设置
batch_size=1 或 2、max_new_tokens=8，避免一开始保留过大的完整词表 logits。

## 执行路径

1. initialize 加载真实预训练完整权重；本地模式使用 local_files_only=True，Hub 模式允许
   下载/缓存。设置 CPU/float32、eval，检查 decoder-only、生成能力及生成配置后才发布状态。
2. Runtime 检查请求类型、非空、唯一 ID 和预期版本的类型/范围。插件 generate 信任
   这些前置条件，只检查自身初始化状态与实际版本匹配，并固定原始请求顺序。
3. 按 `requests[start:start + batch_size]` 切片，分别调用 `_generate_minibatch()`。
   例如 5 条请求、batch_size=2，调用大小为 2、2、1；不会漏尾项或添加空 batch。
4. 每个小 batch 根据其最长 Prompt 左 Padding，同时构造 attention_mask。模板、分词、
   BOS 插入仍属于系统，插件不创建 tokenizer。HF 根据 attention_mask 处理位置。
5. 在 inference_mode 下调用 model.generate，使用新建的 HF GenerationConfig，明确随机
   采样、temperature=1、top_k=0、top_p=1，不继承 checkpoint 的截断、惩罚或 forced EOS。
   仅从模型生成配置取 EOS/PAD。没有 PAD 时优先复用首个 EOS；两者均无时用 0 作内部填充。
6. 切掉小 batch 的 Padding 后 Prompt 宽度，逐步对原始 logits 做 float32 log_softmax，
   取实际采样 Token 的概率。不会额外堆叠一份 `[B,R,V]` 完整 logits；HF 返回的
   全词表 logits 与缓存仍有内存开销，小 batch 返回后释放这些局部引用。
7. 每条结果保留第一个实际 EOS 及其概率，删除其后的内部 Padding；不能根据 PAD ID
   删除 Token，因为 PAD/EOS 可以共用 ID，PAD ID 也可能是实际采样输出。
8. 没有 EOS 时必须达到 max_new_tokens，标记 length；恰好上限生成 EOS 仍标记 eos。
   检查引擎输出形状、Prompt 前缀、步骤对齐、词表索引以及选中概率的有限性/符号。
9. 将成功结果和可归因的暂时失败分别合并到 GenerationBatch.results/failures，
   各自保留原始请求顺序，使用实际已加载版本。Runtime 重试失败项后恢复完整结果顺序。

这里仅借鉴负责人提供的 verl HFRollout 的分块组织方式；不引入其 DataProto、FSDP、
分布式状态或返回侧 Padding。最终公共结果仍是 ForgeRL 未 Padding 的 GenerationResult。

## 失败与支持边界

- 通过 Runtime 调用时，空请求、重复 ID、非法版本要求由 Runtime 在执行前拒绝。
  直接调用插件必须满足相同前置条件；插件不提供重复输入防御。实际版本不匹配仍抛 WeightSyncError。
- 超过模型声明的上下文长度、非法 EOS/PAD 配置明确失败，不静默截断或更换模型。
- 仅当 model.generate 抛出 TimeoutError，且该次小 batch 只有一个请求时，返回对应
  request_id 的 GenerationFailure(retryable=True)，保留其他成功项并继续后续小 batch。
  这里只识别引擎/包装层已抛出的超时；插件没有计时、强制超时或取消机制。
- 多请求小 batch 的异常无法归因到某一请求，直接抛出，不自动拆批。
  配置错误、协议错误、未知异常、下载错误和 OOM 同样向上传播；发生这些错误时，
  整次调用不会交付已完成的部分结果。不会把所有异常都标记为可重试失败。
- 重试仍属于 Runtime；插件内部不重试，不修改采样设置或根据调用要求重新贴版本标签。
- 单调用方串行使用，支持完整快照的同步加载；并发权重切换、流式输出、LoRA/FSDP、GPU 尚未支持。
- shutdown 释放持有引用并清空状态；不承诺清除外部引用或强制回收全部内存。

## 验证

```bash
# 插件安装后运行确定性引擎替身测试
python -m pytest examples/huggingface_rollout/tests -q
# 主仓库真实安装/发现/配置/加载边界测试；内部也运行上述测试
python -m pytest tests/integration/test_huggingface_scaffold_installed.py -q
```

替身测试覆盖分块边界、不同 Prompt 长度、提前 EOS、多个 EOS、PAD/EOS 共用、生成 PAD、
无 EOS、长度上限、原始 logprob 独立数学参考、协议错误、版本和生命周期及后续块失败；
还覆盖单请求超时、混合成功/失败、多请求超时的异常传播和 Runtime 仅重试失败项。
替身测试不证明 HF 实际生成实现、位置处理或真实模型概率已经正确；真实模型冒烟见下节，
仍需用独立前向计算核对每条有效 Response Token 的 logprob。

验证记录见下方决策记录。替身可验证错误分类和重试数据流，不能证明本地 Transformers
会自然产生这些暂时异常。真实 HF CPU 冒烟已完成，GPU 推理未验证。

## 生成、评分与轨迹组装冒烟

在仓库根目录安装两个插件，并运行调用侧脚本：

```bash
python -m pip install -e "./examples/huggingface_rollout[inference]" -e ./examples/math_reward
python examples/huggingface_rollout/smoke.py
```

脚本使用 SmolLM2-135M-Instruct，两个数学问题各采样两次，生成上限为 8 Token、
batch_size=2。分词使用 return_dict=False；组 ID 和标准答案由调用侧保存。
生成成功后关闭 Rollout，解码有效 Response（skip_special_tokens=True），按 request_id
关联参考答案，再通过现有 math_reward 的 strict 模式打分。不额外 strip 或提取数字。

脚本内的私有组装函数将 Prompt 左 Padding、Response 右 Padding，按实际长度构造 mask，
保留 EOS 和其概率，Padding 的 old_logprobs 为零；sequence_rewards 使用 float32，
policy_version 直接继承生成报告。TrajectoryBatch 构造时执行现有协议校验。
没有增加公共 Runtime API，也没有引入训练流程。

回答不等于标准答案时的 reward=0.0 是有效评分，全零奖励也可通过数据链路验收；
valid=False 则使本次冒烟失败，不补零、不交付部分轨迹。训练侧按组过滤仍未实现。

2026-11-26 离线复用本地缓存完成真实 CPU 冒烟：4 条轨迹、group_ids=[0,0,1,1]，
prompt_ids.shape=[4,44]、response_ids.shape=[4,8]；四条回答均未严格匹配，奖励均为 0.0。
环境为 Python 3.11.16、PyTorch 2.14.1、Transformers 5.24.0、huggingface-hub 2.4.0；
本地缓存 main 对应 revision 为 12fd25f77366fa6b3b4b768ec3050bf629380bac。
这证明加载、生成、评分和组装路径可运行，不证明奖励质量、训练效果或概率数值正确。
105 项定向测试通过，含 3 项新增的评分/组装测试，覆盖乱序 ID、不同长度、PAD=EOS、
有效零奖励和失败评分拒绝；未重跑全量回归。

### 决策：先在冒烟脚本接通 Reward 和 TrajectoryBatch（2026-11-26）

- 要解决的问题：将现有生成结果接入已有评分插件并组装成符合 SDK 契约的轨迹。
- 当前场景与约束：负责人授权直接接入；固定 CPU 权重、完整采样组、顺序执行，无 Trainer。
- 最简单替代方案：脚本内直接组装，暂不增加共享 Runtime 接口。
- 选择方案及理由：使用脚本私有函数，复用 managed_plugin、compute_rewards 和既有 Schema；
  后续出现第二个实际调用方时再决定提取共享函数。
- 核心不变量：按 ID 关联、组完整、版本继承、Mask 按长度确定、失败奖励不补零；
  全部评分有效时才组装，训练侧失败整组过滤保持 Deferred。
- 验证证据：上述 105 项测试及真实 CPU 离线冒烟；独立前向概率核对待完成。
- 已知代价和风险：严格匹配及短输出容易得到全零奖励，不代表可产生有用的训练信号；
  未支持训练接纳、跨批次拆组、GPU 或策略热更新。
- 何时重新评估：加入 Trainer 或第二个真实轨迹生产入口时。
- 状态：Experimental。

## WeightSnapshot

启动配置表达初始来源，其 policy_version 是调用方对启动权重的声明。多步 Runtime 会用
Trainer 实际导出的 v0 替换启动权重，不单凭两个启动标签认定模型一致。

`load_weights(snapshot)` 已实现：只接受本地 full 模型目录，校验 manifest.json 原始字节摘要、
清单版本、文件集合及每项内容 SHA-256；checksum 是 `sha256:` 加 Manifest 摘要。
准备新 CPU/float32 模型并完成 decoder-only/generation_config 检查后，才同时切换模型和版本。
失败保留旧模型与版本，采样配置对象不变。初始化/加载/生成必须由单个调用方串行执行，不提供并发热切换。

实际格式与发布边界见 [ADR-0016](../../docs/adr/0016-serial-runtime-weight-loading.md)。
HF revision 与 RL policy_version 不同，tokenizer 必须匹配初始模型；发布目录加载后不得改写。

## 决策记录：真实模型推理按小 batch 执行（2026-11-24）

- 要解决的问题：整批请求占用过多推理/输出 logits 内存，需要正确分块并合并轨迹。
- 当前场景与约束：固定 CPU/float32 权重，插件配置持有 batch_size 和生成上限；Tokenizer 在系统侧。
- 最简单替代方案：逐条生成容易验证但没有批量执行；整批生成缺少内存上界控制。
- 选择方案及理由：保留负责人新增的 batch_size；直接范围切片，不引入调度器或后端基类。
- 核心不变量：正常返回时每条请求恰好对应一个结果或失败；保留 EOS 和相应概率；
  输出未 Padding；版本不变；抛出异常时没有部分交付，Runtime 成功返回时结果完整。
- 验证证据：安装集成及插件内确定性测试，具体结果由交付记录报告；真实模型待验证。
- 已知代价和风险：每个小 batch 仍保留全词表 logits；改变分块大小可能改变随机数消费及回答，
  不承诺不同 batch_size 下回答一致。采样分布与位置正确性需要实际 HF 模型验收。
- 何时重新评估：真实 Profile 显示 logits、Padding 或 CPU 吞吐是瓶颈时，再决定优化方式。
- 状态：Experimental；代码已实现，真实模型验收未完成。

参考：[HF 模型加载](https://huggingface.co/docs/transformers/en/main_classes/model)、
[生成配置与原始 logits](https://huggingface.co/docs/transformers/en/main_classes/text_generation)。

## 决策记录：可信内部输入不重复校验（2026-11-24）

- 要解决的问题：Runtime、插件入口和私有小 batch 方法重复检查同一条件，增加阅读与维护负担。
- 当前场景与约束：单调用方，通过既有配置校验/managed_plugin/generate_with_retries 进入插件。
- 最简单替代方案：每层保留防御；负责人明确选择按责任入口校验。
- 选择方案及理由：删除插件请求和版本参数的合法性检查、initialize 的配置类型/互斥重复检查，
  以及私有方法的初始化与 eval/generate 可调用性检查；保留请求容器快照和类型标注收窄。
- 核心不变量：实际版本匹配、生命周期合法性、加载资源条件与模型新输出的一致性继续检查。
  私有方法只由已建立前置条件的 generate 调用，不承诺可独立执行。
- 验证证据：非法请求与版本用例经 Runtime 进入；直接调用用例验证不重复结构校验。
  相关安装/Runtime/生命周期测试 54 项通过，安装测试内部另运行 27 项插件测试；
  全仓 Ruff、格式及主源码/插件共 22 个源文件的 mypy 通过。未重跑全量回归或真实模型测试。
- 已知代价和风险：绕过 Runtime 的调用方若违反契约，错误不保证由插件明确分类。
- 何时重新评估：出现新的外部入口时，在该入口明确校验责任，不自动在所有下游恢复防御。
- 状态：Required；规则已加入根目录 AGENTS.md，未新建拼写错误的 AGNETS.md。

## 决策记录：可归因的暂时失败交由 Runtime 重试（2026-11-24）

- 要解决的问题：单请求的暂时失败不应丢弃其他成功请求，也不应掩盖配置/引擎错误。
- 当前场景与约束：本地同步 HF generate 没有逐行错误报告；多请求异常无法精确归因。
- 最简单替代方案：全部异常向上抛出；代价是无法利用现有 GenerationFailure/Runtime 重试。
- 选择方案及理由：只在单请求 model.generate 调用抛出 TimeoutError 时生成可重试失败，
  其他异常继续抛出；不增加异常基类、拆批回退、插件内部重试或超时执行机制。
- 核心不变量：正常返回时每条请求恰好一个结果或失败；成功项不重试；请求 ID 和版本不变；
  仅 Runtime 消耗重试预算；未知错误不转换为可重试失败。
- 验证证据：安装集成与 Runtime 测试 41 项通过，安装测试内部另运行 35 项插件替身测试；
  故障注入验证失败前后成功项保留、Runtime 只重试失败 ID，以及其他异常原样传播。
  全仓 Ruff/格式检查及主源码/插件共 22 个源文件的 mypy 通过；未重跑全量回归或真实模型测试。
- 已知代价和风险：默认 batch_size>1 时只有实际单请求调用适用；TimeoutError 的可恢复性
  是当前约定，仍可能耗尽重试预算；真实引擎异常行为和恢复能力尚未验证。
- 何时重新评估：引擎提供明确的逐请求错误信息，或真实运行出现可识别的其他暂时错误时。
- 状态：Experimental。
