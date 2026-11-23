# Hugging Face Rollout 学习框架

这是独立可安装的插件框架，注册在 `forgerl.rollout` 下，名称为 `huggingface`。
当前仅完成声明、配置、调用前置检查和资源引用清理；**尚不能加载模型或生成回答**。
`initialize()` 和 `generate()` 的核心位置明确抛出 `NotImplementedError`，由负责人实现。
不依赖 Runtime 私有代码，不修改核心仓库的后端名称分支。

## 安装与查看

在已经安装 ForgeRL 的环境中，从仓库根目录执行：

```bash
python -m pip install ./examples/huggingface_rollout
forgerl plugin inspect huggingface --kind rollout
forgerl plugin validate huggingface --kind rollout --options examples/huggingface_rollout/options.example.json
```

配置校验只验证结构和参数，不证明模型目录存在、Hub 模型可访问或推理可用。
选项文件中的路径是占位示例。也可使用 `options.hub.example.json` 校验模型名称模式。
实际参数来自用户的 `PluginSelection.options`，由插件的配置类校验后，经
`initialize(PluginContext(config))` 传入；generate 不接收采样配置。

| 字段 | 约束 | 用途 |
| --- | --- | --- |
| weights_path | 与 model_name 二选一；非空、非纯空白字符串，不自动 strip | 本地完整模型目录，包含配置与权重 |
| model_name | 与 weights_path 二选一；非空、非纯空白字符串 | Hugging Face Hub 模型 ID，如 Qwen/Qwen2.5-0.5B-Instruct |
| policy_version | 非负 int，拒绝 bool/字符串 | 成功加载后声明实际权重版本 |
| max_new_tokens | 正 int，拒绝 bool/字符串 | 插件内部控制并验证生成上限 |

配置冻结并拒绝未知参数。首版固定 CPU/float32、temperature=1，不做 top-k/top-p
截断或其他分布修改；因此暂不暴露这些字段。系统持有匹配的 tokenizer，插件不创建它。
采样参数在同一个已初始化实例及其重试过程中不变。

本地模式：

```json
{"weights_path": "D:/Models/Qwen2.5-0.5B-Instruct", "policy_version": 0, "max_new_tokens": 32}
```

Hub 模式：

```json
{"model_name": "Qwen/Qwen2.5-0.5B-Instruct", "policy_version": 0, "max_new_tokens": 32}
```

二者不能同时非空，也不能同时省略或为 null。模型名称模式在 HF-01 完成后，由
`from_pretrained(model_name)` 按 HF 标准行为下载并复用缓存；配置校验不联网。
本地路径模式需检查目录并使用 `local_files_only=True`，失败时不能自动回退为 Hub ID。

## 负责人实现顺序

1. **HF-01，initialize：加载与发布状态。** 在方法内部导入 Transformers，使用
   `AutoModelForCausalLM.from_pretrained` 加载真实预训练模型：weights_path 模式只用
   本地文件，model_name 模式允许从 Hub 下载/读取缓存。两种模式都明确 CPU/float32。
   检查模型及 EOS 等生成配置，调用 eval。所有步骤成功后再保存
   `_model`、`_config`、`_policy_version`。失败时不发布版本。完成后再用实际
   Transformers 类型替换 `_model` 当前的 object 注解。
2. **HF-02，generate：使用 HF 推理 API。** 先处理单请求，再顺序处理多个请求。
   输入 Token IDs 的张量为 `[1, P]`；构造匹配的 attention_mask。在 inference_mode
   下调用 model.generate。显式指定随机采样、关闭截断/惩罚/强制 EOS 等分布修改，
   不直接沿用模型自带的采样默认值。不能重新分词、补 BOS 或应用模板。
3. **HF-03，generate：转换输出。** 从完整 sequences 切掉 P 个 Prompt Token，
   用每步原始 logits 的 log_softmax 取实际采样 Token 对应的值。若使用
   `output_logits=True`，还需 `return_dict_in_generate=True`；它保留全词表分数，
   首次用短输出验证，后面再测内存成本。保留实际第一个 EOS 和概率，检查长度及
   停止原因，转成 tuple，创建 GenerationResult/GenerationBatch。

不要通过重写 `_policy_version` 来满足预期版本。现在没有热更新与并发控制机制，
单调用方串行使用；shutdown 清除引用不等于释放所有可能被外部持有的模型内存。
不要在生成异常时自动补零、静默少返回一条、统一标记 retryable=True 或内部重试。
第一次可以先让异常终止整次调用；出现明确的可恢复请求失败后再定义分类。

实现核心前，在专用推理环境安装可选依赖：

```bash
python -m pip install "./examples/huggingface_rollout[inference]"
```

当前框架不执行下载/加载；上述模型名称下载路径由负责人在 HF-01 实现。
Transformers 尚未选定经过实测的版本，完成真实推理后应记录
版本组合。主仓库 CPU 测试、插件发现和配置校验不需要可选推理依赖。

## 完成后的验收清单（目前待实现、待验证）

- 真实模型目录加载、Hub 首次下载及缓存复用；无效目录/下载失败时状态未发布；关闭可重复执行。
- 未初始化/关闭后拒绝 generate；错误策略版本拒绝执行。
- 单请求成功、多个请求的身份对应及共享 Prompt 多次采样。
- 第一个 Token 为 EOS、提前 EOS、恰好长度上限；EOS 与 PAD 共用 ID 时不误删。
- Token 和 logprob 对齐，结果无 Padding，按插件配置检查长度；独立前向核对概率。
- 使用已有 generate_with_retries 调用；测试用故障注入与真实模型验证应分别报告。

当前安装集成测试明确检查框架中的 NotImplementedError。完成 HF-01 后，应把这项
阶段性断言替换成真实加载成功/失败及状态发布测试，不能把“核心未实现”长期当验收标准。

参考：[模型加载 API](https://huggingface.co/docs/transformers/en/main_classes/model)、
[生成与原始 logits](https://huggingface.co/docs/transformers/en/main_classes/text_generation)。

## 设计记录：先交付可检查框架，核心由负责人实现（2026-11-23）

- 要解决的问题：负责人需要独立完成权重状态与生成概率核心路径，同时复用插件工程样板。
- 当前场景与约束：本地 Transformers API，真实预训练完整权重，单调用方、CPU/float32；用户配置在初始化传入，不恢复公共 GenerationConfig。
- 最简单替代方案：先写独立脚本；本次复用数学奖励示例的独立发行包结构，让发现与配置校验可先验证。
- 选择方案及理由：只实现配置、元数据、入口点、前置检查和引用清理；核心保留明确异常与 HF-01/02/03 标记，不用假成功结果替代实现。
- 核心不变量：未完成初始化不发布版本；generate 保留实际版本约束；tokenizer 在系统侧；不隐式修改采样分布。
- 验证证据：主仓库的安装集成测试从临时独立环境验证入口点、配置、核心未实现时明确失败与清理；结果由交付说明报告。
- 已知代价和风险：当前不能推理，前置检查不证明实际模型或概率正确；推理依赖版本尚未实测。
- 何时重新评估：完成真实模型验收、需要 GPU 或测出输出 logits 的内存成本后再调整。
- 状态：框架为 Required；HF-01/02/03 为负责人待实现内容，不能视为插件已完成。

本次框架验证：安装集成测试 1 项通过（临时 venv 中离线安装、真实入口点与 CLI
检查、严格配置及未实现状态检查）；全仓 Ruff、格式检查通过，主源码与插件共
22 个源文件 mypy 通过。未重跑全量回归，未安装推理 extra 或下载/加载模型，
未验证实际生成、logprob、GPU 或权重切换。

## 模型来源与 WeightSnapshot 的边界

当前配置表达启动来源，不宣称已经验证权重完整性。WeightSnapshot 描述已发布的
权重制品：uri、policy_version、format、checksum 及协议版本；它不是模型对象，
也不自动下载、加载或验证文件。现有 SDK 仅检查这些字段形式是否合法。

后续 Trainer 发布权重后，Worker 应先解析 Snapshot、验证制品与支持的格式，加载
成功后再报告新版本。本插件尚未实现 load_weights 或热更新，不通过本次框架提前承诺。
Hub 模型名称不直接提供 ForgeRL 的校验和与版本清单，不能伪造 checksum 来包装成
Snapshot；如以后统一启动与权重更新，应先解析为固定制品，再定义完整性清单。
多分片目录如何计算 checksum 也需要定义，不能只对路径字符串取哈希。

HF revision 标识仓库版本，与 RL 的 policy_version 不同。使用 Hub 默认分支时，
名称不是不可变制品标识；真实验收应记录解析后的 revision 和软件版本，并让系统
tokenizer 使用匹配的来源。当前 policy_version 仍是调用方声明，没有完整性证明。

两种来源配置及二选一校验已完成。下载、缓存、完整性与权重切换尚未实测；核心继续
由负责人实现。参考：[HF 模型加载](https://huggingface.co/docs/transformers/en/main_classes/model)、
[Hub 下载与缓存](https://huggingface.co/docs/huggingface_hub/en/guides/download)。
