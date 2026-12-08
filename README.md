# ForgeRL

ForgeRL 面向需要验证 LLM 强化学习流程的开发者，通过插件组织 CPU 串行训练：
数据文件 → 生成 → 评分 → GRPO 更新 → 权重发布 → Rollout 加载，并保留逐条样本、指标与版本记录。
单人开发，仓库：<https://github.com/qygsCu/ForgeRL>。

当前 MVP 支持 CPU / float32 / 全参数训练、JSONL、system prompt 和四类独立插件。
异步流水线、GPU、LoRA、Checkpoint 恢复、热加载和独立效果评估未实现。
`ForgeRL_PROJECT_SPEC.md` 含长期规划，不代表全部能力已经实现。

## 安装

推荐 Python 3.11、独立环境。以下命令均在仓库根目录执行：

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . -e "./examples/huggingface_rollout[inference]" -e ./examples/math_reward -e ./examples/grpo -e "./examples/pytorch_trainer[models]"
forgerl --help
forgerl plugin list
```

列表应包含 `huggingface`、`math_reward`、`grpo`、`pytorch`，分别对应 rollout、reward、algorithm、trainer。
插件须安装在 ForgeRL 同一个 Python 环境；安装后重新启动命令即可，不要求热加载。
开发检查另安装 `python -m pip install -e ".[dev]"`；dev 包含离线微型模型测试需要的 Transformers。

本地已验证 Windows / Python 3.11 / CPU，CI 配置覆盖 Ubuntu 和 Windows。
Qwen 0.5B 的三份模型、梯度与 Adam 状态常驻内存估算约 12 GB，另有激活和加载临时内存，
32 GB 内存更适合试跑。这是容量估算，不是实测峰值。

## 快速开始：简单数学训练

先准备固定版本模型；下载后训练不需要网络、私人 API Key 或开发者个人缓存：

```powershell
hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-dir outputs/model-cache/Qwen2.5-0.5B-Instruct
New-Item -ItemType Directory -Force configs/local | Out-Null
Copy-Item configs/simple-math.example.json configs/local/simple-math.json
forgerl train --config configs/local/simple-math.json
```

`hf` 由 Hugging Face Hub 依赖提供。模型已准备好时无需重复下载。
其他 shell 可直接用 `forgerl train --config configs/simple-math.example.json`。
个人配置放在被忽略的 `configs/local/`，公开配置不含个人路径或秘密。

默认参数为 `max_steps=4`、`prompts_per_step=2`、`group_size=2`：每步两道题，每题两个回答，
执行四次更新，生成 16 条已评分样本。[训练集](data/simple-math/train.jsonl) 扩充为 16 道单步加减乘除题，
保留原有 8 题并新增 8 题；前 8 题含四种运算和 4 道新增题。
当前按文件顺序训练前 8 题；如需覆盖全部 16 题，将 `max_steps` 改为 8。
数据为手工流程验证样例，来源说明见 [source.json](data/simple-math/source.json)，不是独立评估集。

JSONL 每行只有两个字符串字段：

```jsonl
{"prompt":"1 + 1 =","reference_answer":"2"}
{"prompt":"3 + 4 =","reference_answer":"7"}
```

顶层 `system_prompt` 要求只输出一位数字；需启用 `tokenizer.use_chat_template`。
system 与 user 消息一起编码，参考答案只送评分，不进入模型输入。提示词不能强制模型遵守格式。
`numeric` 评分接受数值等价写法，不剥离空白、不提取解释中的答案。
相对路径按启动目录解析；tokenizer 必须匹配模型。

## 输出与失败行为

| 文件 | 内容 |
| --- | --- |
| `samples.jsonl` | 逐条题目、原样解码响应、参考答案、奖励、有效性、停止原因、生成版本 |
| `metrics.jsonl` | loss、平均奖励、裁剪前梯度范数、响应 token 数、学习率、Trainer 耗时 |
| `events.jsonl` | 生命周期、生成、更新、发布与状态事件 |
| `summary.json` | 最终状态、训练/发布/加载版本及运行错误 |
| `config.json` | Runtime 配置、任务与解析后的插件默认参数 |
| `training_config.json` | 成功运行的启动配置，含 tokenizer 和 system prompt |
| `weights/` | 初始与每步更新后模型、校验清单及 latest 指针 |

```powershell
Get-Content -Encoding UTF8 outputs/simple-math-cpu/summary.json
Get-Content -Encoding UTF8 outputs/simple-math-cpu/metrics.jsonl
Get-Content -Encoding UTF8 outputs/simple-math-cpu/samples.jsonl -Tail 4
```

四步成功时状态为 `FINISHED`，训练、发布和加载版本均为 `4`。五份 float32 完整权重预计占约 10 GB，
不含原始模型缓存。非零梯度、参数变化证明更新发生，不证明模型能力提升；同奖组的 advantage 可为零。

**复用 output_dir 会覆盖日志与已知配置/汇总，删除旧 weights，从 v0 重新训练。**
要保留证据请使用新目录。其他文件保留；重定向到外部位置的 weights 链接在删除前拒绝处理。
这不是恢复训练，失败不会回滚已删除的历史结果。生成、评分、更新、发布和加载的关键失败均终止运行，
训练更新不重试。逐条样本在训练前记录，不能仅凭样本存在判断更新完成。
成功退出码 0、预期操作失败 1、命令用法错误 2；JSON 汇总写 stdout，诊断写 stderr。

## 核心与扩展

| 组件 | 职责 |
| --- | --- |
| [training.py](src/forgerl/runtime/training.py) | 文件、配置与 tokenizer 适配 |
| [engine.py](src/forgerl/runtime/engine.py) | 生命周期、分组、版本、日志、串行循环 |
| [HF Rollout](examples/huggingface_rollout) | 生成 token 与生成策略的 old_logprobs |
| [数学 Reward](examples/math_reward) | 按 ID 返回有效奖励或评分失败 |
| [GRPO](examples/grpo) | 组内 advantage、裁剪策略目标、固定参考的 k3 KL |
| [CPU Trainer](examples/pytorch_trainer) | 当前/参考模型前向、反向传播、Adam、裁剪、导出 |

四个插件有独立 pyproject.toml，仅依赖 [公开 SDK](src/forgerl/sdk)。开发者提供配置模型、metadata、
生命周期和业务方法，通过 `forgerl.<kind>` entry point 注册。系统发现时读取声明而不创建实例，
在入口校验 options 后，通过 `managed_plugin` 管理 `initialize(PluginContext(config))` 和 shutdown。
Context 当前只有 config，不承诺其他服务注入；插件计算不重复校验已由上游建立的条件。

奖励接口是 `compute(Sequence[RewardSample]) -> RewardOutput`，输出 ID 必须完整对应输入。
合法可恢复评分失败用 valid=false 与原因表示；运行异常及非法协议不伪装成零分。
契约见 [ADR-0010](docs/adr/0010-reward-plugin-contract.md)、[GRPO](docs/adr/0013-grpo-loss-contract.md)、
[Trainer](docs/adr/0015-cpu-trainer-step.md)、[Runtime](docs/adr/0016-serial-runtime-weight-loading.md)。

独立构建、安装、发现、调用，不修改核心源码：

```powershell
python -m build --no-isolation --outdir outputs/distributions examples/math_reward
python -m pip install outputs/distributions/forgerl_math_reward-0.1.0-py3-none-any.whl
forgerl plugin inspect math_reward --kind reward
forgerl plugin test math_reward --kind reward --samples examples/math_reward/samples.json
```

可用 `python -m pip uninstall forgerl-math-reward` 模拟禁用，再运行原配置应明确报告缺失插件，不默默替换规则；
完成后重新安装 wheel。`plugin validate NAME --kind KIND --options FILE` 只校验插件参数，不加载模型。
SDK API 标识为开发期 1.0；旧版只有 generate 的 Rollout 不满足多步训练要求，必须实现 load_weights。
独立安装接入已有测试；课程的“基础业务能力→独立扩展新增能力”同样例对照仍需单独落实，
不能仅用列表多一项或切换同一插件的选项代替。

## 三类测试与故意改错

先安装开发依赖，所有命令在仓库根目录执行。测试不下载 Qwen、不依赖 GPU 或私人服务：

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q
```

| 类型 | 定位与关键断言 |
| --- | --- |
| 正常闭环 | `test_engine.py::test_four_steps_two_prompts_keep_groups_versions_and_task_order`：四步、两组分离、8 题顺序、版本一致 |
| 边界/失败 | `test_datasets.py`、`test_rollouts.py`、`test_weights.py`、`test_engine.py`：坏行定位、错版与篡改拒绝、评分失败不训练、更新失败不重试 |
| 扩展接入 | `tests/integration/`：临时环境独立安装并在仓库外调用；`test_training_cli_installed.py` 用本地随机微型模型运行真实四步 CLI，再检查坏数据与缺失插件 |

```powershell
python -m pytest tests/unit/runtime/test_engine.py tests/unit/runtime/test_datasets.py -q
python -m pytest tests/integration/test_training_cli_installed.py -q
python -m pytest tests/integration/test_math_reward_installed.py -q
python scripts/check_advantage_mutation.py
```

安装测试在临时 venv 复用第三方依赖，离线安装主包与插件，不修改开发环境，不用 PYTHONPATH 模拟发现。
微型模型验证真实前向、反向和编排，不验证数学能力；具体随机生成文字不是跨平台固定断言。
版本、身份、分组、有效评分和制品摘要有明确预期。

改错脚本只修改临时安装的 GRPO 副本：把总体标准差 correction=0 改为 1，运行独立数值参考测试，
再恢复原实现。pytest 退出码应为 0/1/0，即“原版通过→改错失败→恢复通过”。
原始源码不变，真实执行结果保存到 `outputs/mutation-check.json`。

本轮执行结果与未验证范围见 [本地核验记录](docs/validation/2026-12-08-mvp.md)。

## 构建、基础检查与 CI

```powershell
python -m ruff check .
python -m ruff format --check .
python -m mypy src
python -m build --no-isolation --outdir outputs/distributions .
python -m build --no-isolation --outdir outputs/distributions examples/math_reward
python -m build --no-isolation --outdir outputs/distributions examples/grpo
python -m build --no-isolation --outdir outputs/distributions examples/pytorch_trainer
python -m build --no-isolation --outdir outputs/distributions examples/huggingface_rollout
```

[CI](.github/workflows/ci.yml) 在 push、PR 或手动触发时运行 Ubuntu/Windows、Python 3.11 检查：
CPU 依赖 → Ruff/格式/mypy → 单元与安装集成测试 → 改错核验 → 主包及四个插件构建，
上传 JUnit、改错报告和发行文件。模型测试为离线模式，无需下载公开模型。

实际记录：<https://github.com/qygsCu/ForgeRL/actions/workflows/ci.yml>。
配置与本地通过不代表远端成功；本轮尚未为这些提交触发远端 CI，验收须核对对应 Commit 的真实 Actions 结果。

## 贡献与 AI 核验

通过 Issue 提交复现输入、预期和实际行为；开发使用主题分支和 PR。
扩展先说明公开接口、错误约定和测试，不向核心添加具体插件名称分支。
维护者 qygsCu 决定架构取舍、核验测试并合并；单人修改保留分主题 Commit 与自验记录，不虚构他人 Review。
可用 `git log --oneline -- src examples tests` 定位真实演进。

| 负责人 | 实质工作与定位 | AI 建议与验证 |
| --- | --- | --- |
| qygsCu（单人） | SDK、四类插件、配置/数据、循环与日志、测试及构建；见代码目录和 Git 历史 | AI 辅助实现及文档；采用组内总体标准差建议，通过独立参考断言与临时改错核验，确认错误实现失败、恢复通过 |

关键语义仍需负责人能够解释：固定 reference、生成 old_logprobs、反向传播、版本递增和发布失败行为。
设计记录见 [docs/adr](docs/adr)。统一 DESIGN.docx、最终发行冻结和 ZIP 解压自检仍待完成，
不把设计笔记或本地运行替代最终交付验收。

## 许可与已知限制

项目采用 [Apache-2.0](LICENSE)，允许复用和修改，并保留版权、许可声明及专利授权条件。
主要依赖许可：PyTorch 为 BSD-3-Clause，Pydantic 为 MIT，Transformers 与 Qwen2.5-0.5B-Instruct 为 Apache-2.0；
分发前核对实际版本并保留必要声明，模型缓存与训练权重不纳入 Git。
[GSM8K 小样例](data/gsm8k-mini) 保留官方来源版本、摘要和独立 MIT 许可证，未用作效果评估。

每批只更新一次，每步完整导出并重新加载权重，有实际 I/O 成本；不支持并发热切换或增量权重发布。
不支持恢复、异步陈旧轨迹、GPU 或 LoRA；只对协议允许的生成失败做有限重试。
未完成独立评估，不根据训练奖励或权重变化宣称能力提升。
最终交付应安装构建出的 wheel 自检，保留源码与 .git，在仓库外 release/RELEASE.md 记录
最终 Commit、Tag、制品 SHA-256 和实测命令，再在新目录解压 ZIP 验证。当前未据此宣称正式发布。
