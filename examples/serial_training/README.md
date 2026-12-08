# CPU 多步串行训练

通过后端无关的 `forgerl.runtime.engine.run_serial_training` 连接生成、评分、轨迹组装、
Trainer/Algorithm、权重发布与重新加载。四个插件持续复用，CPU、每批一次更新、严格同版本接纳。
决策与失败边界见 [ADR-0016](../../docs/adr/0016-serial-runtime-weight-loading.md)。

## 运行

推荐使用 [简单数学配置](../../configs/simple-math.example.json)：Qwen2.5-0.5B-Instruct，
`max_steps=4`、`prompts_per_step=2`、`group_size=2`。数据扩充为 16 题，前 8 题含四种运算和 4 道新增题；
当前运行覆盖前 8 题、生成 16 条响应，完成四次更新。覆盖全部题目可将 max_steps 改为 8。
安装、固定版本模型下载、日志查看与三类测试见 [主 README](../../README.md)。

```powershell
forgerl train --config configs/simple-math.example.json
```

下面保留的 GSM8K 配置是可选历史样例，不是当前默认训练任务。

现已提供系统训练入口 `forgerl train --config`，文件配置见
[`config.file.example.json`](config.file.example.json)，每条 JSONL 记录包含字符串
`prompt` 和 `reference_answer`。相对路径按命令启动目录解析，system prompt 经 tokenizer
对话模板加入输入，参考答案只参与评分。原脚本入口保留给内存任务调用示例。

少量真实数据位于 [`../../data/gsm8k-mini/train.jsonl`](../../data/gsm8k-mini/train.jsonl)：
GSM8K 官方训练集前 8 条，保留原题，仅抽取 `####` 后的最终答案；来源版本和校验和见
[`source.json`](../../data/gsm8k-mini/source.json)，MIT 许可证见同目录 `LICENSE`。
原始来源为 <https://github.com/openai/grade-school-math>。这 8 条用于闭环试跑，不能作为测试集评估训练效果。

当前机器已经生成 `configs/local/gsm8k-mini.json`（不纳入版本控制），使用本地缓存的
SmolLM2-135M-Instruct、CPU/float32、8 步、每步 1 题、每题 4 个回答、生成上限 16 token。
从仓库根目录执行：

```powershell
$cli = 'D:\tools\Miniconda3\envs\ForgeRL\Scripts\forgerl.exe'
& $cli plugin list
& $cli train --config configs/local/gsm8k-mini.json
Get-Content -Encoding UTF8 outputs/gsm8k-mini-cpu/summary.json
Get-Content -Encoding UTF8 outputs/gsm8k-mini-cpu/metrics.jsonl
```

可复用输出目录：每次启动会覆盖日志与元数据，删除旧 `weights/` 并从 v0 重新训练。
需要保留旧结果时，请指定新的 `run.output_dir`。
8 步正常完成时 summary 的训练、发布和加载版本均为 8，状态为 FINISHED。
初始与每步更新后的完整权重共保存 9 份，135M float32 模型预计占约 5 GB 磁盘，
此估算不含模型缓存与其他输出。GSM8K 对 135M 模型较难，奖励可能全部为零；完成循环不证明模型能力改善。

下述为原脚本入口的安装与调用方式。

在 Python 3.11 环境、仓库根目录安装核心与示例插件：

```powershell
python -m pip install -e . -e "./examples/huggingface_rollout[inference]" -e ./examples/math_reward -e ./examples/grpo -e "./examples/pytorch_trainer[models]"
```

复制 `config.example.json` 为本地运行配置，将两个 `weights_path` 改为实际本地模型目录，
设置 `output_dir`（复用会清除旧权重并覆盖日志）。使用匹配 Trainer 初始模型的 tokenizer：

```powershell
python examples/serial_training/run.py --config examples/serial_training/config.local.json --tokenizer 本地模型目录
```

示例使用原始算式补全；聊天任务可添加 `--chat-template`。串行引擎本身不导入 Transformers，
分词和解码由适配脚本提供；不存在默认网络下载。不要提交本地缓存路径或实际大权重。
`config.local.json` 是复制后自行填写的文件，不在仓库中提供。

`SerialTrainingConfig` 是本次已实现范围的配置，不等于包含 Scheduler/Checkpoint 规划字段的
`ForgeRLConfig`。它拒绝未知字段，执行模式必须为 `colocated_sequential`。
内联 tasks 顺序循环，prompts_per_step 个 Prompt 各展开 group_size 条请求，max_steps 限制更新次数，
max_rollout_attempts 限制同步生成尝试次数；不提供阻塞引擎的强制墙钟超时。

## 生命周期与输出

先初始化 Algorithm、Reward、Trainer 和 Rollout，Trainer 导出实际初始模型为 v0，
Rollout 通过 `load_weights` 核验并加载，再运行：

```text
v0 生成/评分/更新 → 发布 v1 → 加载 v1
v1 生成/评分/更新 → 发布 v2 → 加载 v2
v2 生成/评分/更新 → 发布 v3 → 加载 v3 → 关闭全部插件
```

输出目录包含带插件默认参数的 `config.json`、`events.jsonl`、`metrics.jsonl`、`samples.jsonl`、`summary.json` 与 `weights/`。
逐步指标包含轨迹版本和更新后版本；summary 区分训练、发布和加载版本，成功结束三者相等。
复用输出目录时清理旧配置、汇总和 `weights/`，三个 JSONL 文件以覆盖模式打开，其他文件保留。
重定向到其他位置的 weights 目录（符号链接或 junction）在清理前拒绝处理。
失败时记录 FAILED、错误及已确认版本，保留本次部分制品；不回滚已清理的上次结果。
只有所有插件关闭成功才报告 FINISHED。

`samples.jsonl` 每行对应一个已评分响应，按请求顺序写入。字段包括 `run_id`、`step`、
生成时的 `policy_version`、`request_id`、`task_index`、`group_id`、原始题目 `prompt`、
实际送给评分插件的 `response`、`reference_answer`、`reward`、`reward_valid`、`reward_error`、
`finish_reason` 和有效响应 token 数 `response_tokens`。文件格式版本为 `schema_version="1.0"`。
题目不重复包含 system prompt；文件训练入口的 system prompt 见 `training_config.json`。
文本以 UTF-8 写入，不剥离空白，不提取答案；字符串内的换行转义保存在同一 JSONL 行中。

记录在评分输出通过协议检查后、轨迹接纳与训练更新之前按批 flush。合法评分失败保留
`reward_valid=false`、`reward=null` 和错误原因，随后原有训练接纳逻辑会终止该批次；
Trainer 或发布失败时已评分样本也保留。记录存在不表示该步已训练成功，应结合 metrics/events/summary 判断。
生成、解码或评分插件抛异常，或返回非法评分协议时，该批没有完整样本记录，查看现有失败汇总与事件；
不保证进程被强杀或断电时所有记录持久化。旧运行无法补回未保存的响应。

```powershell
Get-Content -Encoding UTF8 outputs/gsm8k-mini-cpu/samples.jsonl -Tail 4
# 以结构化形式显示响应，方便查看解释性文字与空白
Get-Content -Encoding UTF8 outputs/gsm8k-mini-cpu/samples.jsonl |
    ForEach-Object { $_ | ConvertFrom-Json } |
    Select-Object step, policy_version, prompt, response, reference_answer, reward, finish_reason |
    Format-List
```

新增记录需要重新运行训练；可复用 `run.output_dir` 覆盖旧记录，或指定新目录保留旧结果。

权重先写 `.pending-*` 目录，生成全部文件 SHA-256 清单与 Manifest，原子重命名后替换 latest.json。
每次加载在模型可用前校验 Manifest 摘要、版本、文件集合和文件内容。发布目录必须保持不可变。
完整权重每步保存、每步重载，成本真实存在；当前不自动清理历史制品，不宣称性能优化。

零奖励仍是合法评分，不因奖励相同跳步；失败评分整批终止，不填零。生成可做既有有限重试，
训练更新不重试。发布/加载失败时 Trainer 可能已前进，立即终止，禁止下一轮用旧权重生成。
加载失败保留 Rollout 的旧模型和版本，不把旧模型贴为新版本。

这不是可恢复 Checkpoint；不包含优化器、参考模型身份、数据位置和 RNG 的恢复协议。
多进程、异步、GPU、LoRA、Scheduler 插件尚未实现。

## 自检

```powershell
python -m pytest tests/unit/runtime/test_engine.py tests/unit/runtime/test_weights.py -q
python -m pytest tests/integration/test_huggingface_scaffold_installed.py -q
```

前者验证多步与故障、真实目录制品；后者安装真实包，并运行 HF 后端生成和加载契约测试。
2026-12-08 使用缓存 SmolLM2-135M-Instruct（revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`），
CPU/float32、group_size=8、learning_rate=1e-6 完成三步真实验证：轨迹版本 `[0,1,2]`，
发布/加载最终版本均为 3，状态 FINISHED，初始与最终权重内容摘要不同。
三步平均奖励 `[0.125,0.375,0.125]`，不据此声称训练效果改善。
验收临时大权重已清理，小型记录保留在 outputs/serial-runtime-* 文件中；普通运行保留全部发布目录。
详细记录见 [项目设计笔记](../../docs/design_notes/grpo最小实现.md)。
