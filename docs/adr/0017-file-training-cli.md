# 文件训练配置与 CLI

### 决策：JSONL 输入适配后复用串行 Runtime
- 要解决的问题：用户需要从数据文件启动训练，在配置中指定 tokenizer 和 system prompt。
- 当前场景与约束：CPU 串行 MVP，本地模型与 tokenizer，固定配置，无 Checkpoint。
- 最简单替代方案：把读取和编码逻辑直接写入 CLI；这会让 Python 调用方依赖命令行模块。
- 选择方案及理由：CLI 调用 runtime.training.run_training(config_path)，入口读取配置、JSONL 并准备编码函数，再调用现有 run_serial_training。共享 SerialTrainingSettings 避免两种输入配置的运行参数定义分叉；原内存任务接口和示例脚本保留。
- 核心不变量：JSONL 每行只有 prompt/reference_answer，均为字符串；忽略空白行，拒绝空数据集与重复字段。文件入口校验一次，组扩展与请求 ID 仍由 Runtime 负责。参考答案不进入模型输入，响应解码不自动 strip 或提取答案。
- 验证证据（测试/实验）：完整 pytest 回归 554 项通过，Ruff 检查与格式检查通过，src 的 28 个源文件通过 mypy。数据读取测试覆盖中文、顺序、坏行定位、类型、未知和重复字段；入口测试覆盖消息格式、答案隔离、原始文本和 PAD 回退；CLI 串联替身插件执行三步、真实快照发布及加载。本地 SmolLM2-135M-Instruct tokenizer 编码 system/user 消息得到 29 个 token，解码确认 system 指令存在；未通过新 CLI 执行真实模型训练。
- 已知代价和风险：数据和 token 一次性驻留内存；相对路径按启动工作目录解析；tokenizer 必须匹配模型，模板须支持所用角色，指令不保证生成符合评分格式。成功运行额外保存 training_config.json，失败运行沿用引擎现有诊断与 config.json。
- 何时重新评估：数据无法一次性装入内存，或出现多格式、多 tokenizer 后端的实际需求时。
- 状态：文件入口 Required；Checkpoint、在线数据下载、流式加载与 Dataset 插件 Deferred。

从仓库根目录复制 examples/serial_training/config.file.example.json 为本地配置，将三处 LOCAL_MODEL_DIRECTORY 改为本地模型/tokenizer 目录，设置 output_dir 后执行（复用目录将覆盖日志、清理元数据并删除旧 weights，见 ADR-0016 的复用决策）：

```powershell
forgerl train --config examples/serial_training/config.file.local.json
```

训练配置中的 dataset.path 指向 UTF-8 JSONL。system_prompt 可省略；设置时要求 tokenizer.use_chat_template=true。Transformers 在加载 tokenizer 时延迟导入。CLI 成功输出 JSON 汇总，插件进度输出到 stderr；使用错误退出码 2，运行失败退出码 1。
