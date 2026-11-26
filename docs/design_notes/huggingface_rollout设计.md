### 1.verl源码解析：
位置：verl\verl\workers\rollout\hf_rollout.py
1. **DataProto**: 用来在不同模块之间传递一批样本的数据容器（prompt、回答、奖励、log probability 等数据都能放）
| 字段 | 内容 | 示例 |
|---|---|---|
| `batch` | 按样本组织的张量 | token IDs、mask、奖励、log probability |
| `non_tensor_batch` | 按样本组织的非张量数据，以 NumPy 数组保存 | 样本 ID、原始文本、评分规则 |
| `meta_info` | 当前这批数据的公共信息或操作参数 | 温度、EOS ID、是否验证、运行指标 |
2. _generate_minibatch()函数：
   - 参数为DataProto，传入rollout的一个batch，读配置。主要参数有：da_sample(是否根据概率分布取样), temperature, top-p, top-k, max_length。填写配置
   - transfomers.GenerationConfig生成generation_config
   - DataProto.batch中存放input_id, attention_mask和positiom_ids，读取
   - 调用generate()生成rollout
   - 补齐长度，切出prompt和response，为回答补全位置编号和有效位置mask，封装返回值，切回训练模式
   - 由于verl支持top-p, top-k, temperature等参数，而PPO算法要求拿到原生的log_prob，所以verl先采样一次，再算一次前向传播拿到log_prob，而不使用return_dict_in_generate=True直接拿到log_prob。forgerl目前不支持top-k等参数的指定，如果后续需要拓展此功能，需要注意这一点
注意：verl的多回答采样已在上层生成多个重复prompt，_generate_minibatch()中不需要考虑


### 迁移到ForgeRL:
1. 因为相较于verl，forgerl涉及插件初始化与销毁开销，尽量减少同权重的多次rollout操作
2. generate函数将多个rollout分成多个batch，多次调用内部函数后拼接答案
3. 使用上层调度实现单prompt多回复，不在插件中实现