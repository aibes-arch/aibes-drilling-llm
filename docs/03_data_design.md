# 03 数据设计

## 3.1 数据来源

本项目数据由三类组成：

| 类型 | 来源 | 文件位置 |
|------|------|----------|
| 权威知识 | 国标、行标、国际培训教材、油服技术资料、学术文献 | `docs/knowledge_base/`、`docs/data_sources.md` |
| 合成训练数据 | 基于权威规则生成的参数/症状样本 | `data/sft/*.jsonl`、`data/sft/drilling_sft.json` |
| 评估数据 | 覆盖主要工况与风险的测试用例 | `data/eval/eval_cases.jsonl` |

权威来源详见 `docs/data_sources.md`，核心包括：

- GB/T 31033-2014《石油天然气钻井井控技术规范》
- SY/T 6426-2005《钻井井控技术规程》
- IADC WellSharp、IWCF 井控培训体系
- Schlumberger、Chevron Phillips 堵漏/卡钻技术资料
- SPE/IADC 论文、IntechOpen《Advances in Well Control》

## 3.2 知识库文档规范

每份 Markdown 知识库文档遵循统一结构：

```markdown
# 标题

## 1. 定义
## 2. 主要征兆/特征
## 3. 处理建议
## 4. 预防措施
## 5. 依据与引用
```

要求：

- 每个关键论断必须标注来源（如 `[GB/T 31033]`、`[IADC WellSharp]`）。
- 不使用未经验证的口语化描述。
- 安全操作建议优先于效率建议。

## 3.3 SFT 数据格式

采用 Alpaca 格式，字段如下：

```json
{
  "instruction": "根据参数判断工况",
  "input": "WOB=80kN, RPM=120rpm, SPP=18MPa, FlowIn=35L/s, HookSpeed=0m/min, ROP=12m/h",
  "output": "当前工况为钻进。依据是钻压、转速、泵压、流量均有效，大钩基本静止，并存在机械钻速。",
  "system": "你是一名石油钻井工程专家助手..."
}
```

| 字段 | 说明 |
|------|------|
| `instruction` | 任务描述 |
| `input` | 具体参数或症状 |
| `output` | 期望输出（判断+依据+建议） |
| `system` | 全局系统提示，限定专家身份与安全边界 |

## 3.4 数据生成规则

`data/sft/generate_dataset.py` 基于以下规则自动生成样本：

### 3.4.1 正常工况参数规则

| 工况 | 参数特征 |
|------|----------|
| 钻进 | WOB>0, RPM>0, SPP>0, FlowIn>0, HookSpeed≈0, ROP>0 |
| 起钻 | WOB=0, RPM=0, SPP=0, FlowIn=0, HookSpeed>0, ROP=0 |
| 下钻 | WOB=0, RPM=0, SPP=0, FlowIn=0, HookSpeed<0, ROP=0 |
| 循环 | WOB=0, RPM=0, SPP>0, FlowIn>0, HookSpeed=0, ROP=0 |
| 划眼 | WOB 低, RPM>0, SPP>0, FlowIn>0, ROP 低 |
| 接单根/静止 | 所有参数接近 0 |

### 3.4.2 复杂风险症状规则

| 风险 | 典型症状 |
|------|----------|
| 溢流 | 出口流量增加、池体积增加、立管压力下降、停泵后仍返出 |
| 漏失 | 出口流量减少、池体积减少、泵压下降 |
| 气侵 | 返出含气泡、泥浆密度降低、气测值升高 |
| 卡钻 | 悬重/扭矩异常、钻具无法活动、泵压异常 |
| 井壁失稳 | 井径异常、扭矩摩阻升高、返出大块坍塌岩屑 |

### 3.4.3 任务类型

每条样本随机选择任务类型：

- `identify`：仅判断
- `explain`：判断 + 解释
- `suggest`：判断 + 建议
- `report`：生成简报
- 资料问答：基于专家 QA 库

## 3.5 数据规模

| 数据集 | 数量 | 用途 |
|--------|------|------|
| `drilling_train.jsonl` | 1200 | LoRA/QLoRA 训练 |
| `drilling_test.jsonl` | 300 | 离线测试与人工抽检 |
| `drilling_sft.json` | 1200 | LLaMA-Factory 格式训练集 |
| `eval_cases.jsonl` | 20 | 自动评估用例 |

> 建议后续扩展到 2000+ 条，并引入真实脱敏现场数据。

## 3.6 数据质量控制

1. **来源校验**：每条生成规则与权威标准对齐，专家经验记录需经标准复核。
2. **人工抽检**：定期从生成样本中抽取 5%–10% 进行人工审核。
3. **安全过滤**：输出中避免出现“强行起钻”“不关井”等危险建议模板。
4. **去重与均衡**：按类别均衡采样，避免某类样本过多。
5. **版本管理**：数据集按版本保存，训练时记录使用的数据版本号。

## 3.7 向量化与索引

- 切分策略：`RecursiveCharacterTextSplitter`，chunk_size=500，chunk_overlap=100。
- 嵌入模型：`BAAI/bge-large-zh-v1.5`。
- 向量库：Chroma，持久化到 `data/chroma_db/`。
- 元数据：保留 `source_file`、`title`、`source_path`，用于引用追溯。
