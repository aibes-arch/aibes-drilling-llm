# 09 下一步行动计划

本文件给出项目完成后的推荐执行路线，分为三步：

1. **本地环境验证**（无需 GPU）
2. **GPU 服务器训练**
3. **评估与部署**

按顺序执行可最大限度降低风险，每一步都有明确的验证标准和排错入口。

---

## 第一步：本地验证环境

目标：在不依赖显卡的情况下，验证代码、数据、RAG 链路是否可用。

### 1.1 创建虚拟环境并安装依赖

```bash
cd drilling-llm
python -m venv venv

# Linux/macOS
source venv/bin/activate

# Windows
venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

> 若下载 Hugging Face 模型较慢，可设置镜像：
> ```bash
> export HF_ENDPOINT=https://hf-mirror.com
> ```

### 1.2 生成并检查 SFT 数据

```bash
python data/sft/generate_dataset.py
python data/sft/convert_to_llamafactory.py
```

验证标准：

- `data/sft/drilling_train.jsonl` 有 1200 行
- `data/sft/drilling_test.jsonl` 有 300 行
- `data/sft/drilling_sft.json` 存在且可正常 JSON 解析
- `data/sft/dataset_info.json` 存在并包含 `drilling_sft` 条目

快速检查：

```bash
python -c "import json; print(json.load(open('data/sft/dataset_info.json')))"
```

### 1.3 跑通基线评估

```bash
python eval/evaluate.py
```

预期输出类似：

```text
总样本数: 20
分类准确率: 55.00%
建议安全违规率: 0.00%
幻觉/不严谨表述率: 0.00%
可追溯性比例: 0.00%
```

验证标准：

- 脚本不报错
- 安全违规率为 0
- 各类别指标正常显示

### 1.4 构建 RAG 向量索引

```bash
python rag/build_index.py --device cpu
```

首次运行会下载 `BAAI/bge-large-zh-v1.5` 嵌入模型（约 1.2GB），请保证网络畅通。

验证标准：

- 出现 `[RAG] 索引构建完成`
- `data/chroma_db/` 目录生成且有内容

### 1.5 测试 RAG 问答

```bash
python rag/query.py "溢流的一级征兆有哪些？"
```

若未安装 Ollama 或不想加载大模型，可不带 `--model` 参数，仅查看检索片段：

```bash
python rag/query.py "溢流的一级征兆有哪些？"
```

验证标准：

- 返回与溢流相关的知识片段
- 片段来源文件正确，如 `02_kick_well_control.md`

### 第一步完成标志

- [ ] 依赖安装成功
- [ ] SFT 数据生成完毕
- [ ] 基线评估脚本跑通
- [ ] RAG 索引构建成功
- [ ] RAG 问答能返回相关知识片段

---

## 第二步：GPU 服务器训练

目标：在有显卡的服务器上完成 LoRA/QLoRA 微调。

### 2.1 上传项目到服务器

将 `drilling-llm/` 整个目录打包上传：

```bash
# 本地打包
tar czvf drilling-llm.tar.gz drilling-llm/

# 上传到服务器（示例）
scp drilling-llm.tar.gz user@gpu-server:/path/to/

# 服务器上解压
ssh user@gpu-server
cd /path/to
tar xzvf drilling-llm.tar.gz
cd drilling-llm
```

### 2.2 安装依赖（服务器端）

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

> 若服务器已有 CUDA 版 PyTorch，可跳过 `requirements.txt` 中 torch 相关依赖，避免被 CPU 版覆盖。

### 2.3 根据显存选择训练配置

| 显存 | 推荐配置 | 命令 |
|------|----------|------|
| 8GB | Qwen2.5-1.5B LoRA | `bash train/run_training.sh train/qwen_lora_sft.yaml` |
| 24GB | Qwen2.5-7B QLoRA | `bash train/run_training.sh train/qwen_qlora_sft.yaml` |
| 48GB+ | Qwen2.5-7B LoRA 无量化 | 复制 `qwen_lora_sft.yaml` 并修改模型路径 |

### 2.4 启动训练

```bash
# 示例：8GB 显卡
bash train/run_training.sh train/qwen_lora_sft.yaml
```

`run_training.sh` 会自动完成：

1. 克隆 LLaMA-Factory（若不存在）
2. 安装 LLaMA-Factory 依赖（`pip install -e ".[torch,metrics]"`）
3. 复制 `data/sft/drilling_sft.json` 到 `LLaMA-Factory/data/`
4. 合并 `dataset_info.json`
5. 调用 `llamafactory-cli train <config>`

### 2.5 监控训练

训练日志默认输出到配置中的 `output_dir`。可用 TensorBoard 查看：

```bash
cd LLaMA-Factory
tensorboard --logdir saves/
```

### 2.6 训练常见问题

| 问题 | 解决方案 |
|------|----------|
| 显存不足 | 改用 QLoRA、减小 batch_size、减小 cutoff_len、减小 lora_rank |
| 下载模型失败 | 设置 `HF_ENDPOINT=https://hf-mirror.com` |
| LLaMA-Factory 安装覆盖 CUDA torch | 先手动安装 CUDA 版 torch，再运行脚本并去掉 `--install` |
| 找不到 `llamafactory-cli` | 脚本会自动回退到 `python -m llamafactory.cli train <config>` |

### 第二步完成标志

- [ ] 项目上传到 GPU 服务器
- [ ] 依赖安装成功
- [ ] 训练脚本正常启动
- [ ] `saves/` 目录下生成 LoRA/QLoRA 权重
- [ ] 训练 loss 稳定下降

---

## 第三步：评估与部署

目标：用训练好的模型替换基线，完成评估并对外提供服务。

### 3.1 评估微调后的模型

当前 `eval/evaluate.py` 默认使用规则基线。接入微调模型有两种方式：

#### 方式 A：使用 LLaMA-Factory 推理

```bash
cd LLaMA-Factory
llamafactory-cli chat train/qwen_lora_sft.yaml
```

在交互式界面中输入测试用例，人工检查输出质量。

#### 方式 B：加载 LoRA 权重做批量预测

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model = "Qwen/Qwen2.5-1.5B-Instruct"
model = AutoModelForCausalLM.from_pretrained(base_model, trust_remote_code=True)
model = PeftModel.from_pretrained(model, "LLaMA-Factory/saves/qwen2_5_1.5b_lora")
```

将预测函数替换到 `eval/evaluate.py` 的 `predict_fn`，然后运行：

```bash
python eval/evaluate.py --output eval/report.json
```

### 3.2 合并模型权重（推荐用于部署）

```bash
cd LLaMA-Factory
python -m llamafactory.cli export \
  --model_name_or_path Qwen/Qwen2.5-1.5B-Instruct \
  --adapter_name_or_path saves/qwen2_5_1.5b_lora \
  --export_dir merged_model \
  --template qwen
```

合并后的 `merged_model/` 可直接用 `transformers` 或 `vLLM` 加载。

### 3.3 启动 API 服务

#### 使用 Ollama（简单演示）

```bash
# 将合并后的模型打包为 Ollama 模型
cat > Modelfile <<EOF
FROM ./merged_model
SYSTEM "你是一名石油钻井工程专家助手，熟悉 GB/T 31033、SY/T 6426、IADC WellSharp 等规范。请给出准确、安全、可追溯的判断与建议。"
EOF

ollama create drilling-assistant -f Modelfile
ollama run drilling-assistant
```

启动 FastAPI：

```bash
export OLLAMA_MODEL=drilling-assistant
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

#### 使用 HuggingFace Pipeline（本地加载）

修改 `rag/query.py` 或 `api/app.py` 中的生成器为 `load_hf_llm()`，适合不依赖 Ollama 的场景。

### 3.4 启动 Web 可视化界面

```bash
export OLLAMA_MODEL=drilling-assistant
python web/dashboard.py
```

浏览器访问：`http://localhost:7860`

### 3.5 API 测试

```bash
# 健康检查
curl http://localhost:8000/health

# 工况诊断
curl -X POST http://localhost:8000/diagnose \
  -H "Content-Type: application/json" \
  -d '{"input": "WOB=80kN, RPM=120rpm, SPP=18MPa, FlowIn=35L/s, HookSpeed=0m/min, ROP=12m/h"}'

# 资料问答
curl -X POST http://localhost:8000/rag \
  -H "Content-Type: application/json" \
  -d '{"query": "起钻时为什么要灌浆？"}'
```

### 第三步完成标志

- [ ] 微调模型评估指标达到预期（准确率 ≥ 80%，安全违规率为 0）
- [ ] 模型权重已合并或可通过 API 加载
- [ ] FastAPI 服务正常响应
- [ ] Web 界面可正常访问与交互
- [ ] 关键接口已人工抽查，输出符合安全规范

---

## 推荐执行顺序

```text
第一步：本地验证环境  →  第二步：GPU 服务器训练  →  第三步：评估与部署
```

如果当前没有 GPU 服务器，建议先把 **第一步** 跑通，并在此基础上继续丰富知识库和评估用例；等有服务器时直接执行 **第二步** 和 **第三步**。
