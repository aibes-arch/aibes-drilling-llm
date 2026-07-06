# 05 训练设计

## 5.1 训练目标

通过 LoRA/QLoRA 微调开源小模型，使其具备以下能力：

1. 根据钻井参数判断正常工况。
2. 根据症状描述识别溢流、漏失、气侵、卡钻、井壁失稳等风险。
3. 用符合行业规范的语言解释原因并给出处理建议。
4. 基于资料进行可溯源的问答。

## 5.2 训练流程

```text
生成 SFT 数据
      │
      ▼
转换为 LLaMA-Factory 格式
      │
      ▼
部署 LLaMA-Factory（自动 clone + 安装）
      │
      ▼
注册数据集到 LLaMA-Factory/data
      │
      ▼
选择配置：LoRA 1.5B / QLoRA 7B
      │
      ▼
启动训练（llamafactory-cli train）
      │
      ▼
保存检查点至 saves/
```

## 5.3 数据集准备

```bash
# 生成 1200 训练 + 300 测试样本
python data/sft/generate_dataset.py

# 转换为 LLaMA-Factory 格式
cd data/sft
python convert_to_llamafactory.py
```

生成文件：

- `data/sft/drilling_train.jsonl`
- `data/sft/drilling_test.jsonl`
- `data/sft/drilling_sft.json`（LLaMA-Factory 用）
- `data/sft/dataset_info.json`（LLaMA-Factory 注册信息）

## 5.4 训练脚本

### 5.4.1 Linux GPU 服务器

```bash
bash train/run_training.sh train/qwen_lora_sft.yaml
bash train/run_training.sh train/qwen_qlora_sft.yaml
```

### 5.4.2 Windows CUDA

```cmd
train\run_training.bat train\qwen_lora_sft.yaml
```

### 5.4.3 脚本内部逻辑

`train/run_training.sh` 调用 `train/setup_llamafactory.py`：

1. 检查 `LLaMA-Factory/` 是否存在，不存在则 `git clone --depth 1`。
2. 若带 `--install`，执行 `pip install -e "LLaMA-Factory[torch,metrics]"`。
3. 复制 `data/sft/drilling_sft.json` 到 `LLaMA-Factory/data/`。
4. 合并 `dataset_info.json`，注册 `drilling_sft` 数据集。
5. 调用 `llamafactory-cli train <config>`。

## 5.5 训练配置说明

### LoRA 配置（`train/qwen_lora_sft.yaml`）

```yaml
model_name_or_path: Qwen/Qwen2.5-1.5B-Instruct
stage: sft
finetuning_type: lora
lora_target: all
lora_rank: 8
lora_alpha: 16
dataset: drilling_sft
cutoff_len: 2048
learning_rate: 0.0001
num_train_epochs: 3
per_device_train_batch_size: 2
gradient_accumulation_steps: 8
output_dir: saves/qwen2_5_1.5b_lora
```

### QLoRA 配置（`train/qwen_qlora_sft.yaml`）

```yaml
model_name_or_path: Qwen/Qwen2.5-7B-Instruct
finetuning_type: lora
quantization_bit: 4
quantization_method: bitsandbytes
lora_rank: 64
lora_alpha: 128
```

## 5.6 显存与硬件建议

| 显存 | 推荐模型/配置 | 说明 |
|------|---------------|------|
| 8GB | Qwen2.5-1.5B LoRA | 单卡即可训练 |
| 12–16GB | Qwen2.5-3B LoRA | 需自行新建 3B 配置 |
| 24GB | Qwen2.5-7B QLoRA | 本项目默认提供 |
| 48GB+ | Qwen2.5-7B/14B LoRA | 可关闭量化，使用 bf16 |

## 5.7 训练监控

- LLaMA-Factory 默认输出 loss 曲线到 `output_dir/`。
- 可通过 `logging_steps`、`eval_steps` 调整日志频率。
- 建议使用 `tensorboard --logdir saves/` 查看训练过程。

## 5.8 检查点与导出

训练结束后：

- LoRA 权重保存在 `saves/qwen2_5_1.5b_lora/`。
- 可使用 `llamafactory-cli export` 合并基座模型与 LoRA 权重。
- 导出后可用 `transformers` 或 `vLLM` 部署推理。

## 5.9 训练安全与注意事项

1. 训练环境建议使用虚拟环境或 conda，避免污染系统 Python。
2. 若服务器已有 CUDA 版 torch，谨慎执行 `--install`，避免被 CPU 版覆盖。
3. 训练数据应脱敏，不得包含真实井号、坐标、人员等敏感信息。
4. 训练仅为辅助模型，不能替代现场工程师判断。
