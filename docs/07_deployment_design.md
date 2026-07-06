# 07 部署设计

## 7.1 部署目标

将训练好的模型、RAG 知识库、规则基线封装为可对外服务的应用，支持：

- RESTful API 调用
- 可视化 Web 界面
- 本地/局域网快速演示
- 后续扩展为生产级微服务

## 7.2 部署架构

```text
┌──────────────────────────────────────────────┐
│                 客户端                        │
│  Web 浏览器 / 第三方系统 / 现场监控大屏       │
└───────────────┬──────────────────────────────┘
                │ HTTP
┌───────────────▼──────────────────────────────┐
│              FastAPI 服务                     │
│  /health   /diagnose   /rag                   │
└───────────────┬──────────────────────────────┘
                │
┌───────────────▼──────────────────────────────┐
│            钻井助手核心                       │
│  RAG 管道 │ 规则基线 │ 微调 LLM │ 结构化模型 │
└───────────────┬───────────────┬──────────────┘
                │               │
┌───────────────▼───────┐ ┌─────▼─────────────┐
│   向量库 Chroma       │ │  模型权重/检查点   │
│   data/chroma_db/     │ │  saves/           │
└───────────────────────┘ └───────────────────┘
```

## 7.3 API 服务

### 7.3.1 启动

```bash
# 若使用 Ollama 作为生成器
export OLLAMA_MODEL=qwen2.5:7b

# 启动服务
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

### 7.3.2 接口列表

| 方法 | 路径 | 说明 | 请求体 |
|------|------|------|--------|
| GET | `/health` | 健康检查 | - |
| POST | `/diagnose` | 工况/风险诊断 | `{"input": "...", "use_rag": true}` |
| POST | `/rag` | 资料问答 | `{"query": "...", "top_k": 4}` |

### 7.3.3 请求示例

```bash
curl -X POST http://localhost:8000/diagnose \
  -H "Content-Type: application/json" \
  -d '{"input": "WOB=0, RPM=0, FlowIn=30, SPP=16, HookSpeed=0", "use_rag": true}'
```

## 7.4 Web 可视化界面

### 7.4.1 启动

```bash
export OLLAMA_MODEL=qwen2.5:7b
python web/dashboard.py
```

### 7.4.2 功能

- **工况/风险诊断**：输入参数或症状，显示基线判断与 RAG 增强回答。
- **资料问答**：直接提问钻井规范、经验问题，返回带来源的回答。

### 7.4.3 访问

启动后浏览器打开 `http://localhost:7860`。

## 7.5 RAG 索引准备

首次部署前必须构建向量索引：

```bash
python rag/build_index.py --device cuda
```

索引构建完成后，`data/chroma_db/` 目录下会持久化向量数据。

## 7.6 模型权重部署

### 7.6.1 LoRA 权重

训练完成后，LoRA 权重保存在 `saves/qwen2_5_1.5b_lora/`。可通过以下方式加载：

- **LLaMA-Factory inference**：`llamafactory-cli chat <config>`
- **PEFT + transformers**：`PeftModel.from_pretrained(base_model, lora_path)`
- **合并导出后**：用 `transformers` 或 `vLLM` 直接加载合并模型

### 7.6.2 Ollama 部署

合并导出后，可打包为 Ollama Modelfile：

```dockerfile
FROM ./merged_model
SYSTEM "你是一名石油钻井工程专家..."
```

```bash
ollama create drilling-assistant -f Modelfile
ollama run drilling-assistant
```

## 7.7 生产化建议

1. **容器化**：使用 Docker 封装 API、Web、向量库与模型权重。
2. **模型服务**：高并发场景使用 vLLM / TGI 替代单线程加载。
3. **网关与鉴权**：增加 Nginx + Keycloak / JWT 保护 API。
4. **日志与监控**：记录每次请求输入输出，便于安全审计与模型迭代。
5. **多副本**：对 API 做负载均衡，向量库可共享网络存储。

## 7.8 安全与免责声明

1. 模型输出仅用于辅助决策，不能替代持证工程师判断。
2. 关键操作（如关井、压井、堵漏）必须依据最新规程执行。
3. 部署环境应做好访问控制，避免未授权调用。
4. 定期审核模型输出，发现危险建议立即下线修复。
