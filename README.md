```markdown
# KnowBot 项目说明
Agent 的项目记录，方便后续持续更新与展示。

## 🚀 快速部署

### 1. 环境准备
* **依赖要求**：Python 3.12+、Docker / Docker Compose
* **安装依赖**（推荐使用 `uv`）：
    ```bash
    uv sync
```

### 2. 环境变量配置
在项目根目录新建 `.env` 文件，精简模板如下：
```ini
# ===== Model =====
ARK_API_KEY=your_ark_api_key
MODEL=your_model_name
BASE_URL=https://your-llm-endpoint/v1

# ===== Embedding & Rerank =====
EMBEDDING_MODEL=BAAI/bge-m3
EMBEDDING_DEVICE=cpu
DENSE_EMBEDDING_DIM=1024
RERANK_MODEL=your_rerank_model
RERANK_API_KEY=your_rerank_api_key

# ===== Storage (Milvus / DB / Cache) =====
MILVUS_HOST=127.0.0.1
MILVUS_PORT=19530
MILVUS_COLLECTION=embeddings_collection
DATABASE_URL=postgresql+psycopg2://postgres:postgres@127.0.0.1:5432/langchain_app
REDIS_URL=redis://127.0.0.1:6379/0

# ===== Auth =====
JWT_SECRET_KEY=replace-with-strong-random-secret
ADMIN_INVITE_CODE=knowbot-admin-2026

```

### 3. 启动服务

```bash
# 启动数据库、缓存与向量库依赖 (PostgreSQL, Redis, Milvus)
docker compose up -d

# 启动后端应用
uv run uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload

```

* **前端页面**：http://127.0.0.1:8000/
* **API 文档**：http://127.0.0.1:8000/docs

---

## ✨ 核心特性与创新点

* **混合检索与精排 (Hybrid Search)**：稠密向量 + BM25 稀疏向量，Milvus Hybrid Search + RRF 排序，并接入 Jina Rerank 提升召回精度。支持纯稠密检索双向降级。
* **流式输出与实时 RAG 可视化**：后端通过 `astream` 逐 token 推送，跨线程捕获事件循环（Event Loop）解决同步工具阻塞问题。前端通过 SSE + ReadableStream 实现检索状态与打字机文本的无缝衔接。
* **多级分块与 Auto-merging**：L1/L2/L3 三级滑动窗口切分。仅叶子块 (L3) 向量化写入 Milvus，父块写入 PostgreSQL。检索时优先召回 L3 并向上合并聚合上下文。
* **BM25 状态持久化机制**：词表与文档频次统计落盘于本地 JSON，入库与删除时执行增量计算，与 Milvus 严格同步，拒绝状态分裂。
* **主动终止机制**：前端 AbortController 拦截请求，后端捕获 GeneratorExit 显式调用 `task.cancel()`，立即释放模型推理资源。
* **完备的后管与会话记忆**：基于 JWT 的角色鉴权（RBAC）、Redis 缓存热点会话、PostgreSQL 持久化聊天历史，以及超长消息自动摘要压缩。

---

## 🏗 技术栈与目录结构

* **后端 (`backend/`)**：FastAPI、LangChain、SQLAlchemy、Pydantic、Redis、PostgreSQL。
* **前端 (`frontend/`)**：Vue 3 (CDN 单页应用)、marked、highlight.js。
* **向量库与模型**：Milvus (HNSW + 稀疏倒排)、本地 HuggingFace (bge-m3)、自定义 BM25。
* **数据 (`data/`)**：`bm25_state.json` (稀疏检索持久化状态)、`documents/` (原文件)。

---

## 🔌 API 概览

| 模块 | 接口路径 | 描述 |
| --- | --- | --- |
| **Auth** | `POST /auth/register` | 注册（支持管理员邀请码） |
|  | `POST /auth/login` | 登录，获取 Bearer Token |
|  | `GET /auth/me` | 获取当前用户信息 |
| **Chat** | `POST /chat` | 基础聊天（非流式） |
|  | `POST /chat/stream` | 流式聊天，返回 `text/event-stream` |
| **Session** | `GET /sessions` | 获取当前用户的历史会话列表 |
|  | `GET/DELETE /sessions/{id}` | 获取/删除指定会话 |
| **Docs** | `POST /documents/upload` | (管理员) 上传并切分向量化文档 |
|  | `DELETE /documents/{name}` | (管理员) 删除文档及同步清理 BM25 状态 |
|  | `GET /documents` | (管理员) 文档列表及 Chunk 统计 |

---

## 🧪 快速测试

利用 Ragas 框架进行检索与生成评估：

```bash
# 快速测试（5条）
uv run --with ragas --with datasets python -X utf8 eval/test_ragas_eval.py --quick

# 对比检索模式与完整测试（30条）
uv run --with ragas --with datasets python -X utf8 eval/test_ragas_eval.py --compare

```

---

## 📅 未来迭代 (Todo)

* **RAG 数据层**：文档结构化解析（按标题/段落粗拆，递归/语义分块兜底），特殊处理表格与代码块；增加多模态 Embedding 能力。
* **生成层优化**：子问题分解策略（CoT）、多文档 Refine 处理、多文档冲突显式声明。
* **Agent 拓展**：Multi-agent 架构剥离单一 Agent 负载、引入 SQL 助手、网络搜索能力扩展、复杂路径路由器规划。
* **评估与运维**：完善 Rerank 参数评估指标、优化 Memory 管理（MemO/LangMem）、增加死循环自愈检测。
