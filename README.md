# Enterprise-RAG-Knowledge-Base

一个面向真实业务场景的**私有文档智能问答后端**。基于 FastAPI + LangChain + ChromaDB 构建，旨在解决大语言模型（LLM）无法理解企业内部私有数据、易产生“幻觉”等核心痛点。

## 🌟 核心亮点与工程化设计

*   **🔍 知识检索与溯源**：实现本地 PDF 文档的深度解析与智能切分（Chunking），结合 BGE 中文向量模型与 ChromaDB 建立持久化知识库。支持 Top-K 检索，并在流式返回中附带**精确的引用来源与页码（Citations）**，彻底解决模型胡编乱造的问题。
*   **⚡ 流式响应**：基于 SSE (Server-Sent Events) 协议实现打字机级别的流式输出，大幅降低首字等待焦虑，提升用户体验。
*   **🛡️ 可用保障**：考虑到真实业务中大模型 API 极不稳定，系统底层引入了 `Tenacity` 指数退避重试机制；针对首 Token 建立失败的场景，设计了**异常降级兜底策略**，确保服务绝不崩溃白屏。
*   **🔌 模型兼容**：接口采用 OpenAI 兼容协议，底层无缝支持 DeepSeek、Qwen、OpenAI 或本地 Ollama 等多种大模型服务。

## 📸 产品界面演示
<div align="center">
  <img src="demo.png" width="90%" alt="企业级 RAG 问答系统界面演示" />
  <p><i>界面支持流式打字机效果、SSE 异常降级以及精确的 PDF 页码溯源引用</i></p>
</div>

---

## 🛠️ 技术栈与目录结构

- **核心框架**：FastAPI, LangChain
- **向量检索**：ChromaDB, Sentence-Transformers (BAAI/bge-small-zh-v1.5)
- **前端界面**：Streamlit, Requests
- **工程依赖**：Tenacity (重试), Pydantic (数据校验), FastAPI StreamingResponse (SSE 流式推送)


## 目录结构

```text
Enterprise-RAG-Knowledge-Base/
├─ app/
│  ├─ config.py        # 配置与环境变量
│  ├─ providers.py     # Embeddings / Chroma / ChatOpenAI 工厂
│  ├─ rag.py           # 检索、Prompt、Tenacity 建流重试
│  ├─ streaming.py     # SSE 事件与流式降级逻辑
│  └─ main.py          # FastAPI 应用与 /api/chat
├─ scripts/
│  └─ ingest.py        # PDF 扫描、切分、重建 Chroma 索引
├─ docs/               # 把你的 PDF 放在这里（支持子目录）
├─ data/chroma/        # Chroma 持久化目录（运行后生成）
├─ frontend.py         # Streamlit 流式聊天前端
├─ requirements.txt
├─ requirements-frontend.txt
└─ .env.example
```

## 1. 安装

需要 Python 3.11+（代码使用了 `asyncio.timeout`）。

```powershell
cd Enterprise-RAG-Knowledge-Base
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux：

```bash
cd Enterprise-RAG-Knowledge-Base
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

首次使用本地 BGE 向量模型时会下载模型（约 100 MB 级别），并且 `sentence-transformers` 会一并安装 PyTorch，安装体积较大。如果只使用远端 Embeddings，可以移除该依赖并切换 `EMBEDDING_PROVIDER`。如果 Hugging Face 访问慢，可以在 `.env` 中设置镜像：

```env
HF_ENDPOINT=https://hf-mirror.com
```

## 2. 配置

```powershell
Copy-Item .env.example .env
```

然后至少填写大模型 Key：

```env
LLM_API_BASE=https://api.deepseek.com
LLM_API_KEY=sk-xxxxxxxx
LLM_MODEL=deepseek-chat
```

接口使用 OpenAI 兼容协议，因此也可以换成 Qwen、OpenAI 或本地 Ollama：

```env
# Ollama 示例
LLM_API_BASE=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=qwen2.5:7b
```

Embedding 默认在本地运行，无需 API Key。如果需要改用远端 Embeddings，请设置：

```env
EMBEDDING_PROVIDER=openai_compatible
EMBEDDING_MODEL=text-embedding-v3
EMBEDDING_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBEDDING_API_KEY=sk-xxxxxxxx
```

> 更换 Embedding 模型后必须重新执行入库。不同模型的向量维度可能不同，不能共用同一套 Chroma 索引。

## 3. 放入 PDF 并建立索引

把 PDF 放到 `docs/`（可放子目录），然后：

```bash
python scripts/ingest.py
```

脚本会：

1. 递归扫描 `docs/**/*.pdf`；
2. 提取每一页文本，清理空字符与多余空行；
3. 使用 `RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)` 切分；
4. 全量重建 Chroma 集合，文本块带 `source`、`page`、`chunk_index` 元数据。

这是**全量重建**：每次运行都会先删除旧集合，再写入新索引。尽量在 API 未运行时执行，完成后重启 API。

默认是严格模式：只要某个 PDF 读取失败，本次就中止且不会改动旧索引；修复损坏文件后重新运行即可。若 PDF 是纯扫描件、没有文字层，则该文件会被跳过。

如果指定其他目录：

```bash
python scripts/ingest.py --docs-dir "D:\my-pdfs"
```

### 关于扫描版 PDF

`pypdf` 只能提取 PDF 中已有的文字层。纯图片扫描件会提取不到内容，需要先用 OCR（例如 `ocrmypdf` 或 PaddleOCR）处理成可搜索 PDF。

## 4. 启动 API

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8001
```
本项目默认使用 8001 端口以适配大多数本地微服务开发环境。若存在端口冲突，可自行修改端口配置。

- Swagger：<http://127.0.0.1:8001/docs>
- 健康检查：`GET http://127.0.0.1:8001/api/health`

首次启动会预热向量模型；若预热失败，服务不会退出，请求会重试初始化并通过 SSE 返回降级提示，方便排查。

## 5. 调用 SSE 接口

请求体：

```json
{ "question": "这份文档的主要结论是什么？" }
```

PowerShell 测试：

```powershell
curl.exe -N -X POST "http://127.0.0.1:8001/api/chat" `
  -H "Content-Type: application/json" `
  -d "{\"question\":\"文档的主要结论是什么？\"}"
```

Bash / macOS：

```bash
curl -N -X POST http://127.0.0.1:8001/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"文档的主要结论是什么？"}'
```

返回为 `text/event-stream`，一次典型输出：

```text
event: meta
data: {"request_id":"...","model":"deepseek-chat","retrieval_k":3}

event: sources
data: {"items":[{"citation":"[资料1]","source":"manual.pdf","page":3,"chunk_index":12,"preview":"..."}]}

event: token
data: {"content":"根据资料"}

event: token
data: {"content":"，结论是…… [资料1]"}

event: done
data: {"request_id":"...","fallback":false}
```

### 事件说明

| event | 含义 |
|---|---|
| `meta` | 请求 ID、模型名、检索数量 |
| `sources` | 命中的 3 个文本块来源、页码和预览；没有结果时 `items` 为空 |
| `token` | 模型增量文本；前端按到达顺序追加即可 |
| `error` | 降级错误信息；`fallback: true` |
| `done` | 流结束；含 `fallback` 和可选的 `reason` |

正常顺序：`meta → sources → token* → done`。发生异常时仍保持 SSE 200，用 `error` 事件说明，同时下发可展示的兜底文本；前端应以最后一个 `done` 作为结束标志。

### 前端（Next.js）读取示例

`EventSource` 只支持 GET，因此这里用 `fetch` + `ReadableStream`：

```ts
async function askRag(
  question: string,
  onToken: (text: string) => void,
  onSources: (items: unknown[]) => void,
) {
  const res = await fetch("http://127.0.0.1:8001/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });

  if (!res.ok || !res.body) {
    throw new Error(`HTTP ${res.status}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const handleFrame = (frame: string) => {
    let event = "message";
    const dataLines: string[] = [];
    for (const line of frame.split(/\r?\n/)) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
    }
    if (!dataLines.length) return;
    const data = JSON.parse(dataLines.join("\n"));
    if (event === "token") onToken(data.content);
    if (event === "sources") onSources(data.items);
    if (event === "error") console.warn("RAG fallback:", data.message);
  };

  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value, { stream: !done });
    const frames = buffer.split(/\r?\n\r?\n/);
    buffer = frames.pop() ?? "";
    frames.forEach(handleFrame);
    if (done) {
      if (buffer.trim()) handleFrame(buffer);
      break;
    }
  }
}
```

前端跨域来源需在 `.env` 的 `CORS_ORIGINS` 中登记，修改后重启 API。

## 超时、重试与降级设计

1. **超时**
   - `ChatOpenAI` 设置 `timeout=LLM_TIMEOUT_SECONDS`；
   - 建流等待首 token、以及后续读取每个 token 都额外包了 `asyncio.timeout`，避免 SDK 或代理卡住时无限等待。
2. **Tenacity 重试**
   - 使用 `AsyncRetrying`，总尝试次数 = `LLM_MAX_RETRIES + 1`（默认 3 次）；
   - 指数退避 + jitter，仅重试网络错误、HTTP 429 和 5xx；401/400 等配置错误不重试；
   - SDK 自身的 `max_retries` 设为 0，避免双重重试、次数不可控。
3. **为何只重试建流阶段**
   - 真正的流式输出一旦已经下发了 token，再重试会造成重复文本；
   - 因此在首 token 之前可以安全重试，首 token 之后若中断，会补发中断提示并结束；
   - 如果未输出任何内容就失败，SSE 会返回完整兜底提示。
4. **异常降级**
   - 检索失败：返回“知识库暂不可用”的 SSE 兜底；
   - 模型建流失败 / 空响应：返回“大模型服务暂不可用”的兜底 token；
   - PDF 未入库或无命中：直接提示先入库，不调用模型，避免幻觉。

## 配置项速查

| 变量 | 默认值 | 说明 |
|---|---|---|
| `LLM_API_BASE` | `https://api.deepseek.com` | OpenAI 兼容 API 地址 |
| `LLM_API_KEY` | 空 | 大模型 Key |
| `LLM_MODEL` | `deepseek-chat` | 模型名 |
| `LLM_TIMEOUT_SECONDS` | `60` | 请求/读块超时 |
| `LLM_MAX_RETRIES` | `2` | 首次建流失败后的重试次数 |
| `EMBEDDING_PROVIDER` | `local` | `local` 或 `openai_compatible` |
| `EMBEDDING_MODEL` | `BAAI/bge-small-zh-v1.5` | 本地或远端向量模型 |
| `RETRIEVAL_K` | `3` | 检索文本块数量 |
| `CHROMA_DIR` | `data/chroma` | 本地向量库目录 |
| `CORS_ORIGINS` | `localhost:3000` | 允许跨域的前端地址，逗号分隔 |

## 已知限制

- Chroma 索引与 embedding 模型绑定，换模型后需要重建。
- 入库是全量重建，文档很多时耗时，且不适合与线上写入并发操作。
- 没有对话历史、多轮改写和 OCR；每次问答独立检索。
- 本地 embedding 模型会随进程加载；多 uvicorn worker 会重复占用内存，建议单进程运行。
- 接口没有鉴权，默认只适合本地或内网使用。公网部署请在反向代理层增加认证、限流与访问控制。
- SSE 请求使用 `fetch` POST，因此不能用浏览器原生 `EventSource`（后者只能 GET）。

## Streamlit 前端

`frontend.py` 通过 `requests` 读取 FastAPI 的 SSE 流，再把 `token` 内容交给 Streamlit 原生 `st.write_stream`，实现逐字渲染；引用来源、页码和预览会在回答下方以 `st.caption` 展示。

安装前端依赖（如果已经建好后端 `.venv`，直接复用即可）：

```powershell
cd "C:\Users\HONOR\Desktop\Enterprise-RAG-Knowledge-Base"
.\.venv\Scripts\python.exe -m pip install -r requirements-frontend.txt
```

先启动 FastAPI：

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8001
```

再打开另一个终端启动 Streamlit：

```powershell
cd "C:\Users\HONOR\Desktop\Enterprise-RAG-Knowledge-Base"
.\.venv\Scripts\python.exe -m streamlit run frontend.py
```

Streamlit 默认打开 `http://localhost:8501`。如果 RAG 后端地址不是 `http://127.0.0.1:8001/api/chat`，可在启动前设置：

```powershell
$env:RAG_API_URL = "http://其他地址:端口/api/chat"
.\.venv\Scripts\python.exe -m streamlit run frontend.py
```

