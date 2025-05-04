# rag-omni

![rag-omni，通用 RAG 示例](doc/assets/rag-omni-cover.webp)

rag-omni 是一个通用的检索增强生成（RAG）示例，演示如何把文档转成可检索的知识库，并将检索结果用于多轮问答。仓库提供可直接建索引的样例数据，也可以换成自己的产品手册、技术资料或其他文档。

## 工作流程

- **离线建库**。将 PDF 或 Word 文档解析、切分成带来源文件名的 JSON 片段，再为选定的检索算法构建索引。示例数据已完成预处理，可以直接建索引。
- **在线问答**。Web 页面提交问题和会话 ID。RAG 服务按需结合对话历史重写追问，调用检索服务获取候选片段，再交给模型生成回答。接口同时返回答案和召回片段。
- **检索与生成**。检索服务启动时选择 BM25、BGE 或 OpenAI Embedding 中的一种，并加载对应的索引。RAG 服务可连接本地模型或外部 OpenAI 兼容的 Chat Completions API。

![rag-omni 工作原理。离线切分文档并生成索引，在线检索候选片段并生成回答](doc/assets/rag-omni-architecture.png)

## 快速上手

体验仓库样例时，可使用 **BM25 检索 + 已有的模型 API**。后端使用 Python 3，前端使用 Node.js 和 npm。

1. 用 [预处理后的示例数据](data/preprocess_data/) 构建 BM25 索引，按 [检索服务指南](doc/retrieval.md) 启动检索服务。默认端口为 `5001`。
2. 准备模型 API 地址、模型名和服务所需的密钥，按 [RAG 服务指南](doc/rag-and-chat.md) 启动问答服务。默认端口为 `5002`。需要在本地运行模型时，参见[大模型服务部署](doc/model-deployment.md)。
3. 从仓库根目录启动前端。

   ```sh
   cd chat
   npm install
   npm run serve
   ```

   打开 `http://127.0.0.1:5003`。如果使用仓库自带的政策样例，可以先问“国家对地方政府性债务有哪些管理要求？”，再追问“预算管理部分再详细一些”。

## 仓库结构

| 目录 | 职责 |
| --- | --- |
| [`data/`](data/) | 原始示例文档与预处理后的 JSON 片段 |
| [`convert/`](convert/) | PDF、Word 转换和文档切分脚本 |
| [`retrieval/`](retrieval/) | BM25、BGE、OpenAI Embedding 索引构建与检索 API |
| [`rag/`](rag/) | 问题重写、检索调用、相关性判断和答案生成 |
| [`llm/`](llm/) | 可选的本地模型推理服务 |
| [`chat/`](chat/) | Vue 多轮问答页面 |

## 文档索引

| 想做什么 | 阅读入口 |
| --- | --- |
| 准备自己的知识库，了解 PDF 解析、Word 转换与 JSON 切片 | [示例环境与数据预处理](doc/data-preparation.md) |
| 构建或增量更新索引，切换检索算法，测试检索接口 | [索引构建与检索服务](doc/retrieval.md) |
| 部署本地推理服务，配置 vLLM 或 Nginx | [大模型服务部署](doc/model-deployment.md) |
| 配置问答 API，接入前端，了解多轮逻辑和评测方法 | [RAG 服务与 Web 界面](doc/rag-and-chat.md) |

## 界面演示

左侧可以切换会话，右侧可以提问、追问和查看回答，回答末尾附有参考依据。

![rag-omni 问答界面，展示会话列表、用户提问和基于文档的回答](doc/assets/将RAG服务接入场景页面.png)
