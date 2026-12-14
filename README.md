# ScholarAgent

**从研究问题到可回查的论文原文。** 一个基于 LangGraph 的学术研究命令行工具，支持人工确认计划、跨来源核对 DOI、本地 PDF 向量检索，以及按页码和字符区间检查引文。

[阅读示例简报](docs/SHOWCASE_QWEN_BRIEF.md) · [复现完整演示](docs/REPRODUCE.md) · [架构与运行复盘](docs/ARCHITECTURE.md) · [脱敏运行记录](workflow/evidence/showcase_qwen_budget_20261213.json)

## 一次比较，两条可核对的结论

**ReAct 与 Plan-and-Solve Prompting 如何安排推理和执行？**

| 论文 | 从原文提炼的方法 | 跳转到论文 | 定位信息 |
| --- | --- | --- | --- |
| ReAct | 推理与行动交替，行动带来的信息可用于调整计划 | [PDF 第 2 页](https://arxiv.org/pdf/2210.03629#page=2) | E2 · `[5416, 5490)`、`[5547, 5603)` |
| Plan-and-Solve | 先将问题分解成子任务，再按计划逐个求解 | [PDF 第 2 页](https://aclanthology.org/2023.acl-long.147.pdf#page=2) | E3 · `[969, 1100)` |

这份[简报](docs/SHOWCASE_QWEN_BRIEF.md)依据一次真实运行取回的片段离线整理，包含 5 处逐字核对的引用。原始 Qwen-Flash 运行在引用校验拒绝一次提交后触发 Token 预算，保留为 `partial`。程序检查引文和位置，论点是否成立仍需读者判断。

## 快速开始

需要 Python 3.11、[uv](https://docs.astral.sh/uv/) 和本机子进程通信权限。首次同步依赖需要网络。下列示例可在 Windows PowerShell 或常见 Unix Shell 中从仓库根目录运行，无需 API Key、论文 PDF 或模型权重。

```sh
git clone https://github.com/xunuo2267/ScholarAgent.git
cd ScholarAgent
uv sync --locked --python 3.11
uv run --no-sync python -X utf8 -m examples.mcp_smoke --fixture workflow/evidence/showcase_public_metadata.json --query https://doi.org/10.48550/arxiv.2210.03629
```

这条命令启动本地 MCP Server，发现工具并调用 `search_papers`。学术 HTTP 层读取[公开元数据快照](workflow/evidence/showcase_public_metadata.json)。预期输出的关键字段如下。

```json
{
  "kind": "real_mcp_stdio_fixture",
  "tools": ["search_papers", "select_papers", "lookup_doi"],
  "result_count": 1
}
```

还可以用模拟模型观察 LangGraph 的工具循环，并运行离线测试。

```sh
uv run --no-sync python -X utf8 -m scholaragent
uv run --no-sync python -X utf8 -m unittest discover -s tests -v
```

发布副本在 Windows、Python 3.11 环境下发现 101 项测试，100 项通过，1 项需要原始运行的私有 SQLite 索引，公开克隆会跳过。公开简报和脱敏记录的一致性检查仍会执行。

## 选择运行方式

| 目标 | 入口 | 资源与边界 |
| --- | --- | --- |
| 查看一次完整的本地比较 | [公开数据重放](docs/REPRODUCE.md#公开数据重放) | 两篇 PDF 和本地 ONNX 权重，固定编排，真实 MCP、向量检索和两项 Skills，零外部请求 |
| 针对原文提问 | [本地问答](docs/REPRODUCE.md#本地问答) | 按相似度返回原句、上下文和出处，可限定文献 |
| 观察模型自主选择工具 | [在线模式](docs/REPRODUCE.md#在线模式) | Qwen-Flash、OpenAlex、Crossref，人工确认计划，模型调用会产生费用 |

## 设计重点

```mermaid
flowchart LR
    A[研究问题] --> B[规划与人工确认]
    B --> C[LangGraph ReAct]
    C --> D[MCP 学术工具]
    D --> E[选中文献与 DOI 核对]
    E --> F[本地 PDF 检索]
    F --> G[文献整理与方法比较]
    G --> H{引文可定位}
    H -->|是| I[带出处的简报]
    H -->|否| J[拒绝提交并记录缺口]
```

- **计划与执行共享预算**。规划、子任务和证据阶段沿用同一份调用记录。停止时保留已选文献和现有证据。[执行引擎](scholaragent/research.py) · [ReAct 循环](scholaragent/react.py)
- **候选、选中与核对分开记录**。同一运行内复用已核对的 DOI，区分查无记录、请求错误与 DOI 不一致。[学术客户端](scholaragent/academic.py) · [MCP 传输](scholaragent/academic_mcp.py)
- **证据可回查**。pypdf 按页解析，MiniLM 在 CPU 上编码 384 维向量，SQLite 存储片段和向量，NumPy 计算余弦相似度。按需加载的两项 Skills 复用同一批资料。[检索](scholaragent/rag.py) · [Skills](scholaragent/skills.py) · [提交校验](scholaragent/showcase.py)

当前示例聚焦两篇指定版本的原作。开放式检索质量、跨主题泛化与自动语义核验尚未评测。仓库不分发论文全文、模型权重、凭证或原始运行目录。
