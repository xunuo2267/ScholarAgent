# 从一次被拒绝的引用看执行链路

[首页](../README.md) · [复现实验](REPRODUCE.md) · [真实运行记录](../workflow/evidence/showcase_qwen_budget_20261213.json)

一篇论文的元数据能回答“检索到了哪个版本”。要回答“论文原文说了什么”，还需要绑定文件、定位片段，并验证提交的引文在该位置出现。系统按这几个步骤保留不同的证据。

## 执行路径

```mermaid
flowchart TD
    Q[用户问题] --> P[严格校验 PlanDraft]
    P --> H{人工确认}
    H -->|调整| P
    H -->|拒绝| X[停止]
    H -->|通过| R[按顺序执行子任务]
    R --> A[LangGraph ReAct]
    A --> D[工具注册与参数校验]
    D --> M[MCP Client 与 stdio Server]
    M --> C[OpenAlex 检索与候选选择]
    M --> V[Crossref DOI 核对]
    C --> S[共享论文和核对状态]
    V --> S
    S --> R
    R -->|元数据阶段结束| B[核对题名和 PDF 指纹]
    B --> I[按页切分和本地向量索引]
    I --> E[证据阶段 ReAct]
    E --> K[按需加载并执行 Skills]
    K --> E
    E --> T{校验提交的引文}
    T -->|可回查| F[保存报告]
    T -->|拒绝并反馈| E
    L[共享资源记录] -.-> P
    L -.-> A
    L -.-> E
```

| 约束 | 如何执行 | 从哪里读代码 |
| --- | --- | --- |
| 计划格式与任务边界 | Pydantic 拒绝多余字段。按任务类型限制工具，空选中集跳过核对 | [research.py](../scholaragent/research.py) |
| 外部请求 | 注册器和 Dispatcher 校验工具参数。MCP 使用独立进程，按调用传递额度，记录工具顺序和 HTTP 尝试 | [tools.py](../scholaragent/tools.py) · [academic_mcp.py](../scholaragent/academic_mcp.py) |
| 版本与来源 | 规范化 DOI，保留原始来源标识。Crossref 的响应 DOI 与请求不一致时拒绝合并 | [academic.py](../scholaragent/academic.py) |
| 本地索引 | 逐页切分和保留偏移，限制输入长度。CPU 推理、掩码平均池化、L2 归一化和精确 Top-K | [rag.py](../scholaragent/rag.py) |
| 两项技能 | `literature-review` 整理选中文献与核对缺口。`technical-comparison` 按比较维度、按文献检索原文，记录加载与执行事件 | [skills.py](../scholaragent/skills.py) · [技能定义](../scholaragent/skill_specs) |
| 接收简报 | 只有本次取回的片段可引用。检查原文、片段归属、两份文献覆盖及技能就绪状态 | [showcase.py](../scholaragent/showcase.py) |

公开重放使用[固定流程](../examples/showcase_public.py)调用相同的学术工具、索引和技能。它以预设的短语模式标记检索到的句子，未命中时报告缺口。在线入口才由模型规划、选择工具和提交简报。

## 一次真实运行

2026 年 12 月 13 日，Qwen-Flash 规划并执行了两个检索任务和两个 DOI 核对任务。总计 18 次模型请求、14 次工具动作、4 次外部 HTTP 尝试。两篇文本 PDF 共 59 页、484 个片段，比较矩阵返回 12 个结果，去重后 7 个片段。

| 阶段 | 模型调用 | Token |
| --- | ---: | ---: |
| 规划 | 1 | 1,005 |
| ReAct 检索与选择 | 5 | 8,014 |
| Plan-and-Solve 检索与选择 | 3 | 5,616 |
| ReAct 核对 | 2 | 2,786 |
| Plan-and-Solve 核对 | 2 | 3,718 |
| 技能与报告提交 | 5 | 23,297 |
| 合计 | 18 | 44,436 |

第 17 次调用提交的引文未在指定片段逐字命中，程序返回 `quote_not_found_in_cited_chunk`。当时累计 37,659 Token，低于 40,000 的阈值。第 18 次调用又使用 6,777 Token，旧逻辑在收到实际用量后停止，报告字段为空。

当前实现向模型提供片段编号和可选的引文编号，由程序从索引回读原文。证据阶段去除重复片段，在发出请求前估算输入并预留最大输出。成功提交立即停止。估算仍可能偏离实际用量。见[预算与提交测试](../tests/test_agent_showcase.py)和[记录一致性测试](../tests/test_showcase_run.py)。

**验证边界**　修正后的自动提交经过离线回归，尚未用真实模型复验。[五处引文的简报](SHOWCASE_QWEN_BRIEF.md)根据同次检索结果离线撰写，单独核对，原始状态仍为 `token_budget / partial`。脱敏记录中的源提交和运行指纹用于标识原开发环境，公开仓库从独立快照开始，未附带私有历史和原始数据库。
