# ReAct 和 Plan-and-Solve 如何安排推理与执行？

**ReAct 在推理与行动之间交替，根据新信息调整后续动作。Plan-and-Solve 先拆解问题，再依计划求解。** 两者都涉及计划，区别在于所选原文分别强调执行中的反馈和执行前的分解。

本简报离线整理自 2026 年 12 月 13 日的真实 Qwen 运行 `a8db919811894b3d8a12164f3d42083e`。原运行因超过 Token 预算而停止，模型提交没有通过引用检查。以下文字为依据同一运行已检索片段重新撰写的对照，五处引文通过程序逐字校验与 PDF 原页回查。

## 机制对照

| 问题 | ReAct | Plan-and-Solve Prompting |
|---|---|---|
| 推理如何参与执行 | 推理与动作交错进行（R1） | 先形成子任务，再按计划执行（P2） |
| 计划起什么作用 | 行动计划可在推理中创建、维护和调整（R2） | 显式分解用于应对推理步骤遗漏（P1、P2） |
| 外部信息如何进入流程 | 动作可从外部来源获取信息（R3） | 本次命中的基础方法描述没有给出同类交互机制，无法推断其排斥外部工具 |

## 原文依据

### 1. ReAct

ReAct 把推理与任务动作交错安排。行动计划可以在执行中调整，动作从外部来源取得的信息又能用于后续推理。

**R1** · [物理第 2 页](https://arxiv.org/pdf/2210.03629#page=2) · E2 · 页内字符 `[5416, 5490)`

> reasoning traces and actions pertaining to a task in an
> interleaved manner

**R2** · [物理第 2 页](https://arxiv.org/pdf/2210.03629#page=2) · E2 · 页内字符 `[5547, 5603)`

> create, maintain, and
> adjust high-level plans for acting

**R3** · [物理第 1 页](https://arxiv.org/pdf/2210.03629#page=1) · E5 · 页内字符 `[963, 1053)`

> actions allow it to interface with and gather additional information
> from external sources

### 2. Plan-and-Solve Prompting

Plan-and-Solve Prompting 先要求模型拟定计划，把整个问题拆分为较小的子任务，再按计划依次求解。原文把这一设计与减少推理步骤遗漏联系起来。

**P1** · [物理第 2 页](https://aclanthology.org/2023.acl-long.147.pdf#page=2) · E3 · 页内字符 `[868, 934)`

> missing reasoning steps, we propose Plan-and-
> Solve (PS) Prompting

**P2** · [物理第 2 页](https://aclanthology.org/2023.acl-long.147.pdf#page=2) · E3 · 页内字符 `[969, 1100)`

> first, devising a plan to divide the entire task
> into smaller subtasks, and then carrying out the sub-
> tasks according to the plan.

字符区间以 pypdf 6.21.4 提取的独立页文本为准，起点从 0 计，右端不含。保留原始换行与断词。E2、E3、E5 对应本次运行中的实际片段，完整 chunk ID、文件 SHA-256、验证结果与引用映射见[脱敏证据](../workflow/evidence/showcase_qwen_budget_20261213.json)。

## 来源与缺口

- Shunyu Yao 等，[ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)，arXiv 版本。[OpenAlex W4304195432](https://openalex.org/W4304195432) 匹配 DOI `10.48550/arxiv.2210.03629`。本次 Crossref 查询返回 404，保留 `not_found`。
- Lei Wang 等，[Plan-and-Solve Prompting: Improving Zero-Shot Chain-of-Thought Reasoning by Large Language Models](https://aclanthology.org/2023.acl-long.147/)，ACL 2023。[OpenAlex W4385570088](https://openalex.org/W4385570088) 与 Crossref 返回同一 [DOI](https://doi.org/10.18653/v1/2023.acl-long.147)。

这些片段可以比较两种方法的机制。它们没有给出可直接对照的同一实验条件，不能用于判断性能优劣。程序核查了引用范围、原文和位置，未自动判定语义支持。原始结果仍为 `token_budget / partial`，`pipeline_completed=false`。
