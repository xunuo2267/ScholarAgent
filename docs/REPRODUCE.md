# 复现指南

[首页](../README.md) · [架构与运行复盘](ARCHITECTURE.md) · [示例简报](SHOWCASE_QWEN_BRIEF.md)

先按首页同步 Python 3.11 依赖。以下命令从仓库根目录执行。只想体验工具调用时，运行首页的 MCP 示例即可，无需下载以下资源。

## 准备两篇公开论文

下列命令访问 [arXiv](https://arxiv.org/abs/2210.03629) 和 [ACL Anthology](https://aclanthology.org/2023.acl-long.147/)，下载论文到 `data/demo/`。已存在的文件不会被覆盖。

```sh
uv run --no-sync python -X utf8 -m examples.download_demo_papers --execute
```

[版本清单](../workflow/evidence/showcase_pdf_download_20261213.json)记录了两个原始 URL、文件名和 SHA-256。展示程序检查文件指纹并校对论文首页题名。若上游替换版本导致 `demo_pdf_hash_mismatch`，请先核对文件版本，页码与字符区间可能已经变化。

## 准备本地向量模型

从 [sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 固定版本](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42) 获取以下四个文件并保留目录结构。权重文件需要实际二进制内容。程序不会自动下载权重。

```text
models/minilm/
├── config.json
├── sentence_bert_config.json
├── tokenizer.json
└── onnx/
    └── model_quint8_avx2.onnx
```

已安装 Hugging Face CLI 的环境也可以执行以下下载命令。按上游条款获取和使用论文与模型。

```sh
hf download sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 config.json sentence_bert_config.json tokenizer.json onnx/model_quint8_avx2.onnx --revision e8f8c211226b894fcb81acc59f3b34ba3efd5f42 --local-dir models/minilm
```

程序核对 ONNX 文件 SHA-256 为 `98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f`。本地验证使用 x86-64 CPU 和 AVX2 量化权重，其他平台未验证。

## 公开数据重放

```sh
uv run --no-sync python -X utf8 -m examples.showcase_public --model-dir models/minilm
```

公开快照提供学术服务响应。程序启动 MCP 子进程，选中两篇指定版本的论文，核对 DOI，重建向量索引，运行两项 Skills 并生成抽取式简报。每次运行在 `data/runs/<run_id>/` 写入 `report.md`、`run.json` 和 `index.sqlite`。

| 输出字段 | 预期值 | 如何解释 |
| --- | --- | --- |
| `mode` | `offline_public_replay` | 读取存档的学术元数据 |
| `external_http_attempts` | `0` | 资源记录里的 HTTP 计数包含重放槽位 |
| `status` | `extractive_report` | 在检索结果中定位到方法描述 |
| `pipeline_completed` | `true` | 本次固定流程已产出报告 |
| `research_outcome` | `partial` | ReAct 的 arXiv DOI 在这份 Crossref 快照中返回 404，保留缺口 |

Crossref 的 `verified` 仅说明返回 DOI 一致。`not_found` 表示该来源未找到对应记录。快照重放无法证明外部接口当前可用。

## 本地问答

```sh
uv run --no-sync python -X utf8 -m examples.ask_pdf --model-dir models/minilm --manifest workflow/evidence/showcase_pdf_download_20261213.json --question "How do ReAct and Plan-and-Solve use reasoning and planning?"
```

可追加 `--paper react` 或 `--paper plan_and_solve`。输出包含原句、上下文、物理页码和页内字符范围。相似度用于检索排序，不能当作结论置信度。

## 在线模式

仅需更新公开元数据时，显式追加 `--refresh-public --by-doi`。这将匿名请求 OpenAlex 和 Crossref，最多四次 GET，可能遇到限流。新结果写入本次运行目录，仓库快照保持原样。

```sh
uv run --no-sync python -X utf8 -m examples.showcase_public --model-dir models/minilm --refresh-public --by-doi
```

**以下命令会向 Qwen-Flash 发送任务、元数据和检索到的公开论文片段，并产生模型费用。** 先在当前会话安全配置 `DASHSCOPE_API_KEY`，检查服务端价格和账户限额。程序读取进程环境变量，[配置示例](../.env.example)只列出变量名和默认选项。展示入口使用北京服务地址和匿名学术 MCP 服务。

```powershell
$prior = Read-Host '输入本地展示账本之外既往 API 支出的保守上界（元）'
uv run --no-sync python -X utf8 -m examples.showcase_live --model-dir models/minilm --by-doi --execute --allow-cloud-pdf --prior-spend-cny $prior --cost 1.20
```

生成初始计划就会调用模型。检查计划后输入 `yes` 执行、`no` 终止，输入调整意见会重新规划。默认共享 24 次模型、32 次工具动作、40,000 Token 和 420 秒。项目本地账本在 `data/showcase_budget.sqlite` 预留整轮费用上限，中断后保留预留额。账本只覆盖本地登记的请求，费用预留不能替代服务商账单和限额。

运行结果、索引和规划失败日志可能包含输入文本。请将 `data/`、`logs/`、凭证和模型文件留在本机。
