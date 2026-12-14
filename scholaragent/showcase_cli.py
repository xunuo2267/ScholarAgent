"""Manual-confirmation showcase: live APIs remain explicit operator actions."""
import argparse
from pathlib import Path

from scholaragent.academic_mcp import MCPAcademic
from scholaragent.qwen import QwenAdapter, QwenConfig
from scholaragent.rag import LocalEmbedder, PDFIndex
from scholaragent.research import Ledger, Limits, Research, ResearchState
from scholaragent.research_cli import acceptance_record, confirm
from scholaragent.showcase import ROOT, bind_selected_pdfs, demo_manifest, evidence_stage, save_run
from scholaragent.showcase_budget import reserve_project_budget


DEFAULT_TASK = ('检索 ReAct 与 Plan-and-Solve Prompting 各一篇原始代表论文，共两篇。'
                '选择并核对元数据，基于论文原文比较推理、计划与执行方式，说明证据缺口并给出可定位来源。')


def metadata_request(task, manifest, by_doi):
    targets = '\n'.join(f"{p['title']} ({p['version']}) https://doi.org/{p['doi']}" for p in manifest['papers'])
    method = '完整 DOI URL（含 https://doi.org/ 前缀）' if by_doi else '完整英文题名'
    return (task + '\n本阶段只做元数据检索、选择和核对。程序直接展示已选元数据和缺口，无需生成小结。后续另做 PDF 分析。'
            f'用 search_papers 分别按{method}查询下列目标，每次 limit=3。'
            '用 select_papers 只选题名和 DOI 都与目标一致的候选。'
            '另设 verify 任务，对每个已选 DOI 用 lookup_doi 核对一次。'
            '已选中或已核对的条目不要重复操作。遇到请求失败或查无记录时报告缺口，不反复重试。目标版本如下。\n' + targets)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', default=DEFAULT_TASK)
    parser.add_argument('--model-dir', type=Path, required=True, help='Existing local MiniLM ONNX directory')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--allow-cloud-pdf', action='store_true', help='Allow sending retrieved public PDF excerpts to Qwen')
    parser.add_argument('--auto', action='store_true', help='Default is human plan confirmation')
    parser.add_argument('--by-doi', action='store_true', help='Ask for OpenAlex DOI URL lookups instead of title searches')
    parser.add_argument('--cost', type=float, default=1.20)
    parser.add_argument('--prior-spend-cny', type=float, help='Conservative prior API spend outside this showcase ledger')
    parser.add_argument('--model-calls', type=int, default=24)
    parser.add_argument('--tool-calls', type=int, default=32)
    parser.add_argument('--tokens', type=int, default=40000)
    parser.add_argument('--seconds', type=float, default=420)
    args = parser.parse_args(argv)
    if not args.execute:
        print('NOT_RUN: --execute and --allow-cloud-pdf required. No model or academic requests made.')
        return 2
    if not args.allow_cloud_pdf or args.prior_spend_cny is None:
        parser.error('live run requires --allow-cloud-pdf and --prior-spend-cny')
    manifest = demo_manifest()
    limits = Limits(model_calls=args.model_calls, tool_calls=args.tool_calls, tokens=args.tokens,
                    seconds=args.seconds, cost=args.cost, model_reserve=.02, tool_reserve=.02)
    config = QwenConfig.from_env().model_copy(update={'model': 'qwen-flash',
        'base_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1', 'max_output_tokens': 1024})
    embedder = LocalEmbedder(args.model_dir)
    reservation = reserve_project_budget(ROOT / 'data/showcase_budget.sqlite', args.cost, args.prior_spend_cny)
    folder = ROOT / 'data/runs' / reservation['run_id']
    folder.mkdir(parents=True)
    ledger, papers = Ledger(limits), []
    state = ResearchState(request=metadata_request(args.task, manifest, args.by_doi))
    result = {'status': 'not_started', 'report': {}}
    academic = adapter = index = None
    documents, gaps = [], []
    try:
        index = PDFIndex(folder / 'index.sqlite', embedder)
        adapter = QwenAdapter(config)
        with MCPAcademic(ledger, papers, allow_network=True) as academic:
            engine = Research(adapter, academic.registry(), ledger, papers, academic=academic,
                              progress=lambda event: print('执行', event))
            engine.plan(state)
            if confirm(engine, state, args.auto):
                engine.execute(state, approved=True, structured_summary=True)
        metadata_record = acceptance_record(state, ledger)
        result['status'] = state.status
        if state.status == 'completed':
            metadata_record['summary_source'] = 'selected_paper_fields'
            # Only the normal metadata transition can clear a phase stop. All counters persist.
            ledger.reason = ''
            ledger.check()
            documents, gaps = bind_selected_pdfs(papers, manifest, index, ROOT)
            ledger.check()
            selected = [p for p in papers if p['selected']]
            if len(documents) != len(manifest['papers']) or len(selected) != len(documents):
                ledger.reason = result['status'] = 'insufficient_pdf_selection'
            elif any(p['verification']['status'] not in ('verified', 'not_found') for p in selected):
                ledger.reason = result['status'] = 'incomplete_metadata_check'
            else:
                result = evidence_stage(adapter, ledger, papers, index, documents, args.task)
        result['metadata_record'] = metadata_record
    except (KeyboardInterrupt, EOFError):
        ledger.reason = result['status'] = 'cancelled'
    except Exception as exc:
        result.update(status=ledger.reason or 'showcase_error', exception_type=type(exc).__name__)
        ledger.reason = result['status']
    finally:
        if index:
            index.close()
        if adapter:
            adapter.client.close()
    result.setdefault('metadata_record', acceptance_record(state, ledger))
    result.update(mode='live_requested', model=config.model, requested_by_doi=args.by_doi, started_utc=reservation['utc'],
                  project_budget_reservation=reservation, plan=state.plan.model_dump(exclude={'tasks': {'__all__': {'result'}}})
                  if state.plan else None)
    return save_run(folder, result, ledger, academic, papers, documents, gaps)


if __name__ == '__main__':
    raise SystemExit(main())
