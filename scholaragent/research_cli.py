"""Explicit opt-in P3 live validation CLI."""
import argparse
import json
from scholaragent.academic import Academic
from scholaragent.qwen import QwenAdapter, QwenConfig
from scholaragent.research import Research, ResearchState, Limits, Ledger, render_results


def acceptance_record(state, ledger):
    """Operational evidence: fingerprints/DOI, no prompts or raw responses."""
    return {'status': state.status, 'outcome': state.outcome, 'stop_reason': state.stop_reason,
        'research_goal_assessment': 'not_independently_assessed',
        'answered_means': 'model_answer_received_only',
        'planner_diagnostics': [event for event in state.events if event.get('event') == 'planner_failure'],
        'model_records': state.model_records, 'tasks': [
        {'number': index, 'status': task.status, 'tool_trace': task.tool_trace,
         'model_answer_received': task.status == 'answered',
         'kind': task.kind, 'academic_trace': task.academic_trace,
         'model_records': task.model_records,
         'usage_history': task.usage_history, 'stop_reason': task.stop_reason,
         'paper_count': task.paper_count}
        for index, task in enumerate(state.plan.tasks, 1)] if state.plan else [],
        'resources': ledger.snapshot()}


def confirm(engine, state, automatic=False, read=input, show=print):
    while state.status == 'awaiting_confirmation':
        show(state.plan.model_dump_json(indent=2))
        answer = 'yes' if automatic else read('确认 yes / 拒绝 no / 输入调整要求: ').strip()
        if answer.lower() == 'yes':
            return True
        if answer.lower() in ('no', ''):
            engine.finish(state, 'rejected')
            return False
        engine.plan(state, answer)
    return False


def main(argv=None):
    parser = argparse.ArgumentParser(description='P3 metadata research; live requests require explicit opt-in')
    parser.add_argument('task')
    parser.add_argument('--execute', action='store_true', help='Authorize live Qwen and academic requests for this invocation')
    parser.add_argument('--auto', action='store_true')
    parser.add_argument('--model-calls', type=int, default=12)
    parser.add_argument('--tool-calls', type=int, default=12)
    parser.add_argument('--seconds', type=float, default=180)
    parser.add_argument('--tokens', type=int, default=16000)
    parser.add_argument('--cost', type=float, required=True, help='Authorized CNY upper bound')
    parser.add_argument('--model-reserve', type=float, required=True, help='Conservative CNY upper bound per model attempt, including maximum input/output')
    parser.add_argument('--tool-reserve', type=float, required=True, help='Conservative CNY upper bound per academic attempt, including FX')
    args = parser.parse_args(argv)
    limits = Limits(model_calls=args.model_calls, tool_calls=args.tool_calls, seconds=args.seconds,
                    tokens=args.tokens, cost=args.cost, model_reserve=args.model_reserve, tool_reserve=args.tool_reserve)
    if not args.execute:
        print('NOT_RUN: pass --execute only after authorizing live requests and validating price reservations.')
        return 2
    ledger, papers = Ledger(limits), []
    config = QwenConfig.from_env().model_copy(update={
        'model': 'qwen-flash',
        'base_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
        'max_output_tokens': 1024,
    })
    adapter = QwenAdapter(config)
    academic = Academic(ledger, papers, env={})
    engine = Research(adapter, academic.registry(), ledger, papers, lambda e: print('执行', e), academic=academic)
    state = ResearchState(request=args.task)
    try:
        engine.plan(state)
        if confirm(engine, state, args.auto):
            engine.execute(state, approved=True)
    except (KeyboardInterrupt, EOFError):
        engine.finish(state, 'cancelled')
    finally:
        academic.client.close()
        adapter.client.close()
    print('初步元数据研究；未读取全文，不能据此确认论文实验结论。')
    if state.stop_reason == 'model_length':
        print('模型输出被截断，以下文本（如有）不构成完整回答。')
    print(state.result)
    print(render_results(state))
    print(json.dumps({'acceptance_record': acceptance_record(state, ledger)},
                     ensure_ascii=False, indent=2))
    return 0 if state.status == 'completed' else 2
