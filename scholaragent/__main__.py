"""Offline P2 demonstration CLI."""
import argparse
import json
from scholaragent.demo import DemoModel, demo_registry
from scholaragent.model import Message
from scholaragent.react import Budget, run

def main():
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == 'research':
        from scholaragent.research_cli import main as research_main
        return research_main(sys.argv[2:])
    parser = argparse.ArgumentParser(description='P2 offline synthetic ReAct demo')
    parser.add_argument('--model-calls', type=int, default=8)
    parser.add_argument('--tool-calls', type=int, default=12)
    parser.add_argument('--tokens', type=int, default=8000)
    args = parser.parse_args()
    try:
        budget = Budget(model_calls=args.model_calls, tool_calls=args.tool_calls, tokens=args.tokens)
    except ValueError:
        parser.error('budgets must be nonnegative integers')
    state = run(DemoModel(), demo_registry(), [Message(role='user', content='Find the synthetic paper')], budget)
    print(json.dumps({'mode': 'offline_mock', 'status': state['status'], 'model_calls': state['model_calls'], 'tool_calls': state['tool_calls'], 'tokens': state['tokens'], 'trace': state['trace'], 'messages': [m.model_dump() for m in state['messages']]}, ensure_ascii=False, indent=2))
    return 0 if state['status'] == 'answered' else 2

if __name__ == '__main__':
    raise SystemExit(main())
