"""Local real MCP transport verification; no network by default."""
import argparse
import json
from pathlib import Path

from scholaragent.academic_mcp import MCPAcademic
from scholaragent.research import Ledger, Limits


def main(argv=None):
    parser = argparse.ArgumentParser(description='Discover Academic MCP tools; optional fixture-only call')
    parser.add_argument('--fixture', type=Path)
    parser.add_argument('--query', default='synthetic')
    args = parser.parse_args(argv)
    ledger = Ledger(Limits(seconds=60.0, tool_calls=1))
    with MCPAcademic(ledger, [], fixture=args.fixture) as api:
        result = api.call('search_papers', {'query': args.query}) if args.fixture else None
        print(json.dumps({'kind': 'real_mcp_stdio_fixture' if args.fixture else 'real_mcp_stdio_discovery',
                          'tools': [t['name'] for t in api.discovered_tools],
                          'result_count': len(result) if result is not None else None,
                          'transport': api.transport_events, 'resources': ledger.snapshot()}, ensure_ascii=False))


if __name__ == '__main__':
    main()
