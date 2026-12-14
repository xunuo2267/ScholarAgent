"""Offline synthetic feedback demo."""
import json
from scholaragent.model import StrictModel, Message, ModelResponse, ToolCall, Usage
from scholaragent.tools import ToolRegistry, ToolSpec

class Query(StrictModel):
    query: str

def demo_registry(found=False):
    registry = ToolRegistry()
    registry.register(ToolSpec('lookup_doi', 'Synthetic DOI lookup', Query,
        lambda args: {'found': found, 'title': 'Synthetic example'}))
    registry.register(ToolSpec('search_title', 'Synthetic title search', Query,
        lambda args: {'found': True, 'title': args.query, 'synthetic': True}))
    return registry

class DemoModel:
    def generate(self, messages, tools=None):
        last = messages[-1]
        if last.role != 'tool':
            message = Message(role='assistant', tool_calls=[ToolCall(id='doi-1', name='lookup_doi', arguments={'query': 'synthetic-doi'})])
        else:
            result = json.loads(last.content).get('result', {})
            if not result.get('found'):
                message = Message(role='assistant', tool_calls=[ToolCall(id='title-1', name='search_title', arguments={'query': result.get('title', 'Synthetic example')})])
            else:
                message = Message(role='assistant', content='Synthetic result found; not a real paper.')
        return ModelResponse(message=message, usage=Usage(prompt_tokens=8, completion_tokens=2, total_tokens=10), latency_ms=0)
