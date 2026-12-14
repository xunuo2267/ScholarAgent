"""Local Planner failure evidence; never serialize SDK exceptions or requests."""
import json
from pathlib import Path
import re
from uuid import uuid4

from pydantic import SecretStr, ValidationError


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def credential_redactor(adapter):
    # Only consult the already configured key, never dump config or read environments.
    key = getattr(getattr(adapter, 'config', None), 'api_key', None)
    secret = key.get_secret_value() if isinstance(key, SecretStr) else None

    def redact(text):
        if secret:
            text = text.replace(secret, '[REDACTED]')
        text = re.sub(r'\b(?:sk-[\w-]{16,}|gh[pousr]_[\w]{20,}|AKIA[A-Z0-9]{16})\b',
                      '[REDACTED]', text)
        assignment = (r'\b(?:[\w]*api[_-]?key|access[_-]?token|client[_-]?secret|'
                      r'secret[_-]?key|password|authorization)["\']?\s*[:=]\s*')
        text = re.sub('(?i)(' + assignment + r')(' +
                      r'"(?:\\.|[^"\\])*(?:"|\\?\Z)|\'(?:\\.|[^\'\\])*(?:\'|\\?\Z)' + ')',
                      r'\1"[REDACTED]"', text)
        text = re.sub(r'(?i)\b(?:Bearer|Basic)\s+[^\s"\'<>]+', '[REDACTED_AUTH]', text)
        text = re.sub('(?i)(' + assignment + r')[^\s"\',;}]+', r'\1[REDACTED]', text)
        text = re.sub(r'(https?://)[^\s/:]+:[^\s/@]+@', r'\1[REDACTED]@', text)
        text = re.sub(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----.*?'
                      r'(?:-----END (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|\Z)',
                      '[REDACTED_PRIVATE_KEY]', text, flags=re.S)
        return text

    return redact


def record_failure(directory, *, adapter, response, stage, reason, exception=None):
    """Return a shareable summary; keep only sanitized answer text in a local file."""
    redact = credential_redactor(adapter)
    errors = []
    if stage == 'schema_validation' and isinstance(exception, ValidationError):
        for error in exception.errors(include_input=False, include_context=False, include_url=False):
            errors.append({'loc': [redact(part)[:160] if isinstance(part, str) else part
                                   for part in error['loc']],
                           'type': error['type'], 'msg': redact(error['msg'])[:400]})
        if any(error['type'] == 'json_invalid' for error in errors):
            stage = 'json_parse'
    summary = {'json_parse': 'invalid_json', 'schema_validation': 'schema_validation_failed',
               'response_check': 'invalid_plan_response', 'prefilled_check': 'prefilled_plan'}.get(stage, reason)
    if exception is None:
        summary = reason
    message = response.message if response else None
    body = message.content if message else None
    safe_body = redact(body) if isinstance(body, str) else None
    metadata = {
        'has_message': message is not None,
        'has_tool_calls': bool(message and message.tool_calls),
        'finish_reason': redact(response.finish_reason) if response and response.finish_reason else None,
        'usage': response.usage.model_dump() if response and response.usage else None,
        'adapter_error': response.error.model_dump() if response and response.error else None,
    }
    if metadata['adapter_error']:
        metadata['adapter_error'] = {key: redact(value) for key, value in metadata['adapter_error'].items()}
    event = {'event': 'planner_failure', 'stage': stage,
             'exception_type': type(exception).__name__ if exception else None,
             'summary': summary, 'stop_reason': reason,
             'errors': errors[:3], 'error_count': len(errors),
             'record_path': None, 'record_error': None}
    if stage == 'response_check':
        event['response_issues'] = [name for name, present in (
            ('adapter_error', bool(response and response.error)),
            ('missing_message', message is None), ('unexpected_tool_calls', metadata['has_tool_calls'])) if present]
    try:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (uuid4().hex + '.json')
        # Production uses a project-relative location; injected test paths stay private.
        event['record_path'] = (path.relative_to(PROJECT_ROOT).as_posix()
                                if path.is_relative_to(PROJECT_ROOT) else path.name)
        record = {'diagnostic': event, 'body': safe_body,
                  'body_redacted': safe_body != body,
                  'replay_exact': isinstance(body, str) and safe_body == body,
                  'response_metadata': metadata, 'validation_errors': errors}
        with path.open('x', encoding='utf-8') as stream:
            json.dump(record, stream, ensure_ascii=True, indent=2)
    except OSError as exc:
        event['record_path'] = None
        event['record_error'] = {'exception_type': type(exc).__name__, 'summary': 'planner_record_write_failed'}
    return event
