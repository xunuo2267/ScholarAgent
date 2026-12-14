"""Operator-run real showcase. No requests without explicit execution and PDF sharing flags."""
from scholaragent.showcase_cli import main

if __name__ == '__main__':
    import json
    try:
        status = main()
    except Exception as exc:
        print(json.dumps({'status': 'initialization_failed', 'exception_type': type(exc).__name__}))
        status = 2
    raise SystemExit(status)
