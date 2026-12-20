"""Exactly one upload per scoped URL, with sanitized error diagnostics."""
import argparse
import base64
import json
import re
from pathlib import Path
import requests

p = argparse.ArgumentParser()
p.add_argument('--spec-b64', required=True)
p.add_argument('--file', required=True)
a = p.parse_args()
spec = json.loads(base64.b64decode(a.spec_b64))
path = Path(a.file)
assert path.is_file() and path.stat().st_size < 5_000_000
assert spec.get('upload_method', 'POST').upper() == 'POST'
with path.open('rb') as f:
    response = requests.post(spec['upload_url'], headers=spec['upload_headers'],
                             files={spec.get('upload_form_field', 'file'): (spec['filename'], f, spec['content_type'])}, timeout=60)
if not response.ok:
    try:
        error = response.json()
    except ValueError:
        error = {}
    message = str(error.get('message', ''))
    for value in spec['upload_headers'].values():
        message = message.replace(value, '[redacted]')
    message = re.sub(r'https?://\S+', '[redacted-url]', message)
    message = re.sub(r'[A-Za-z0-9_-]{40,}', '[redacted-token]', message)
    print(json.dumps({'HTTP_status': response.status_code, 'code': error.get('code'), 'message': message[:400]}))
    raise SystemExit(1)
result = response.json()
print(json.dumps({'file_upload_id': result.get('file_upload_id', spec.get('file_upload_id')),
                  'filename': spec['filename'], 'markdown_source': result.get('markdown_source'),
                  'suggested_markdown': result.get('suggested_markdown'), 'status': result.get('status')}))
