"""Small API-mode check for explicitly selected models; no dataset evaluation."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import sys
import urllib.error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.openrouter_common import append_jsonl, extract_content, http_json, load_dotenv, utc_now, write_json
import os

OUT = ROOT / 'results/cognitive_traps_frontier_OFF_preflight_20261107'
CATALOG = ROOT / '_workspace/cognitive_traps_frontier_models_20261107/openrouter_catalog.json'
ALLOWED = {'openai/gpt-6.1-terra', 'openai/gpt-6-luna', 'deepseek/deepseek-v4-pro-0813'}
PROBES = [('ready', 'Reply with exactly READY.', 'READY'),
          ('arithmetic', 'What is 12 + 17? Give only the number.', '29')]
REQUEST = {'reasoning': {'enabled': False, 'effort': 'none'}, 'max_tokens': 64,
           'provider': {'require_parameters': True, 'allow_fallbacks': False}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', action='append', required=True, choices=sorted(ALLOWED))
    args = parser.parse_args(); models = list(dict.fromkeys(args.model))
    catalog = json.loads(CATALOG.read_text(encoding='utf-8'))
    metadata = {m: next(x for x in catalog['data'] if x['id'] == m) for m in models}
    for m in metadata.values():
        assert m['reasoning']['mandatory'] is False and 'none' in m['reasoning']['supported_efforts']
    OUT.mkdir(parents=True, exist_ok=True)
    old = [json.loads(s) for s in (OUT / 'results.jsonl').read_text().splitlines()] if (OUT / 'results.jsonl').exists() else []
    seen = {r['key'] for r in old}
    # The explicit6call bound allows all3 requested targets after name resolution.
    assert len(old) + sum(m + '|' + p[0] not in seen for m in models for p in PROBES) <= 6
    load_dotenv(ROOT / '.env'); key = os.environ.get('OPENROUTER_API_KEY', '').strip(); assert key
    def check_model(model):
        for name, prompt, expected in PROBES:
            identity = model + '|' + name
            if identity in seen:
                continue
            payload = {'model': model, 'messages': [{'role': 'user', 'content': prompt}], **REQUEST}
            # Conservative reservation for this short fixed prompt; no dynamic budget growth.
            price = metadata[model]['pricing']
            assert 2048 * float(price['prompt']) + 64 * float(price['completion']) < .10
            row = {'key': identity, 'model': model, 'probe': name, 'utc': utc_now(), 'payload': payload}
            try:
                response = http_json('https://openrouter.ai/api/v1/chat/completions', method='POST',
                    headers={'Authorization': 'Bearer ' + key, 'X-Title': 'CT-OR OFF API preflight'}, payload=payload, timeout=60)
                append_jsonl(OUT / 'raw_api_responses.jsonl', {'key': identity, 'response': response})
                choice = response['choices'][0]; message = choice['message']; text = extract_content(message)
                usage = response.get('usage') or {}; details = usage.get('completion_tokens_details') or {}
                tokens = details.get('reasoning_tokens', usage.get('reasoning_tokens'))
                trace = any(message.get(k) for k in ('reasoning', 'reasoning_content', 'reasoning_details'))
                visible_tags = bool(re.search(r'</?(?:think|thinking|analysis)\b', text, re.I))
                passed = tokens == 0 and not trace and not visible_tags and text.strip().rstrip('.') == expected and choice.get('finish_reason') != 'length'
                row.update(status='PASS' if passed else 'unverified_or_failed', content=text,
                           reported_reasoning_tokens=tokens, reasoning_field_present=trace, visible_thinking_tags=visible_tags,
                           finish_reason=choice.get('finish_reason'), provider=response.get('provider'),
                           response_model=response.get('model'), generation_id=response.get('id'), usage=usage)
            except urllib.error.HTTPError as exc:
                row.update(status='http_error', http_status=exc.code)
            except Exception as exc:
                row.update(status='transport_or_adapter_error', error_type=type(exc).__name__)
            append_jsonl(OUT / 'results.jsonl', row)
            if row['status'] != 'PASS':
                break
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(check_model, models))
    rows = [json.loads(s) for s in (OUT / 'results.jsonl').read_text().splitlines()]
    summary = {'scope': 'API OFF mode preflight only; not CT-OR accuracy or TSP testing',
               'client_date': '2026-11-07', 'catalog_sha256': hashlib.sha256(CATALOG.read_bytes()).hexdigest(),
               'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'request': REQUEST, 'models': [], 'API_calls': len(rows),
               'interpretation': 'Explicit OFF request plus returned usage0/no trace; not a proof of absence of all internal computation'}
    for model in sorted({r['model'] for r in rows}):
        rr = [r for r in rows if r['model'] == model]
        summary['models'].append({'model': model, 'status': 'PASS' if len(rr) == 2 and all(r['status'] == 'PASS' for r in rr) else 'not_verified',
                                  'probes': len(rr), 'all_reported_reasoning_tokens_zero': all(r.get('reported_reasoning_tokens') == 0 for r in rr)})
    write_json(OUT / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
