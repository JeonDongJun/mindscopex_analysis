"""Prepare the completed, human-edited report for the authorized Notion page.

This script makes no network calls and carries no authentication material.
The SVG attachment source is supplied later by the connected Notion tool.
"""
from pathlib import Path
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/ct_or_clear_9b_aligned_sae_20261119'


def main():
    summary = json.loads((OUT / 'offline_summary/summary.json').read_text(encoding='utf-8'))
    assert summary['status'] == 'complete', 'Do not publish an unfinished experiment as complete'
    cleanup = json.loads((OUT / 'owned_runtime_cleanup.json').read_text(encoding='utf-8'))
    assert cleanup['owned_assignment_release_verified'] and not cleanup['after_owned_assignment_active']
    report_path = ROOT / 'docs/ct_or_clear_9b_aligned_sae_20261119.md'
    report = report_path.read_text(encoding='utf-8')
    title, body = report.split('\n', 1)
    assert title.startswith('# ')
    # The shared page contains methods, aggregate results and compact outcome
    # examples. Full question/response records remain in the local evidence.
    body = re.sub(r'```text\r?\n.*?```', '', body, flags=re.S)
    body = body.replace('모델에 준 영어 C 원문은 다음과 같다.', '영어 C 원문은 로컬 보고서에 보존했다.')
    body = body.replace('같은 사실의 T 원문은 다음과 같다.', '같은 사실의 T 원문도 로컬 보고서에 보존했다.')
    # Local links have meaning in the evidence archive, but are not web URLs.
    # Keep them as literal paths so Notion will not invent misleading links.
    def image_link(match):
        label, path = match.groups()
        if 'actual_oracle_patch_32x3' in path:
            return '{{AGGREGATE_ORACLE_HEATMAP_ATTACHMENT}}'
        return f'{label}(로컬 그래프): `{path}`'
    body = re.sub(r'!\[([^\]]*)\]\((?!https?://)([^)]+)\)', image_link, body)
    assert body.count('{{AGGREGATE_ORACLE_HEATMAP_ATTACHMENT}}') == 1
    def local_link(match):
        label, path = match.groups()
        if 'ct_or_clear_9b_small_steering_20261116' in path:
            return '<mention url="https://app.notion.com/p/41a0df7843fe81b99303d29f73664cf9">이전 4-feature 검증 보고서</mention>'
        return f'{label}: `{path}`'
    body = re.sub(r'\[([^\]]+)\]\((?!https?://)([^)]+)\)', local_link, body)
    body = ('기록일: <date start="2026-11-20" />. 실험은 전날 밤 시작했다. '
            '관련 기록: <mention url="https://app.notion.com/p/41a0df7843fe81b99303d29f73664cf9">이전 4-feature 검증</mention>.\n\n'
            + body.strip() + '\n\n'
            '위 경로는 연구 작업 공간의 로컬 파일이다. 원문항·원응답·상태 비트를 담은 근거 ZIP은 로컬로 제공하며, '
            '이 페이지에는 보고서와 집계 그래프를 기록했다.\n')
    payload = {
        'parent': {'page_id': '32a0df78-43fe-8056-b56d-f334c1d47edf'},
        'pages': [{'properties': {'title': title[2:].strip()}, 'content': body, 'full_width': True}],
        'skill': 'notion-knowledge-capture',
    }
    work = ROOT / '_workspace/ct_or_clear_9b_aligned_sae_20261119'
    target = work / 'notion_completed_report_payload.json'
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    receipt = {
        'payload_file': target.relative_to(ROOT).as_posix(),
        'payload_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
        'report_source_sha256': hashlib.sha256(report_path.read_bytes()).hexdigest(),
        'aggregate_report_and_graph_only': True,
        'raw_evidence_upload': False,
        'humanizer_mode': 'embedded',
    }
    (OUT / 'notion_delivery_preparation.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
