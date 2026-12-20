"""Finalize campaign2 without changing campaign1 or the protected v0.4 bank."""
from __future__ import annotations
import ast, collections, json, zipfile
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_ct_or_clear_adaptive2_20261115 as A


def finalize():
    A.export()
    summary = A.read(A.OUT / 'summary.json')
    original = A.immutable_sources()
    new = A.read(A.OUT / 'selected_new_evidence.json')
    source = A.read(A.R.DATA)
    unresolved = A.read(A.OUT / 'unresolved_worlds.json')
    dest = ROOT / 'experiments/assets/ct_or_clear_v041_20261115'
    if new:
        formal = A.read(dest / 'dataset.json')
        assert formal['worlds'][:114] == original['worlds']
        assert formal['cases'][:228] == original['cases']
        A.write(dest / 'unresolved_source_worlds.json', {'source_world_count': 720,
                'selected_world_count': formal['world_count'], 'unresolved_world_count': unresolved['world_count'],
                'worlds': unresolved['worlds'], 'note': 'Development search ledger; not formal dataset cases.'})
    else:
        formal = original
    hist = collections.Counter(1 + sum(v is True for v in p['additional_repeat_TSP']) for p in new)
    chosen_models = dict(collections.Counter(p['model'] for p in new))
    source_worlds = {w['world_id']: w for w in source['worlds']}
    context_counts = {}
    for family in source['families']:
        family_worlds = [source_worlds[p['world_id']] for p in new if p['family'] == family]
        contexts = sorted({w['context_family_id'] for w in family_worlds})
        templates = sorted({w['template_group_id'] for w in family_worlds})
        grammars = sorted({w['grammar_group_id'] for w in family_worlds})
        context_counts[family] = {'worlds': len(family_worlds), 'context_family_count': len(contexts),
                                  'template_group_count': len(templates), 'grammar_group_count': len(grammars),
                                  'context_family_ids': contexts, 'template_group_ids': templates, 'grammar_group_ids': grammars}
    answers = A.rows()
    diagnostics = {role: dict(collections.Counter(r['grade']['outcome'] for r in answers if r['stage'] == 'confirmation' and r['role'] == role))
                   for role in ['counterfactual', 'paraphrase']}
    supporting = [p for p in A.qualify() if p['strict_TSP']]
    A.write(A.OUT / 'final_statistics.json', {'new_qualified_worlds': len(new), 'preserved_existing_worlds': 114,
            'new_TSP_of3_histogram': dict(hist), 'fixed_selected_model_counts': chosen_models,
            'new_qualified_by_revision': dict(collections.Counter(p['revision'] for p in new)),
            'new_supporting_model_world_pairs': len(supporting),
            'supporting_model_world_counts': dict(collections.Counter(p['model'] for p in supporting)),
            'original_source_CF_P_diagnostics': diagnostics,
            'new_context_template_counts': context_counts,
            'new_family_counts': dict(collections.Counter(p['family'] for p in new)),
            'combined_family_counts': formal['family_counts'], 'unresolved_reasons': dict(collections.Counter(w['reason'] for w in unresolved['worlds']))})
    oldcounts = original['family_counts']; newcounts = collections.Counter(p['family'] for p in new)
    lines = ['# CT-OR Clear 미선정 606상황 추가 문구 검증', '',
             f"기존 TSP 114상황은 수정하지 않고, 미선정 606상황에서 추가 R4~R6 문구를 검증했다. 새 TSP는 {len(new)}상황이다. 같은 모델이 원대조군을 새로 맞히고 수정 함정에서 미리 지정한 함정답을 낸 경우만 집계했다.", '',
             f"기존 v0.4 파일 SHA256은 `{A.BASE_SHA}`이며 최종 검사에서도 같다. 새 TSP가 있으면 기존 114 world 객체와 228 case 객체를 그대로 복사한 v0.4.1-dev에 새 상황만 추가한다. 현재 합계는 {114+len(new)}상황이다.", '',
             '| 유형 | 기존 선정 | 새 TSP | 합계 | 새 맥락군 | 새 템플릿군 |', '|---|---:|---:|---:|---:|---:|']
    for family in source['families']:
        lines.append(f'| {family} | {oldcounts.get(family,0)} | {newcounts.get(family,0)} | {oldcounts.get(family,0)+newcounts.get(family,0)} | {context_counts[family]["context_family_count"]} | {context_counts[family]["template_group_count"]} |')
    lines += ['', f"새 {len(new)}상황 중 {summary['new_3_of_3_worlds']}상황은 같은 모델과 같은 문구에서 최초와 추가 두 번 모두 TSP였다. 1/3은 {hist.get(1,0)}상황, 2/3은 {hist.get(2,0)}상황, 3/3은 {hist.get(3,0)}상황이다. 반복 성적을 본 뒤 다른 문구나 모델로 교체하지 않았다.", '',
              f"이번 캠페인 실제 API 전송은 {summary['actual_model_attempts']:,}회, 과금 또는 누락 사용량의 보수적 상한 합계는 ${summary['charged_or_upper_USD']:.8f}다. 사전 호출과 기술 재시도를 포함하며, 이전 캠페인 4,645회/$1.97338487과 별도다.", '',
              f"미선정 {unresolved['world_count']}상황은 별도 장부에 남겼다. 세 추가 문구에 모두 유효 답변이 있었지만 TSP를 관찰하지 못한 경우와, 기술·모드·예산·파싱 문제로 완료하지 못한 경우를 구분한다.", '',
              "R4는 모든 원사실을 거짓인 문장이 없다는 부정 범위에 넣었다. R5는 일부 사실을 이중부정 배경에 두고 나머지 정보를 그 밖의 긍정문으로 서술했다. R6는 R5의 사실 본문을 보존한 채 원질문을 맨 앞으로 옮겼다. 부정 범위와 정보 배치가 함께 바뀌므로 결과를 한 요소만의 인과 효과로 해석하지 않는다.", '',
              '원래 사실·질문·정답·지정 함정답을 유지한 영어 표현을 사용했다. 원래 대조군은 바꾸지 않았다. 각 후보 은행과 독립 QA를 호출 전에 SHA로 동결했고, 앞 단계의 실제 응답을 다음 문구 설계에 사용했다. 선정된 상황은 이후 수정 대상에서 제외했다.', '',
              '세 모델은 Grok 4.3/xAI, Mistral Medium 3.5/Mistral, Claude Haiku 5.5/Anthropic이다. 각 상황에서는 원대조군 정답이 관찰된 모델 중 사전 우선순위로 최대 두 모델을 골랐다. 이전 OFF 위반이 있었던 GLM/Baidu는 사용하지 않았다. 각 유효 응답은 reasoning token 0, 추론 필드·태그 부재, 제공자 일치를 확인했다.', '',
              f'새 TSP의 고정 확인 모델 분포는 {chosen_models}다. 이는 같은 606상황을 세 모델 전부에서 비교한 비율이 아니다. 표의 맥락군·템플릿군은 원본 상황 메타데이터로 센 값이다. 같은 군의 숫자 예시가 늘어난 것을 독립 문맥 일반화로 세지 않는다.', '',
              'CF/P는 원본 반사실과 사실 순서 대조의 이해도 진단이다. 수정한 함정 구문의 검증으로 합치지 않는다. 원래 720상황 전체가 이미 노출된 자료이며, 결과를 보고 선별한 이 집합의 비율은 일반적인 모델 오류율이나 새 홀드아웃 성능이 아니다. 이번 문구 실험에서 Qwen이나 SAE를 새로 실행하지 않았다.', '',
              f"실험 원자료: `{A.rel(A.OUT)}`", f"정식 데이터: `{A.rel(dest/'dataset.json')}`" if new else '새 TSP가 없어 후속 정식 버전은 만들지 않았다.', '']
    report = ROOT / 'docs/ct_or_clear_adaptive2_results_20261115.md'
    report.write_text('\n'.join(lines), encoding='utf-8')
    # Full actual responses are kept as source records, not editorialized claims.
    records = {r['job_id']: r for r in answers}; candidates = A.candidates()
    examples = []
    for family in source['families']:
        p = next((x for x in new if x['family'] == family), None)
        if p:
            examples.append({'world_id': p['world_id'], 'family': family, 'model': p['model'], 'revision': p['revision'],
                'control_question': A.source_cases()[(p['world_id'], 'control')]['question'],
                'trap_question': candidates[(p['world_id'], p['revision'])]['question'],
                'answer_spec': candidates[(p['world_id'], p['revision'])]['answer_spec'],
                'control_response': records[p['control_job_id']]['response'], 'trap_response': records[p['trap_job_id']]['response'],
                'additional_repeat_TSP': p['additional_repeat_TSP']})
    A.write(A.OUT / 'actual_positive_examples.json', examples)
    A.emit({'report': A.rel(report), 'new_worlds': len(new), 'combined_worlds': 114+len(new)})


def archive():
    A.frozen()
    paths = [p for p in A.OUT.rglob('*') if p.is_file() and p.suffix != '.zip' and p.name != 'archive_receipt.json']
    assets = ROOT / 'experiments/assets/ct_or_clear_adaptive2_20261115'
    paths += [p for p in assets.rglob('*') if p.is_file()]
    # These three prior wording banks are lightweight construction dependencies
    # for the new generator's exact-text novelty checks, not duplicated raw runs.
    prior_assets = ROOT / 'experiments/assets/ct_or_clear_adaptive_20261115'
    paths += [prior_assets / n for n in ['candidates.json', 'candidates_round2.json', 'candidates_round3.json']]
    formal = ROOT / 'experiments/assets/ct_or_clear_v041_20261115'
    if formal.exists(): paths += [p for p in formal.rglob('*') if p.is_file()]
    paths += [A.BASE, A.UNRESOLVED, A.R.DATA,
              ROOT / 'docs/ct_or_clear_adaptive2_results_20261115.md',
              ROOT / 'docs/ct_or_clear_adaptive2_examples_20261115.md',
              ROOT / 'docs/ct_or_clear_adaptive2_design_20261115.md', Path(__file__), Path(A.__file__), Path(A.R.__file__),
              ROOT / 'docs/ct_or_clear_sae_redesign_20261115.md',
              Path(A.R.E.__file__), ROOT / 'scripts/openrouter_common.py', ROOT / 'scripts/run_ct_or_clear_v02_20261114.py',
              ROOT / 'scripts/ct_or_clear_multivendor_semantic_20261115.py',
              ROOT / 'scripts/build_ct_or_clear_adaptive2_candidates_20261115.py']
    audit = ROOT / 'results/ct_or_clear_adaptive2_audit_20261115'
    paths += [p for p in audit.rglob('*') if p.is_file() and p.suffix in ['.json', '.md'] and p.name != 'final_archive_audit.json']
    paths += [p for p in (ROOT / 'scripts').glob('*ct_or_clear_adaptive2*.py') if p.is_file()]
    paths += [ROOT / 'docs/ct_or_clear_adaptive2_audit_20261115.md']
    # Include local script import closure for offline regrading, without copying
    # unrelated experiment results or packages from the workspace.
    checked = set()
    queue = [p for p in paths if p.is_file() and p.suffix == '.py']
    while queue:
        module_path = queue.pop()
        if module_path in checked: continue
        checked.add(module_path)
        for node in ast.walk(ast.parse(module_path.read_text(encoding='utf-8-sig'))):
            modules = []
            if isinstance(node, ast.ImportFrom) and node.module == 'scripts':
                modules = ['scripts.' + n.name for n in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith('scripts.'):
                modules = [node.module]
            elif isinstance(node, ast.Import):
                modules = [n.name for n in node.names if n.name.startswith('scripts.')]
            for module in modules:
                dependency = ROOT.joinpath(*module.split('.')).with_suffix('.py')
                if dependency.is_file() and dependency not in checked:
                    paths.append(dependency); queue.append(dependency)
    paths = sorted(set(p.resolve() for p in paths if p.is_file()))
    A.R.load_dotenv(ROOT / '.env'); key = A.R.os.environ.get('OPENROUTER_API_KEY', '').strip()
    manifest = {A.rel(p): A.sha(p) for p in paths}
    destination = ROOT / 'results/ct_or_clear_adaptive2_20261115_evidence.zip'
    with zipfile.ZipFile(destination, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in paths:
            data = p.read_bytes()
            assert p.name != '.env' and (not key or key.encode() not in data)
            z.writestr(A.rel(p), data)
        z.writestr('SOURCE_SHA256_MANIFEST.json', json.dumps(manifest, ensure_ascii=False, indent=2))
    receipt = {'archive': A.rel(destination), 'sha256': A.sha(destination), 'bytes': destination.stat().st_size,
               'source_files': len(paths), 'original_v04_sha256': A.sha(A.BASE), 'original_v04_unchanged': A.sha(A.BASE) == A.BASE_SHA}
    A.write(A.OUT / 'archive_receipt.json', receipt); A.emit(receipt)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['finalize', 'archive']); a = p.parse_args()
    finalize() if a.action == 'finalize' else archive()
