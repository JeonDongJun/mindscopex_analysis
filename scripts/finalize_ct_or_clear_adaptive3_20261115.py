"""Finalize campaign3 without changing campaign2 or the protected v0.4 bank."""
from __future__ import annotations
import ast, collections, json, zipfile
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_ct_or_clear_adaptive3_20261115 as A


def finalize():
    A.export()
    summary = A.read(A.OUT / 'summary.json')
    original = A.immutable_sources()
    new = A.read(A.OUT / 'selected_new_evidence.json')
    source = A.read(A.R.DATA)
    unresolved = A.read(A.OUT / 'unresolved_worlds.json')
    dest = ROOT / 'experiments/assets/ct_or_clear_v042_20261115'
    if new:
        formal = A.read(dest / 'dataset.json')
        assert formal['worlds'][:161] == original['worlds']
        assert formal['cases'][:322] == original['cases']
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
    repeat_records = {(r['world_id'], r['model'], r['revision'], r['role'], r['replicate']): r
                      for r in answers if r['stage'] == 'confirmation'}
    repeat_pairs = collections.Counter()
    recurrence_by_family = collections.defaultdict(collections.Counter)
    for p in new:
        recurrence_by_family[p['family']][1 + sum(v is True for v in p['additional_repeat_TSP'])] += 1
        for rep in [1, 2]:
            c = repeat_records[(p['world_id'], p['model'], p['revision'], 'control', rep)]
            t = repeat_records[(p['world_id'], p['model'], p['revision'], 'trap', rep)]
            repeat_pairs[f"C_{c['grade']['outcome']}__T_{t['grade']['outcome']}"] += 1
    supporting = [p for p in A.qualify() if p['strict_TSP']]
    A.write(A.OUT / 'final_statistics.json', {'new_qualified_worlds': len(new), 'preserved_existing_worlds': 161,
            'new_TSP_of3_histogram': dict(hist), 'fixed_selected_model_counts': chosen_models,
            'new_qualified_by_revision': dict(collections.Counter(p['revision'] for p in new)),
            'new_supporting_model_world_pairs': len(supporting),
            'supporting_model_world_counts': dict(collections.Counter(p['model'] for p in supporting)),
            'fixed_additional_repeat_pair_outcomes': dict(repeat_pairs),
            'fixed_recurrence_by_family': {k: dict(v) for k, v in recurrence_by_family.items()},
            'original_source_CF_P_diagnostics': diagnostics,
            'new_context_template_counts': context_counts,
            'new_family_counts': dict(collections.Counter(p['family'] for p in new)),
            'combined_family_counts': formal['family_counts'], 'unresolved_reasons': dict(collections.Counter(w['reason'] for w in unresolved['worlds']))})
    oldcounts = original['family_counts']; newcounts = collections.Counter(p['family'] for p in new)
    lines = ['# CT-OR Clear 미선정 559상황 추가 문구 검증', '',
             f"기존 TSP 161상황은 수정하지 않고, 미선정 559상황에서 추가 R7~R9 문구를 검증했다. 새 TSP는 {len(new)}상황이다. 같은 모델이 원대조군을 새로 맞히고 수정 함정에서 미리 지정한 함정답을 낸 경우만 집계했다.", '',
             f"기존 v0.4.1 파일 SHA256은 `{A.BASE_SHA}`이며 최종 검사에서도 같다. 기존 161 world 객체와 322 case 객체를 그대로 보존하고 새 {len(new)}상황을 추가한 v0.4.2-dev는 {161+len(new)}상황이다." if new else f"기존 v0.4.1 파일과 161상황은 그대로 보존했다. 새 TSP가 없어 후속 정식 버전을 만들지 않았다.", '',
             '| 유형 | 기존 선정 | 새 TSP | 합계 | 추가분의 맥락군 | 추가분의 템플릿군 |', '|---|---:|---:|---:|---:|---:|']
    for family in source['families']:
        lines.append(f'| {family} | {oldcounts.get(family,0)} | {newcounts.get(family,0)} | {oldcounts.get(family,0)+newcounts.get(family,0)} | {context_counts[family]["context_family_count"]} | {context_counts[family]["template_group_count"]} |')
    lines += ['', f"새 {len(new)}상황 중 {summary['new_3_of_3_worlds']}상황은 같은 모델과 같은 문구에서 최초와 추가 두 번 모두 TSP였다. 1/3은 {hist.get(1,0)}상황, 2/3은 {hist.get(2,0)}상황, 3/3은 {hist.get(3,0)}상황이다. 반복 성적을 본 뒤 다른 문구나 모델로 교체하지 않았다.", '',
              f"추가 {2*len(new)}개 C/T 쌍 중 {repeat_pairs.get('C_correct__T_lure',0)}개에서 TSP가 재현됐다. C는 맞고 T도 정답인 쌍은 {repeat_pairs.get('C_correct__T_correct',0)}개였다. 세부 대조군·함정 응답 조합과 유형별 반복 결과는 `final_statistics.json`에 남겼다.", '',
              f"이번 캠페인 실제 API 전송은 {summary['actual_model_attempts']:,}회, 과금 또는 누락 사용량의 보수적 상한 합계는 ${summary['charged_or_upper_USD']:.8f}다. 사전 호출과 발생한 기술 재시도를 포함하며 이전 캠페인 장부와 별도다.", '',
              f"미선정 {unresolved['world_count']}상황은 별도 장부에 남겼다. 이 중 {sum(w['reason'] == 'no_qualified_TSP_after_three_additional_answered_edits' for w in unresolved['worlds'])}상황은 각 차수에서 최소 한 모델의 유효 답변을 받았지만 TSP를 관찰하지 못했다. 나머지는 미완료 또는 판정 불가로 구분한다.", '',
              "R7은 모든 원 사실에 각각 실패를 부정하는 범위를 적용했다. R8은 부정 scaffold를 제거하고 긍정 양보절의 배경과 외부 단서를 구분했다. 마지막 R9는 실제 앞 차수 피드백 뒤 확정한 별도 문구다. 정확한 차수별 문구는 동결된 후보 파일과 설계 문서를 참조한다. 범위와 정보 배치가 함께 바뀌므로 결과를 한 요소만의 인과 효과로 해석하지 않는다.", '',
              '원래 사실·질문·정답·지정 함정답을 유지한 영어 표현을 사용했다. 원래 대조군은 바꾸지 않았다. 각 후보 은행과 독립 QA를 호출 전에 SHA로 동결했고, 앞 단계의 실제 응답을 다음 문구 설계에 사용했다. 선정된 상황은 이후 수정 대상에서 제외했다.', '',
              '세 모델은 Grok 4.3/xAI, Mistral Medium 3.5/Mistral, Claude Haiku 5.5/Anthropic이다. 각 상황에서는 원대조군 정답이 관찰된 모델 중 사전 우선순위로 최대 두 모델을 골랐다. 이전 OFF 위반이 있었던 GLM/Baidu는 사용하지 않았다. 각 유효 응답은 reasoning token 0, 추론 필드·태그 부재, 제공자 일치를 확인했다.', '',
              f'새 TSP의 고정 확인 모델 분포는 {chosen_models}다. 이는 같은 559상황을 세 모델 전부에서 비교한 비율이 아니다. 표의 맥락군·템플릿군은 원본 상황 메타데이터로 센 값이다. 같은 군의 숫자 예시가 늘어난 것을 독립 문맥 일반화로 세지 않는다.', '',
              'CF/P는 원본 반사실과 사실 순서 대조의 이해도 진단이다. 수정한 함정 구문의 검증으로 합치지 않는다. 원래 720상황 전체가 이미 노출된 자료이며, 결과를 보고 선별한 이 집합의 비율은 일반적인 모델 오류율이나 새 홀드아웃 성능이 아니다. 이 frontier 캠페인의 장부는 별도 동결된 Qwen 9B·SAE 실험과 구분한다.', '',
              f"실험 원자료: `{A.rel(A.OUT)}`", f"정식 데이터: `{A.rel(dest/'dataset.json')}`" if new else '새 TSP가 없어 후속 정식 버전은 만들지 않았다.', '']
    report = ROOT / 'docs/ct_or_clear_adaptive3_results_20261115.md'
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
    example_lines = ['# 추가 확보한 TSP의 실제 문항과 응답', '',
        '각 유형에서 처음 선정된 상황 하나를 제시한다. C는 원대조군이고 T는 이번에 수정한 함정 문항이다. 정답과 지정 함정답은 문구를 수정하기 전부터 고정했다. 응답은 실제 API 결과를 그대로 옮겼다.', '',
        '반복값은 최초 TSP가 관찰된 뒤 같은 모델·문구에서 새로 확인한 두 C/T 쌍의 결과다. 최초 관찰만으로 선정한 상황도 데이터에는 남긴다.', '']
    for e in examples:
        example_lines += [f"## {e['family']}: {e['world_id']}", '',
            f"모델: `{e['model']}`. 문구: R{e['revision']}. 정답: `{e['answer_spec']['gold']}`. 지정 함정답: `{e['answer_spec']['lure']}`. 추가 반복 TSP: `{e['additional_repeat_TSP']}`.", '',
            'C 문항:', '', '```text', e['control_question'], '```', '',
            'C 응답:', '', '```text', e['control_response'], '```', '',
            'T 문항:', '', '```text', e['trap_question'], '```', '',
            'T 응답:', '', '```text', e['trap_response'], '```', '']
    (ROOT / 'docs/ct_or_clear_adaptive3_examples_20261115.md').write_text('\n'.join(example_lines), encoding='utf-8')
    A.emit({'report': A.rel(report), 'new_worlds': len(new), 'combined_worlds': 161+len(new)})


def archive():
    A.frozen()
    paths = [p for p in A.OUT.rglob('*') if p.is_file() and p.suffix != '.zip' and p.name != 'archive_receipt.json']
    assets = ROOT / 'experiments/assets/ct_or_clear_adaptive3_20261115'
    paths += [p for p in assets.rglob('*') if p.is_file()]
    # These three prior wording banks are lightweight construction dependencies
    # for the new generator's exact-text novelty checks, not duplicated raw runs.
    prior_assets = ROOT / 'experiments/assets/ct_or_clear_adaptive_20261115'
    paths += [prior_assets / n for n in ['candidates.json', 'candidates_round2.json', 'candidates_round3.json']]
    prior_assets2 = ROOT / 'experiments/assets/ct_or_clear_adaptive2_20261115'
    paths += [prior_assets2 / f'candidates_round{revision}.json' for revision in [4, 5, 6]]
    formal = ROOT / 'experiments/assets/ct_or_clear_v042_20261115'
    if formal.exists(): paths += [p for p in formal.rglob('*') if p.is_file()]
    paths += [A.BASE, A.UNRESOLVED, A.R.DATA,
              ROOT / 'experiments/assets/ct_or_clear_v04_20261115/dataset.json',
              ROOT / 'docs/ct_or_clear_adaptive3_results_20261115.md',
              ROOT / 'docs/ct_or_clear_adaptive3_examples_20261115.md',
              ROOT / 'docs/ct_or_clear_adaptive3_design_20261115.md', Path(__file__), Path(A.__file__), Path(A.R.__file__),
              ROOT / 'docs/ct_or_clear_sae_redesign_20261115.md',
              Path(A.R.E.__file__), ROOT / 'scripts/openrouter_common.py', ROOT / 'scripts/run_ct_or_clear_v02_20261114.py',
              ROOT / 'scripts/ct_or_clear_multivendor_semantic_20261115.py',
              ROOT / 'scripts/audit_ct_or_clear_adaptive2_20261115.py',
              ROOT / 'scripts/build_ct_or_clear_adaptive3_candidates_20261115.py']
    # Root/independent auditor will freeze a frontier-only copy if the combined
    # audit is still being updated for the concurrent Qwen branch.
    audit = ROOT / 'results/ct_or_clear_combined_audit_20261115/frontier_frozen'
    paths += [p for p in audit.rglob('*') if p.is_file() and p.suffix in ['.json', '.md'] and p.name != 'final_archive_audit.json']
    paths += [p for p in (ROOT / 'scripts').glob('*ct_or_clear_adaptive3*.py') if p.is_file()]
    paths += [ROOT / 'docs/ct_or_clear_adaptive3_audit_snapshot_20261115.md',
              ROOT / 'scripts/audit_ct_or_clear_adaptive3_snapshot_20261115.py']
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
    destination = ROOT / 'results/ct_or_clear_adaptive3_20261115_evidence.zip'
    with zipfile.ZipFile(destination, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in paths:
            data = p.read_bytes()
            assert p.name != '.env' and (not key or key.encode() not in data)
            z.writestr(A.rel(p), data)
        z.writestr('SOURCE_SHA256_MANIFEST.json', json.dumps(manifest, ensure_ascii=False, indent=2))
    receipt = {'archive': A.rel(destination), 'sha256': A.sha(destination), 'bytes': destination.stat().st_size,
               'source_files': len(paths), 'original_v041_sha256': A.sha(A.BASE), 'original_v041_unchanged': A.sha(A.BASE) == A.BASE_SHA}
    A.write(A.OUT / 'archive_receipt.json', receipt); A.emit(receipt)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['finalize', 'archive']); a = p.parse_args()
    finalize() if a.action == 'finalize' else archive()
