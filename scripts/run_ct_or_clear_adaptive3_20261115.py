"""Separate R7-R9 campaign. Existing 161-world v0.4.1 evidence is immutable."""
from __future__ import annotations
import argparse, collections, concurrent.futures, copy, csv, hashlib, json, sys, time, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_ct_or_clear_adaptive_20261115 as R

OUT = ROOT / 'results/ct_or_clear_adaptive3_20261115'
BASE = ROOT / 'experiments/assets/ct_or_clear_v041_20261115/dataset.json'
UNRESOLVED = BASE.parent / 'unresolved_source_worlds.json'
BASE_SHA = '67a7d9fd52cb5658036cf29228d8cff1d46dfcae41057a95f191691ea82201b2'
OLD_ELIG = ROOT / 'results/ct_or_clear_adaptive_20261115/eligibility.json'
MODELS = ['x-ai/grok-4.3', 'mistralai/mistral-medium-3-5', 'anthropic/claude-haiku-5.5']
R.OUT, R.MODELS = OUT, MODELS
read, sha, rel, write, emit = R.read, R.sha, R.rel, R.write_json, R.emit


def immutable_sources():
    assert sha(BASE) == BASE_SHA, 'Existing selected dataset changed'
    assert sha(R.DATA) == R.SOURCE_SHA, 'Original 720-world bank changed'
    return read(BASE)


def raw_rows():
    return [r for p in sorted(OUT.glob('stage_*/responses.jsonl')) for r in R.read_jsonl(p)]


def rows():
    # A technical retry keeps its original row and receipt, and uses exactly the
    # same canonical job. Only the latest technical attempt is effective.
    effective = {}
    for r in raw_rows():
        effective[r['job_id']] = r
    return list(effective.values())


def source_cases():
    return R.source_cases()


def protocol():
    base = immutable_sources()
    assert not (OUT / 'protocol.json').exists(), 'Protocol already frozen'
    OUT.mkdir(parents=True, exist_ok=True)
    original = read(OLD_ELIG)
    ids = {w['world_id'] for w in read(UNRESOLVED)['worlds']}
    assert len(ids) == 559 and not ids & {w['world_id'] for w in base['worlds']}
    worlds = []
    for w in original['worlds']:
        if w['world_id'] not in ids:
            continue
        targets = [m for m in MODELS if w['evidence'][m]['control_outcome'] == 'correct'][:2]
        assert targets
        worlds.append({'world_id': w['world_id'], 'family': w['family'], 'targets': targets,
                       'original_control_evidence': {m: w['evidence'][m] for m in targets}})
    assert len(worlds) == 559
    write(OUT / 'eligibility.json', {'worlds': worlds, 'source_eligibility_sha256': sha(OLD_ELIG),
                                   'source_unresolved_sha256': sha(UNRESOLVED), 'all559_exposed_development': True})
    old = read(R.OLD / 'run_plan.json')
    plan = {'name': 'CT-OR Clear additional R7-R9 adaptive search', 'utc': R.utc_now(),
            'models': MODELS, 'route_tags': {m: old['routes'][m]['tag'] for m in MODELS},
            'system': old['system'], 'request': old['request'], 'sampling': old['sampling'],
            'budget_USD_cap': 10.0, 'max_actual_model_attempts': 10000,
            'concurrency': 10, 'per_model_concurrency': 4, 'grok_model_concurrency': 2,
            'source_dataset_sha256': R.SOURCE_SHA, 'preserved_dataset_sha256': BASE_SHA,
            'eligibility_sha256': sha(OUT / 'eligibility.json'),
            'source_prior_response_sha256': original['source_response_hashes'],
            'rounds': [7, 8, 9], 'max_additional_wording_edits': 3,
            'eligibility': 'All559 previously unresolved worlds; max2 original-control-correct models by fixed Grok,Mistral,Haiku priority.',
            'selection': 'First strict same-model fresh Ccorrect and designated Tlure, then fixed model priority. No alternative winner chosen after repeats.',
            'preservation': 'Existing161 world and case objects, original720 bank, and all prior logs/archives are unchanged. Only559 unresolved T wording is searched.',
            'OFF': 'Pinned provider/no fallback; reasoning enabled false and effort none, require explicit actual reasoning_tokens0 and no trace/tag. GLM/Baidu prohibited after prior mode violation.',
            'technical_retry': 'Explicit429 max2 internal retries; explicit HTTP5xx or provider-error5xx max2 additional sends. Every actual send in shared ledger. No valid answer or manual-review parsing outcome is retried.',
            'confirmation': 'Freeze first qualifying candidate/model; two fresh C/T pairs plus original CF/P diagnostics. One observation qualifies; stability separate.',
            'grading': 'Unchanged exact primary FINAL/standalone grader; format-only sensitivity does not select or stop search.',
            'adaptation': 'R7 frozen before calls; R8/R9 can use actual previous-round feedback, each separate complete candidate bank/hash and independent QA before calls.',
            'evaluation_scope': 'All720 source situations already exposed; positivity-selected development curation, no fresh-holdout or unbiased trap-rate claim.',
            'version': 'If Nnew>0 create one v0.4.2-dev derivative with original161 objects unchanged plus Nnew; otherwise keep v0.4 as-is and report negative ledger.'}
    write(OUT / 'protocol.json', plan)
    emit({'protocol_sha256': sha(OUT / 'protocol.json'), 'eligible': 559,
          'screen_jobs_per_full_round': sum(len(w['targets']) for w in worlds),
          'models': dict(collections.Counter(m for w in worlds for m in w['targets']))})


def campaign(plan):
    c = R.Campaign(plan)
    import threading
    c.limits['x-ai/grok-4.3'] = threading.Semaphore(plan['grok_model_concurrency'])
    return c


def preflight():
    immutable_sources()
    plan = read(OUT / 'protocol.json')
    if not (OUT / 'catalog.json').exists():
        write(OUT / 'catalog.json', R.http_json('https://openrouter.ai/api/v1/models', timeout=60))
    catalog = read(OUT / 'catalog.json')
    c = campaign(plan)
    old = {r['model']: r for r in R.read_jsonl(OUT / 'preflight.jsonl')}
    for model in MODELS:
        if model in old:
            assert old[model]['status'] == 'PASS'
            continue
        meta = next(m for m in catalog['data'] if m['id'] == model)
        assert not (meta.get('reasoning') or {}).get('mandatory')
        endpoint = R.http_json('https://openrouter.ai/api/v1/models/' + model + '/endpoints', timeout=60)
        write(OUT / (model.replace('/', '_') + '_endpoints.json'), endpoint)
        route = next(r for r in endpoint['data']['endpoints'] if r.get('tag') == plan['route_tags'][model]
                     and r.get('status') == 0 and 'reasoning' in r.get('supported_parameters', []))
        case = {'case_id': 'OFF_preflight', 'world_id': 'OFF_preflight', 'family': 'preflight',
                'role': 'preflight', 'question': 'What is 12 + 17?',
                'answer_spec': {'kind': 'number', 'gold': '29', 'lure': '0'}}
        result = c.invoke({'job_id': 'preflight|' + model, 'model': model, 'case': case}, 'preflight', route)
        passed = result['status'] == 'ok' and result['grade']['outcome'] == 'correct'
        R.append_jsonl(OUT / 'preflight.jsonl', {'utc': R.utc_now(), 'model': model,
                      'status': 'PASS' if passed else 'FAIL', 'route': route, 'metadata': meta, 'result': result})
        emit({'preflight': model, 'pass': passed, 'provider': result.get('provider'),
              'reasoning_tokens': result.get('off_evidence', {}).get('reasoning_tokens')})
        assert passed, 'Preflight failed; do not send dataset cases'


def prepare():
    immutable_sources()
    assert not (OUT / 'run_plan.json').exists()
    pre = R.read_jsonl(OUT / 'preflight.jsonl')
    assert len(pre) == len(MODELS) and all(r['status'] == 'PASS' for r in pre)
    plan = read(OUT / 'protocol.json')
    hashes = {rel(p): sha(p) for p in [Path(__file__), Path(R.__file__), Path(R.E.__file__),
              ROOT / 'scripts/openrouter_common.py', ROOT / 'scripts/run_ct_or_clear_v02_20261114.py',
              ROOT / 'scripts/ct_or_clear_multivendor_semantic_20261115.py', OUT / 'protocol.json',
              OUT / 'preflight.jsonl', OUT / 'eligibility.json']}
    write(OUT / 'run_plan.json', dict(plan, frozen_files=hashes, routes={r['model']: r['route'] for r in pre}))
    emit({'run_plan_sha256': sha(OUT / 'run_plan.json'), 'preflight_models': len(pre)})


def frozen():
    immutable_sources()
    plan = read(OUT / 'run_plan.json')
    for name, expected in plan['frozen_files'].items():
        assert sha(ROOT / name) == expected, 'Frozen helper changed: ' + name
    for p in (OUT / 'candidate_rounds').glob('revision*.json'):
        snap = read(p)
        assert sha(ROOT / snap['bank_file']) == snap['bank_sha256']
        assert sha(ROOT / snap['qa_file']) == snap['qa_sha256']
        revision = int(p.stem.removeprefix('revision'))
        stage = OUT / f'stage_revision{revision}' / 'jobs.json'
        if stage.exists():
            assert read(stage)['notes']['snapshot_sha256'] == sha(p), 'Candidate snapshot changed after jobs froze'
    return plan


def qualify():
    rr = rows()
    controls = {(r['model'], r['world_id'], r['revision']): r for r in rr if r['role'] == 'control' and r['replicate'] == 0}
    pairs = []
    for t in rr:
        if t['role'] != 'trap' or t['replicate'] != 0:
            continue
        c = controls.get((t['model'], t['world_id'], t['revision']))
        if not c:
            continue
        ok = c['status'] == t['status'] == 'ok'
        pairs.append({'world_id': t['world_id'], 'family': t['family'], 'model': t['model'], 'revision': t['revision'],
                      'strict_TSP': ok and c['grade']['outcome'] == 'correct' and t['grade']['outcome'] == 'lure',
                      'control_job_id': c['job_id'], 'trap_job_id': t['job_id'],
                      'control_outcome': c['grade']['outcome'], 'trap_outcome': t['grade']['outcome']})
    return sorted(pairs, key=lambda p: (p['revision'], MODELS.index(p['model']), p['world_id']))


def selected():
    chosen = {}
    for p in qualify():
        if p['strict_TSP']:
            chosen.setdefault(p['world_id'], p)
    return chosen


def technical_retry_allowed(row):
    if row['status'] == 'http_error':
        return row.get('http_status') in [500, 502, 503, 504]
    if row['status'] != 'malformed_response':
        return False
    raw = [r for r in R.read_jsonl(OUT / 'raw_api_responses.jsonl') if r['job_id'] == row['job_id']]
    response = raw[-1]['response'] if raw else {}
    code = (response.get('error') or {}).get('code') if isinstance(response, dict) else None
    return code in [500, 502, 503, 504]


def run_stage(stage, jobs, notes):
    plan = frozen()
    folder = OUT / ('stage_' + stage)
    if (folder / 'jobs.json').exists():
        expected = read(folder / 'jobs.json')
        assert expected['plan_sha256'] == sha(OUT / 'run_plan.json')
        jobs = expected['jobs']
    else:
        folder.mkdir(parents=True, exist_ok=True)
        for job in jobs:
            job['job_id'] = f'{stage}|{job["model"]}|{job["case"]["case_id"]}|{job.get("replicate",0)}'
        assert len({j['job_id'] for j in jobs}) == len(jobs)
        write(folder / 'jobs.json', {'utc': R.utc_now(), 'plan_sha256': sha(OUT / 'run_plan.json'), 'jobs': jobs, 'notes': notes})
    seen = {r['job_id'] for r in R.read_jsonl(folder / 'responses.jsonl')}
    c = campaign(plan)
    def one(job):
        result = c.invoke(job, stage, plan['routes'][job['model']])
        R.append_jsonl(folder / 'responses.jsonl', result)
    with concurrent.futures.ThreadPoolExecutor(max_workers=plan['concurrency']) as pool:
        futures = {pool.submit(one, job) for job in jobs if job['job_id'] not in seen}
        tick = 0
        while futures:
            done, futures = concurrent.futures.wait(futures, timeout=10, return_when=concurrent.futures.FIRST_COMPLETED)
            for f in done:
                f.result()
            if time.monotonic() - tick > 20 or not futures:
                status = {'utc': R.utc_now(), 'stage': stage, 'saved': len(R.read_jsonl(folder / 'responses.jsonl')),
                          'expected': len(jobs), 'actual_model_attempts': c.count, 'spent_or_upper_USD': c.spent,
                          'blocked': sorted(c.blocked)}
                write(OUT / 'status.json', status); emit(status); tick = time.monotonic()
    # Technical repair is serial and never resamples a valid or unparseable answer.
    for job in jobs:
        records = [r for r in R.read_jsonl(folder / 'responses.jsonl') if r['job_id'] == job['job_id']]
        while records and technical_retry_allowed(records[-1]) and sum('transport_repair_index' in r for r in records) < 2:
            result = c.invoke(job, stage, plan['routes'][job['model']])
            result.update(transport_repair_index=sum('transport_repair_index' in r for r in records) + 1,
                          transport_repair_of_status=records[-1]['status'])
            R.append_jsonl(folder / 'responses.jsonl', result); records.append(result)
    report()


def round_run(revision, bank_file, qa_file):
    assert revision in [7, 8, 9]
    frozen()
    targets = {w['world_id']: w['targets'] for w in read(OUT / 'eligibility.json')['worlds']}
    hit = set(selected())
    if revision > 7:
        previous = OUT / f'stage_matched{revision-1}' / 'jobs.json'
        assert previous.exists()
        previous_jobs = read(previous)['jobs']
        assert len({r['job_id'] for r in rows() if r['stage'] == f'matched{revision-1}'}) == len(previous_jobs)
    snapshot = OUT / 'candidate_rounds' / f'revision{revision}.json'
    if not snapshot.exists():
        bank_path, qa_path = ROOT / bank_file, ROOT / qa_file
        bank, qa = read(bank_path), read(qa_path)
        assert qa['status'] == 'PASS' and qa['candidate_bank_sha256'] == sha(bank_path)
        cc = [x for x in bank['candidates'] if x['revision'] == revision]
        assert len({x['world_id'] for x in cc}) == len(cc)
        assert {x['world_id'] for x in cc} <= set(targets)
        assert set(targets) - hit <= {x['world_id'] for x in cc}
        if revision == 7:
            assert len(cc) == 559
        source = {w['world_id']: w for w in read(R.DATA)['worlds']}
        for x in cc:
            assert x['answer_spec'] == source[x['world_id']]['answer_spec']
            assert source[x['world_id']]['query'] in x['question']
        write(snapshot, {'utc': R.utc_now(), 'bank_file': rel(bank_path), 'bank_sha256': sha(bank_path),
                         'qa_file': rel(qa_path), 'qa_sha256': sha(qa_path), 'candidates': cc,
                         'prior_response_hashes': {rel(p): sha(p) for p in OUT.glob('stage_*/responses.jsonl')}})
    snap = read(snapshot)
    cc = {c['world_id']: c for c in snap['candidates']}
    jobs = [{'model': m, 'case': R.candidate_case(cc[w])} for w in sorted(targets) if w not in hit for m in targets[w]]
    run_stage(f'revision{revision}', jobs, {'revision': revision, 'snapshot_sha256': sha(snapshot),
                                         'previously_selected_excluded': sorted(hit)})
    source = source_cases()
    lure_rows = [r for r in rows() if r['stage'] == f'revision{revision}' and r['status'] == 'ok' and r['grade']['outcome'] == 'lure']
    jobs = []
    for t in lure_rows:
        control = copy.deepcopy(source[(t['world_id'], 'control')])
        control.update(case_id=f'{t["world_id"]}__r{revision}_fresh_control', revision=revision, variant=revision, partition='positivity_selected_development')
        jobs.append({'model': t['model'], 'case': control})
    run_stage(f'matched{revision}', jobs, {'strict_lures': len(lure_rows), 'unchanged_source_control': True})


def candidates():
    return {(c['world_id'], c['revision']): c for p in (OUT / 'candidate_rounds').glob('revision*.json') for c in read(p)['candidates']}


def confirm():
    frozen()
    selection = OUT / 'confirmation_selection.json'
    if not selection.exists():
        write(selection, {'utc': R.utc_now(), 'chosen': selected(), 'rule': 'First strict qualified revision and frozen model priority; repeats cannot choose winner.'})
    chosen = read(selection)['chosen']; cases = source_cases(); bank = candidates(); jobs = []
    for world, pair in chosen.items():
        control = copy.deepcopy(cases[(world, 'control')]); control.update(case_id=f'{world}__r{pair["revision"]}_fresh_control', revision=pair['revision'], variant=pair['revision'])
        trap = R.candidate_case(bank[(world, pair['revision'])])
        for rep in [1, 2]:
            for case in [control, trap]:
                jobs.append({'model': pair['model'], 'case': case, 'replicate': rep})
        for role in ['counterfactual', 'paraphrase']:
            case = copy.deepcopy(cases[(world, role)]); case['revision'] = pair['revision']
            jobs.append({'model': pair['model'], 'case': case})
    run_stage('confirmation', jobs, {'selection_sha256': sha(selection), 'CF_P_scope': 'Original-source diagnostic only; not edited-syntax validation'})


def selected_evidence():
    rr = rows(); bykey = {(r['model'], r['world_id'], r['revision'], r['role'], r['replicate']): r for r in rr}
    selected_rows = []
    for world, p in selected().items():
        repeats = []
        for rep in [1, 2]:
            c = bykey.get((p['model'], world, p['revision'], 'control', rep)); t = bykey.get((p['model'], world, p['revision'], 'trap', rep))
            repeats.append(None if c is None or t is None else c['status'] == t['status'] == 'ok' and c['grade']['outcome'] == 'correct' and t['grade']['outcome'] == 'lure')
        selected_rows.append(dict(p, additional_repeat_TSP=repeats, strict_3_of_3=repeats == [True, True]))
    return selected_rows


def report():
    rr = rows(); chosen = selected_evidence(); attempts = R.read_jsonl(OUT / 'requests.jsonl'); receipts = R.read_jsonl(OUT / 'attempt_receipts.jsonl')
    receipt_ids = {r['attempt_id'] for r in receipts}
    summary = {'utc': R.utc_now(), 'preserved_worlds': 161, 'eligible_unresolved_worlds': 559,
               'new_qualified_worlds': len(chosen), 'combined_worlds': 161 + len(chosen),
               'new_3_of_3_worlds': sum(c['strict_3_of_3'] for c in chosen),
               'actual_model_attempts': len(attempts), 'receipts': len(receipts),
               'charged_or_upper_USD': sum(r['charged_or_upper_USD'] for r in receipts) + sum(r['upper_USD'] for r in attempts if r['attempt_id'] not in receipt_ids),
               'raw_response_records': len(raw_rows()), 'effective_response_records': len(rr),
               'response_statuses': dict(collections.Counter(r['status'] for r in rr)),
               'new_by_family': dict(collections.Counter(c['family'] for c in chosen)),
               'by_stage': {stage: dict(collections.Counter(r['grade']['outcome'] for r in rr if r['stage'] == stage)) for stage in sorted({r['stage'] for r in rr})},
               'scope': 'Additional adaptive development search; one observation qualifies, repeats separate; no new untouched holdout.'}
    write(OUT / 'summary.json', summary); write(OUT / 'paired_evidence.json', qualify()); write(OUT / 'selected_new_evidence.json', chosen)
    bank = candidates(); source = source_cases(); feedback = []
    grouped = collections.defaultdict(list)
    for r in rr:
        if r['role'] == 'trap' and r['replicate'] == 0:
            grouped[(r['revision'], r['model'], r['family'])].append(r)
    for (revision, model, family), group in sorted(grouped.items()):
        counts = dict(collections.Counter(r['grade']['outcome'] for r in group))
        for outcome in ['correct', 'lure', 'other_incorrect', 'manual_review']:
            sample = next((r for r in sorted(group, key=lambda x: x['world_id']) if r['grade']['outcome'] == outcome), None)
            if sample:
                feedback.append({'revision': revision, 'model': model, 'family': family, 'family_outcome_counts': counts,
                                 'outcome': outcome, 'world_id': sample['world_id'], 'question': bank[(sample['world_id'], revision)]['question'],
                                 'answer_spec': bank[(sample['world_id'], revision)]['answer_spec'], 'response': sample.get('response'), 'job_id': sample['job_id']})
    write(OUT / 'search_feedback.json', {'utc': R.utc_now(), 'representative_samples': feedback})
    emit(summary)


def export():
    frozen(); report(); base = immutable_sources(); new = selected_evidence(); rr = {r['job_id']: r for r in rows()}; bank = candidates(); source = source_cases()
    sw = {w['world_id']: w for w in read(R.DATA)['worlds']}
    frozen_pairs = qualify(); additions = []; new_cases = []
    for p in new:
        world = p['world_id']; control = copy.deepcopy(source[(world, 'control')]); trap = R.candidate_case(bank[(world, p['revision'])]); evidence = []
        for pair in frozen_pairs:
            if pair['world_id'] != world or not pair['strict_TSP']:
                continue
            c, t = rr[pair['control_job_id']], rr[pair['trap_job_id']]
            e = dict(pair, control_response=c['response'], trap_response=t['response'],
                     selected_for_fixed_confirmation=pair['model'] == p['model'] and pair['revision'] == p['revision'])
            for role, record in [('control', c), ('trap', t)]:
                for field in ['utc', 'provider', 'off_evidence', 'response_model', 'finish_reason']:
                    e[role + '_' + field] = record.get(field)
            if e['selected_for_fixed_confirmation']:
                e.update(additional_repeat_TSP=p['additional_repeat_TSP'], strict_3_of_3=p['strict_3_of_3'])
            evidence.append(e)
        row = {'world_id': world, 'family': p['family'], 'origin': 'new_adaptive_v042', 'cohort': 'new_original_control_campaign3',
               'control_edited': False, 'paired_control_edited': False, 'source_world': sw[world],
               'control': control, 'trap': trap, 'evidence': evidence, 'stable_3_of_3_any_model': p['strict_3_of_3'], 'case_ids': {}}
        for role, case in [('control', control), ('trap', trap)]:
            cid = f'{world}__v042_{role}'; row['case_ids'][role] = cid
            new_cases.append({'case_id': cid, 'world_id': world, 'family': p['family'], 'role': role,
                              'question': case['question'], 'answer_spec': case['answer_spec'], 'source_case_id': case['case_id'],
                              'source_candidate_id': case.get('candidate_id'), 'cohort': row['cohort'], 'control_edited': False,
                              'partition': 'positivity_selected_development', 'evidence_world_id': world})
        additions.append(row)
    unresolved = []
    for w in read(OUT / 'eligibility.json')['worlds']:
        if w['world_id'] in {p['world_id'] for p in new}:
            continue
        attempts = [r for r in rows() if r['world_id'] == w['world_id'] and r['role'] == 'trap' and r['replicate'] == 0]
        answered = {str(rev): sum(r['revision'] == rev and r['status'] == 'ok' and r['grade']['outcome'] in ['correct', 'lure', 'other_incorrect'] for r in attempts) for rev in [7, 8, 9]}
        unresolved.append(dict(w, valid_semantic_answers_by_revision=answered,
                               reason='no_qualified_TSP_after_three_additional_answered_edits' if all(answered.values()) else 'incomplete_or_not_evaluable_additional_search'))
    write(OUT / 'unresolved_worlds.json', {'world_count': len(unresolved), 'worlds': unresolved})
    if additions:
        formal = copy.deepcopy(base)
        formal.update(version='0.4.2-dev', utc=R.utc_now(), parent_dataset_sha256=BASE_SHA,
                      parent_dataset_file=rel(BASE), new_campaign_protocol_sha256=sha(OUT / 'protocol.json'),
                      new_campaign_round_sha256={rel(p): sha(p) for p in (OUT / 'candidate_rounds').glob('revision*.json')},
                      worlds=copy.deepcopy(base['worlds']) + additions, cases=copy.deepcopy(base['cases']) + new_cases)
        formal.update(world_count=len(formal['worlds']), case_count=len(formal['cases']),
                      families_present=sorted({w['family'] for w in formal['worlds']}),
                      family_counts=dict(collections.Counter(w['family'] for w in formal['worlds'])),
                      cohort_counts=dict(collections.Counter(w['cohort'] for w in formal['worlds'])),
                      stable_3_of_3_any_model_worlds=sum(w['stable_3_of_3_any_model'] for w in formal['worlds']))
        assert formal['worlds'][:161] == base['worlds'] and formal['cases'][:322] == base['cases']
        assert len({w['world_id'] for w in formal['worlds']}) == formal['world_count']
        dest = ROOT / 'experiments/assets/ct_or_clear_v042_20261115/dataset.json'
        write(dest, formal)
        write(OUT / 'formal_dataset_receipt.json', {'path': rel(dest), 'sha256': sha(dest), 'preserved161_objects_equal': True,
                                                 'new_worlds': len(additions), 'worlds': formal['world_count'], 'cases': formal['case_count']})
    emit({'new_worlds': len(additions), 'unresolved': len(unresolved), 'existing161_unchanged': sha(BASE) == BASE_SHA})


def main():
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['protocol', 'preflight', 'prepare', 'round', 'confirm', 'report', 'export'])
    p.add_argument('--revision', type=int); p.add_argument('--bank'); p.add_argument('--qa'); a = p.parse_args()
    if a.action == 'protocol': protocol()
    elif a.action == 'preflight': preflight()
    elif a.action == 'prepare': prepare()
    elif a.action == 'round': round_run(a.revision, a.bank, a.qa)
    elif a.action == 'confirm': confirm()
    elif a.action == 'report': report()
    elif a.action == 'export': export()


if __name__ == '__main__':
    main()
