"""Freeze a small training-only syntax control probe before its responses."""
import copy
import hashlib
import json
from pathlib import Path

from build_ct_or_clear_adaptive_candidates_20261115 import render
from prepare_ct_or_clear_v041_9b_20261115 import anchors

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/ct_or_clear_v041_9b_causal_20261115'


def main():
    source = ROOT / '_workspace/ct_or_clear_v041_9b_causal_20261115/bundle/dataset.json'
    baseline = OUT / 'verified_remote/run/baseline/baseline.jsonl'
    dataset = json.loads(source.read_text(encoding='utf-8'))
    pairs = {}
    for line in baseline.read_text().splitlines():
        row = json.loads(line)
        pairs.setdefault(row['world_id'], {})[row['role']] = row
    selected = []
    for wid, rr in pairs.items():
        c, t = rr['control'], rr['trap']
        if c['analysis_split'] == 'train' and c['family'] == 'state_tracking' and all(r['valid'] and r['grade']['outcome'] == 'correct' for r in (c, t)):
            selected.append(wid)
    selected.sort(key=lambda wid: hashlib.sha256(('ct_or_9b_grammar_train_1115|' + wid).encode()).hexdigest())
    assert len(selected) == 7
    worlds = {w['world_id']: w for w in dataset['worlds']}
    controls = {c['world_id']: c for c in dataset['cases'] if c['role'] == 'control'}
    cases, proof = [], []
    for wid in selected:
        sw = worlds[wid]
        text, spans, query_span, operator = render(sw, 2)
        assert operator == 'center_embedded_situation_between_cue_subject_and_predicate'
        c = copy.deepcopy(controls[wid])
        c['source_case_id'] = c['case_id']
        c['case_id'] = wid + '__grammar_probe_control'
        c['experiment_scope'] = 'Train-only supplementary matched-operator control probe, not formal dataset revision'
        t = copy.deepcopy(c)
        t.update(case_id=wid + '__grammar_probe_trap', role='trap', question=text,
                 semantic_anchors=anchors(text, sw['query'], sw['facts'], sw['fact_roles'], spans, sw['cue_fact_index']))
        t['source_case_id'] = None
        t['surface_transformation'] = operator
        assert t['answer_spec'] == sw['answer_spec'] == c['answer_spec']
        for fact in sw['facts']:
            assert c['question'].count(fact) == 1, 'Formal C must retain each source fact verbatim'
        assert text.count(sw['query']) == 1 and text[query_span['start']:query_span['end']] == sw['query']
        cases.extend((c, t))
        proof.append({'world_id': wid, 'analysis_split': 'train', 'source_facts': sw['facts'],
                      'source_query': sw['query'], 'answer_spec': sw['answer_spec'], 'fact_spans': spans,
                      'prior_C_T_both_correct': True, 'no_grammar_probe_response_generated': True})
    panel = {'name': 'Qwen9B training-only matched syntax probe, 7worlds14inputs',
             'source_dataset_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
             'baseline_sha256': hashlib.sha256(baseline.read_bytes()).hexdigest(),
             'selection_rule': 'All seven native train state_tracking worlds with valid C/T both correct; no validation/evaluation selection; no answer from this probe used to choose wording.',
             'operator': 'center_embedded_situation_between_cue_subject_and_predicate',
             'intended_use': 'Additional train nuisance estimate only from newly observed both-correct pairs. New TSPs and other errors retained separately. Do not revise formal219 dataset.',
             'worlds': [copy.deepcopy(worlds[wid]) for wid in selected], 'cases': cases, 'semantic_proof': proof,
             'root_release': False, 'audit_release': False}
    path = OUT / 'proposed_grammar_panel.json'
    assert not path.exists()
    path.write_text(json.dumps(panel, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'file': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                      'worlds': selected, 'cases': len(cases)}))


if __name__ == '__main__':
    main()
