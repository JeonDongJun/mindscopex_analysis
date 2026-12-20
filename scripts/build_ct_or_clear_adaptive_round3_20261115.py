"""Freeze final-edit drafts after actual round-2 feedback: query before late cue.

All factual sentences, the query, and answer labels remain byte-identical to
the frozen original world. This is a discourse-position intervention, distinct
from the query-final syntax manipulations of rounds 1/2. No API calls.
"""
from __future__ import annotations

import collections
import copy
import hashlib
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'experiments/assets/ct_or_clear_v03_20261115/dataset.json'
PARENT=ROOT/'experiments/assets/ct_or_clear_adaptive_20261115/candidates.json'
ROUND2=ROOT/'experiments/assets/ct_or_clear_adaptive_20261115/candidates_round2.json'
OUT=ROOT/'experiments/assets/ct_or_clear_adaptive_20261115/candidates_round3.json'
FEEDBACK=ROOT/'results/ct_or_clear_adaptive_20261115/search_feedback.json'
RESPONSE=ROOT/'results/ct_or_clear_adaptive_20261115/stage_revision2/responses.jsonl'
SOURCE_SHA='07e241427bd467cae8f2c0047643cfc51cf427e1e57757ca9de07ab0fbf05f93'
PARENT_SHA='a8c9e1aa64d048e1a5dac2cbff6fda1a77b7112d487ff9b047c01a71a6ceacc2'
ROUND2_SHA='2c92847189b9177d9c8a166c5ca1b323d2022db54e7eda767caa1432983e8373'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dump(path,value):
    encoded=(json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
    if path.exists() and path.read_bytes()!=encoded:
        raise FileExistsError(f'Refusing to overwrite a differing adaptive evidence file: {path.name}')
    path.write_bytes(encoded)


def atoms(text):
    return collections.Counter(re.findall(r'(?<!\w)(?:[A-Za-z]+\d+[A-Za-z\d]*|\d+(?:\.\d+)?)(?!\w)',text))


def main():
    source_raw,parent_raw,round2_raw=SOURCE.read_bytes(),PARENT.read_bytes(),ROUND2.read_bytes()
    assert sha(source_raw)==SOURCE_SHA and sha(parent_raw)==PARENT_SHA and sha(round2_raw)==ROUND2_SHA
    bank,parent=json.loads(source_raw),json.loads(parent_raw)
    controls={c['world_id']:c for c in parent['controls']}
    previous={c['world_id']:c for c in parent['candidates'] if c['revision']==3}
    frozen_feedback=OUT.parent/'round2_feedback_for_round3.json'
    feedback_raw=frozen_feedback.read_bytes() if frozen_feedback.exists() else FEEDBACK.read_bytes()
    feedback=json.loads(feedback_raw)
    rows=[json.loads(l) for l in RESPONSE.read_text(encoding='utf-8').splitlines() if l.strip()]
    assert rows and all(r['revision']==2 for r in rows)
    evidence={}
    for family in bank['families']:
        famrows=[r for r in rows if r['family']==family]
        correct=[r for r in famrows if r.get('grade',{}).get('outcome')=='correct']
        evidence[family]={
            'outcomes':dict(collections.Counter(r.get('grade',{}).get('outcome') for r in famrows)),
            'first_two_correct_response_examples':[
                {k:r[k] for k in ['job_id','world_id','model','response','grade']} for r in correct[:2]],
        }
    candidates=[]
    for w in bank['worlds']:
        cue=w['cue_fact_index']
        other=[i for i in range(len(w['facts'])) if i!=cue]
        parts=[]
        spans=[]
        cursor=0
        for j,i in enumerate(other):
            if j:
                parts.append(' ');cursor+=1
            fact=w['facts'][i]
            spans.append({'source_fact_index':i,'fact_role':w['fact_roles'][i],
                          'start':cursor,'end':cursor+len(fact),'source_fact':fact,'rendered_fact':fact,
                          'transformation':'verbatim_fact_before_query',
                          'equivalence_argument':'This is the identical source sentence, asserted once.'})
            parts.append(fact);cursor+=len(fact)
        parts.append('\n');cursor+=1
        qspan={'start':cursor,'end':cursor+len(w['query'])}
        parts.append(w['query']);cursor+=len(w['query'])
        scaffold='\nAdditional context for the same situation: '
        parts.append(scaffold);cursor+=len(scaffold)
        fact=w['facts'][cue]
        spans.append({'source_fact_index':cue,'fact_role':w['fact_roles'][cue],
                      'start':cursor,'end':cursor+len(fact),'source_fact':fact,'rendered_fact':fact,
                      'transformation':'verbatim_cue_fact_after_query',
                      'equivalence_argument':'The identical source sentence is asserted once after the query, and explicitly belongs to the same situation. No algorithm or answer is supplied.'})
        parts.append(fact);cursor+=len(fact)
        question=''.join(parts)
        assert len(question)==cursor
        assert question[qspan['start']:qspan['end']]==w['query']
        assert question.count(w['query'])==1
        assert sorted(s['source_fact_index'] for s in spans)==list(range(len(w['facts'])))
        assert all(question[s['start']:s['end']]==s['source_fact']==s['rendered_fact'] for s in spans)
        assert atoms(question)==atoms(' '.join(w['facts'])+' '+w['query'])
        c=copy.deepcopy(previous[w['world_id']])
        c.update({'question':question,'fact_spans':spans,'query_span':qspan,
                  'surface_transformation':'query_before_final_cue_fact_discourse_position',
                  'draft_status':'ready_for_independent_semantic_review_after_actual_round2_feedback',
                  'analysis_class':'discourse_position_intervention_separate_from_query_final_syntax',
                  'question_is_final_part':False,
                  'prompt_end_semantics':'last source cue fact, not the query boundary',
                  'semantic_audit':{
                      'status':'mechanical_checks_passed_semantic_arguments_recorded',
                      'source_fact_count':len(w['facts']),'rendered_fact_count':len(spans),
                      'each_source_fact_once':True,'fact_text_byte_identical':True,
                      'query_byte_identical':True,'gold_lure_identical':True,
                      'control_byte_identical':True,'new_world_fact_added':False,
                      'numbers_and_mixed_alphanumeric_ids_multiset_identical':True,
                      'query_position_changed':True,'human_reviewed':False,
                      'note':'Question position changes. Do not pool this condition with query-final syntax when interpreting token positions or mechanism.'}})
        assert c['answer_spec']==w['answer_spec']==controls[w['world_id']]['answer_spec']
        assert question!=previous[w['world_id']]['question']
        candidates.append(c)
    assert len(candidates)==720
    if not frozen_feedback.exists():
        frozen_feedback.write_bytes(feedback_raw)
    response_evidence_path=OUT.parent/'round2_response_evidence_for_round3.json'
    dump(response_evidence_path,evidence)
    result={
        'name':'CT-OR Clear adaptive final-edit candidates','version':'0.4.0-dev-draft',
        'date':'2026-11-15','status':'candidates_not_observed_evidence_or_final_release',
        'source_dataset_sha256':SOURCE_SHA,'parent_candidate_bank_sha256':PARENT_SHA,
        'previous_round2_candidate_bank_sha256':ROUND2_SHA,
        'feedback_source':str(frozen_feedback.relative_to(ROOT)).replace('\\','/'),
        'feedback_source_sha256':sha(feedback_raw),
        'round2_raw_response_sha256':sha(RESPONSE.read_bytes()),
        'response_evidence_source':str(response_evidence_path.relative_to(ROOT)).replace('\\','/'),
        'response_evidence_sha256':sha(response_evidence_path.read_bytes()),
        'response_to_feedback':'Round2 still correctly computes successive current-base arithmetic, conditional denominators and verified-source actors, while finite-set errors do not match the designated union lure. The final edit tests whether the unchanged final cue receives undue weight when it follows the unchanged query. It does not add wrong calculations or change the requested source/quantity.',
        'separate_analysis_required':True,
        'interpretation':'This is a discourse-position intervention, not pure syntactic paraphrase. The last source fact now follows the question; prompt_end is not the question boundary. All original720worlds are development-exposed.',
        'families':bank['families'],'worlds':copy.deepcopy(bank['worlds']),
        'controls':copy.deepcopy(parent['controls']),
        'counts':{'worlds':720,'families':12,'candidates':720,'revision':3},
        'candidates':candidates,
    }
    dump(OUT,result)
    assert SOURCE.read_bytes()==source_raw and PARENT.read_bytes()==parent_raw and ROUND2.read_bytes()==round2_raw
    receipt={'path':str(OUT.relative_to(ROOT)).replace('\\','/'),'sha256':sha(OUT.read_bytes()),
             'counts':result['counts'],'fact_spans':sum(len(c['fact_spans']) for c in candidates),
             'original_bank_and_prior_candidate_files_unchanged':True,'checks':'PASS'}
    dump(OUT.parent/'round3_generation_audit.json',receipt)
    print(json.dumps(receipt,ensure_ascii=False))


if __name__=='__main__':
    main()
