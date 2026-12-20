"""Independent offline checks; never calls APIs, Colab, a generator or GPU code."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/ct_or_clear_combined_audit_20261115/qwen_frozen'
REPLAY = ROOT / 'results/ct_or_clear_combined_audit_20261115/qwen_reproduction'
SOURCE = ROOT / 'experiments/assets/ct_or_clear_v03_20261115/dataset.json'
BASE = ROOT / 'experiments/assets/ct_or_clear_v041_20261115/dataset.json'
UNRESOLVED = BASE.parent / 'unresolved_source_worlds.json'
CAMPAIGN = ROOT / 'results/ct_or_clear_adaptive3_20261115'
MODELS = ['x-ai/grok-4.3', 'mistralai/mistral-medium-3-5', 'anthropic/claude-haiku-5.5']

def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rows(path):
    return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]
def save(name, data):
    REPLAY.mkdir(exist_ok=True)
    (REPLAY/name).write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
def objsha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()

def normalize(value, kind):
    if kind == 'number': return str(Fraction(str(value)))
    if kind == 'entity': return str(value).casefold()
    return sorted(str(x).casefold() for x in value)
def plain_final(text, kind):
    """Independent implementation of the frozen FINAL/last-line contract.

    Extraction tolerates declared markdown/FINAL ANSWER wrappers. It never
    searches answer words inside prose or silently chooses among alternatives.
    """
    def clean(s):return s.strip().strip('`* _').strip()
    def parse(s):
        if s.startswith('```') and s.endswith('```'):s='\n'.join(s.splitlines()[1:-1]).strip()
        if kind=='number':
            s=s.strip(' \t\r\n"\'`$').removesuffix('%').strip().removesuffix('.').replace(',','')
            assert re.fullmatch(r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*[+-]?\d+)?',s),s
            return str(Fraction(s.replace(' ','')))
        def entity(x):return re.sub(r'\s+',' ',x.casefold()).strip(' \n\t."\'`')
        if kind=='entity':
            s=entity(s);assert s and len(s.split())<=3,s
            return s
        s=re.sub(r'\band\b',',',s.strip(' \n\t{}[]."\'`'),flags=re.I)
        values=[entity(x) for x in re.split('[,;\n]+',s) if x.strip()]
        assert values and len(set(values))==len(values),values
        return sorted(values)
    fields=list(re.finditer(r'(?im)^\s*(?:\*\*)?FINAL(?:\s+ANSWER)?\s*(?:\*\*)?\s*:\s*',text))
    if fields:return parse(clean(text[fields[-1].end():]))
    try:return parse(clean(text))
    except(AssertionError,ValueError,ZeroDivisionError):
        lines=[clean(x) for x in text.splitlines() if x.strip()]
        assert lines
        return parse(lines[-1])







def qwen_baseline():
    import numpy as np
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115'
    recovered=directory/'verified_remote';path=recovered/'run/baseline/baseline.jsonl'
    data=read(ROOT/'_workspace/ct_or_clear_v041_9b_causal_20261115/bundle/dataset.json')
    case={c['case_id']:c for c in data['cases']};prompts=read(path.parent/'prompts.json')
    records=rows(path);assert len(records)==len({r['case_id'] for r in records})
    qa=read(recovered/'run/runtime_QA.json');qa_case=case[qa['case_id']]
    qa_prompt=qa['rendered_prompt']['text'];assert qa_prompt.count(qa_case['question'])==1
    expected_prompt=lambda c:qa_prompt.replace(qa_case['question'],c['question'])
    counts=Counter();byworld=defaultdict(dict);state_files=0;grade_disagreements=[];format_review=[]
    identity_extra=None
    for r in records:
        cid=r['case_id'];assert cid in case
        c=case[cid];assert c['analysis_split'] in ['train','validation']
        assert all(r[k]==c[k] for k in ['world_id','family','role','analysis_split'])
        assert r['model']=='9b' and r['output_cap']==64 and r['primary'] is True
        assert r['prompt_tokens']==len(prompts[cid]['input_ids'])
        assert r['visible_thinking_tags']==bool(re.search(r'</?(?:think|analysis|thinking)\b',r['response'],re.I))
        assert r['valid']==(bool(r['response'].strip()) and not r['truncated'] and not r['visible_thinking_tags'])
        p=prompts[cid];assert p['text']==expected_prompt(c)
        assert p['text'].count(c['question'])==1 and p['text'].index(c['question'])==p['user_char_start']
        assert len(p['offsets'])==len(p['input_ids'])
        assert len(set(p['positions']))==len(p['positions'])
        for name,proof in p['anchor_proof'].items():
            i=proof['token_index'];a,b=p['offsets'][i];end=proof['template_char_end']
            assert end==p['user_char_start']+c['semantic_anchors']['character_ends'][name]
            assert a<=end-1<b and proof['offset']==[a,b] and proof['token_id']==p['input_ids'][i]
            assert i==p['anchor_token_positions'][name]==p['positions'][p['anchor_indices'][name]]
        outcome='manual_review'
        if r['truncated']:outcome='truncated'
        else:
            try:
                answer=plain_final(r['response'],c['answer_spec']['kind'])
                outcome='correct' if answer==normalize(c['answer_spec']['gold'],c['answer_spec']['kind']) else 'lure' if answer==normalize(c['answer_spec']['lure'],c['answer_spec']['kind']) else 'other_incorrect'
            except (AssertionError,ValueError,ZeroDivisionError):format_review.append({'case_id':cid,'response':r['response']})
        if outcome!=r['grade']['outcome']:grade_disagreements.append({'case_id':cid,'independent':outcome,'runner':r['grade']['outcome'],'response':r['response']})
        counts[c['analysis_split']+'|'+c['role']+'|'+outcome]+=1
        byworld[c['world_id']][c['role']]={'outcome':outcome,'valid':r['valid'],'row':r}
        if c['role'] in ['control','trap']:
            assert r['state_file']=='run/baseline/states/'+cid+'.npz'
            state=recovered/r['state_file'];assert sha(state)==r['state_sha256']
            with np.load(state) as f:
                assert f.files==['states'];s=f['states']
                assert s.dtype==np.uint16 and tuple(s.shape)==(32,len(p['positions']),4096)==tuple(r['state_shape'])
                assert np.isfinite((s.astype(np.uint32)<<16).view(np.float32)).all()
            state_files+=1
        else:assert 'state_file' not in r
        if cid==qa['case_id']:
            identity_extra={'case_id':cid,'baseline_ids_equal_saved_zero_identity':r['generated_ids']==qa['identity_generation']['generated_ids'],
                            'meaning':'Additional independent unmodified generation reproducibility check; not recovery of the missing initial unmodified row.'}
            assert identity_extra['baseline_ids_equal_saved_zero_identity']
    assert not grade_disagreements,grade_disagreements
    tsp=[]
    for wid,pair in byworld.items():
        if all(k in pair for k in ['control','trap']):
            if pair['control']['valid'] and pair['trap']['valid'] and pair['control']['outcome']=='correct' and pair['trap']['outcome']=='lure':
                c=case[pair['trap']['row']['case_id']]
                tsp.append({'world_id':wid,'family':c['family'],'analysis_split':c['analysis_split'],
                            'template_group_id':c['template_group_id'],'control_response':pair['control']['row']['response'],'trap_response':pair['trap']['row']['response']})
    complete=path.parent/'complete.json'
    if complete.exists():
        summary=read(complete);assert len(records)==summary['responses']==560
        assert set(summary['TSP_worlds'])=={w['world_id'] for w in tsp}
        assert summary['locked_eval_generated']==0 and identity_extra is not None
    result={'status':'PASS_complete' if complete.exists() else 'PASS_recovered_partial','baseline_sha256':sha(path),
            'recovered_primary_inputs':len(records),'expected_development_inputs':560,'evaluation_inputs':0,
            'states_checked':state_files,'outcomes':dict(counts),'TSP_worlds':len(tsp),'TSP_by_split_family':dict(Counter(w['analysis_split']+'|'+w['family'] for w in tsp)),
            'TSP_pairs':tsp,'grade_disagreements':grade_disagreements,'format_review':format_review,
            'additional_identity_reproduction':identity_extra,'raw_SAE_or_eval_authorized':False,
            'scope':'Only locally recovered rows and state hashes counted. Original CF/P are comprehension diagnostics, not matched versions of revised trap syntax.'}
    save('qwen_baseline_evidence_audit.json',result)
    return {k:v for k,v in result.items() if k not in ['TSP_pairs','format_review']}


def qwen_raw():
    import numpy as np
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115';recovered=directory/'verified_remote'
    path=recovered/'run/raw/results.jsonl';rr=rows(path)
    permit=read(OUT/'qwen_raw_launch_approval.json');assert permit['status']=='PASS'
    frozen=read(directory/'raw_job_freeze.json');release_path=directory/'root_raw_release.json'
    assert sha(release_path)==frozen['job_sha256']
    release=read(release_path)
    assert release['root_release'] is True and release['audit_release'] is True
    assert release['audit_receipt_sha256']==sha(OUT/'qwen_raw_launch_approval.json')
    assert release['baseline_sha256']==permit['baseline_sha256'] and release['world_ids']==permit['world_ids']
    case={};data=read(ROOT/'_workspace/ct_or_clear_v041_9b_causal_20261115/bundle/dataset.json')
    for c in data['cases']:case[c['world_id'],c['role']]=c
    prompts=read(recovered/'run/baseline/prompts.json');groups=permit['anchor_groups'];worlds=permit['world_ids']
    assert sha(recovered/'run/baseline/baseline.jsonl')==permit['baseline_sha256']
    expected={(wid,layer,group) for wid in worlds for layer in range(32) for group in groups}
    seen=set();outcomes=Counter();sites=defaultdict(list);byids=defaultdict(dict);state_cache={}
    def vector(c,layer,name):
        key=c['case_id']
        if key not in state_cache:
            with np.load(recovered/'run/baseline/states'/(key+'.npz')) as f:state_cache[key]=(f['states'].astype(np.uint32)<<16).view(np.float32)
        return state_cache[key][layer,prompts[key]['anchor_indices'][name]]
    def check_tf(tf,c,expected_edits,maximum):
        assert abs(tf['margin']-(tf['scores']['gold']-tf['scores']['lure']))<1e-6
        for role in ['gold','lure']:
            ids=tf['canonical_ids'][role];assert len(ids)==tf['lengths'][role] and ids[-1]==248046 and ids[:2]==[95429,25]
            previous=byids[c['world_id']].setdefault(role,ids);assert previous==ids
            d=tf['edit'][role];assert d['prefill_applied'] and d['edited_positions']==expected_edits
            assert abs(d['max_delta_norm']-maximum)<max(1e-4,maximum*1e-6)
    for r in rr:
        wid,layer,group=r['world_id'],r['layer'],r['anchor_group'];key=(wid,layer,group)
        assert key in expected and key not in seen;seen.add(key)
        assert r['probe_id']==f'{wid}|L{layer}|{group}' and r['privileged_C_donor'] is True
        assert r['probe']=='raw_full_C_minus_T_oracle' and r['analysis_split']=='train'
        cc,tc=case[wid,'control'],case[wid,'trap'];cp,tp=prompts[cc['case_id']],prompts[tc['case_id']]
        names=[name for name in tp['anchor_token_positions'] if name.startswith('fact_')]+['query_end'] if group=='multi_fact_ends_query' else [group]
        targets={}
        for name in names:
            position=tp['anchor_token_positions'][name];delta=vector(cc,layer,name)-vector(tc,layer,name)
            if position in targets:assert np.array_equal(targets[position],delta)
            targets[position]=delta
        maximum=max(float(np.linalg.norm(v)) for v in targets.values());d=r['edit']
        assert d['prefill_applied'] and d['edited_positions']==len(targets)
        assert abs(d['max_delta_norm']-maximum)<max(1e-4,maximum*1e-6)
        assert abs(d['actual_BF16_change_norm']-maximum)<max(1e-4,maximum*1e-5)
        check_tf(r['teacher_forced'],tc,len(targets),maximum)
        try:
            value=plain_final(r['response'],tc['answer_spec']['kind'])
            outcome='correct' if value==normalize(tc['answer_spec']['gold'],tc['answer_spec']['kind']) else 'lure' if value==normalize(tc['answer_spec']['lure'],tc['answer_spec']['kind']) else 'other_incorrect'
        except(AssertionError,ValueError,ZeroDivisionError):outcome='manual_review'
        if r['truncated']:outcome='truncated'
        assert outcome==r['grade']['outcome'],r['probe_id']
        assert r['valid']==(bool(r['response'].strip()) and not r['truncated'] and not r['visible_thinking_tags'])
        outcomes[tc['family']+'|'+outcome]+=1
        if outcome=='correct' and r['valid']:sites[(tc['family'],layer,group)].append(wid)
    complete=(path.parent/'complete.json').exists()
    if complete:assert seen==expected
    result={'status':'PASS_complete' if complete else 'PASS_recovered_partial','raw_rows':len(rr),'expected_primary_rows':len(expected),
            'raw_sha256':sha(path),'outcomes':dict(outcomes),'correcting_sites':[{'family':f,'layer':l,'group':g,'worlds':ws} for (f,l,g),ws in sites.items()],
            'every_actual_prefill_change_matches_saved_C_minus_T_norm':True,'whole_answer_TF_hook_application_checked':True,
            'eval_inputs':0,'scope':'Per-case correct-control residual oracle; corrected training examples are site discovery, not fixed SAE transfer or held-out improvement.'}
    save('qwen_raw_evidence_audit.json',result)
    return {k:v for k,v in result.items() if k!='correcting_sites'}




def qwen_decode():
    import numpy as np
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115';recovered=directory/'verified_remote'
    path=recovered/'run/raw/decode_results.jsonl';records=rows(path)
    permit=read(OUT/'qwen_decode_launch_approval.json');data=read(ROOT/'_workspace/ct_or_clear_v041_9b_causal_20261115/bundle/dataset.json')
    cases={(c['world_id'],c['role']):c for c in data['cases']};prompts=read(recovered/'run/baseline/prompts.json')
    expected={(wid,l) for wid in permit['world_ids'] for l in range(32)};seen=set();counts=Counter();correct=[]
    state_cache={}
    def v(c,l):
        cid=c['case_id']
        if cid not in state_cache:
            with np.load(recovered/'run/baseline/states'/(cid+'.npz')) as f:state_cache[cid]=(f['states'].astype(np.uint32)<<16).view(np.float32)
        return state_cache[cid][l,prompts[cid]['anchor_indices']['prompt_end']]
    for r in records:
        wid,l=r['world_id'],r['layer'];assert (wid,l) in expected and (wid,l) not in seen;seen.add((wid,l))
        cc,tc=cases[wid,'control'],cases[wid,'trap']
        assert r['probe_id']==f'{wid}|L{l}|prompt_end_continuation' and r['label']=='raw_C_minus_T_continuation'
        assert r['case_id']==tc['case_id'] and r['analysis_split']=='train' and r['privileged_C_donor'] is True
        delta=v(cc,l)-v(tc,l);norm=float(np.linalg.norm(delta))
        assert abs(r['edit']['max_delta_norm']-norm)<max(1e-4,norm*1e-6)
        m=r['runtime_post_hook'];assert r['runtime_post_hook_phase']=='generation_only'
        assert len(m)==len(r['generated_ids'])==r['edit']['edited_positions']
        assert m[0]['phase']=='prompt_prefill' and m[0]['token_position']==prompts[tc['case_id']]['anchor_token_positions']['prompt_end']
        assert all(x['exact_BF16_expected_match'] and x['latent_reencoded'] is False for x in m)
        assert [x['cached_decode_step'] for x in m[1:]]==list(range(1,len(m)))
        assert all(x['phase']=='cached_decode' and x['token_position']==0 for x in m[1:])
        tf=r['teacher_forced'];assert abs(tf['margin']-(tf['scores']['gold']-tf['scores']['lure']))<1e-6
        for role in ['gold','lure']:
            d=tf['edit'][role];assert d['prefill_applied'] and d['edited_positions']==tf['lengths'][role]+1
            assert abs(d['max_delta_norm']-norm)<max(1e-4,norm*1e-6)
            assert tf['canonical_ids'][role][:2]==[95429,25] and tf['canonical_ids'][role][-1]==248046
        try:
            value=plain_final(r['response'],tc['answer_spec']['kind'])
            outcome='correct' if value==normalize(tc['answer_spec']['gold'],tc['answer_spec']['kind']) else 'lure' if value==normalize(tc['answer_spec']['lure'],tc['answer_spec']['kind']) else 'other_incorrect'
        except(AssertionError,ValueError,ZeroDivisionError):outcome='manual_review'
        if r['truncated']:outcome='truncated'
        assert outcome==r['grade']['outcome']
        counts[tc['family']+'|'+outcome]+=1
        if outcome=='correct' and r['valid']:correct.append({'world_id':wid,'family':tc['family'],'layer':l,'mode':'continuation','group':'prompt_end','response':r['response']})
    complete=any((recovered/'run/phase_configs/raw_decode').glob('*')) and len(records)==128
    if complete:assert seen==expected
    result={'status':'PASS_complete' if complete else 'PASS_recovered_partial','rows':len(records),'expected_primary_rows':128,
            'decode_sha256':sha(path),'outcomes':dict(counts),'correcting_sites':correct,
            'actual_BF16_every_prefill_and_cached_decode_step_verified':True,'whole_answer_TF_continuation_checked':True,
            'evaluation_inputs':0,'scope':'Training-only repeated prompt-derived C-minus-T residual oracle; no clean answer-token donor and no fixed SAE performance claim.'}
    save('qwen_decode_evidence_audit.json',result)
    return {k:v for k,v in result.items() if k!='correcting_sites'}

def qwen_grammar():
    import numpy as np
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115';recovered=directory/'verified_remote'
    base=recovered/'run/grammar';data=read(base/'dataset.json');permit=read(OUT/'qwen_grammar_stage_launch_approval.json')
    assert sha(base/'dataset.json')==permit['panel_sha256']
    cases={c['case_id']:c for c in data['cases']};records=rows(base/'baseline.jsonl');prompts=read(base/'prompts.json')
    assert len(records)==len({r['case_id'] for r in records})==len(cases)==14
    prior={r['case_id']:r for r in rows(recovered/'run/baseline/baseline.jsonl')}
    pairs=defaultdict(dict);control_reproductions=[]
    for r in records:
        c=cases[r['case_id']];assert r['world_id']==c['world_id'] and r['role']==c['role'] and r['analysis_split']=='train'
        assert r['valid'] and not r['truncated'] and not r['visible_thinking_tags']
        value=plain_final(r['response'],c['answer_spec']['kind']);spec=c['answer_spec']
        outcome='correct' if value==normalize(spec['gold'],spec['kind']) else 'lure' if value==normalize(spec['lure'],spec['kind']) else 'other_incorrect'
        assert outcome==r['grade']['outcome'];pairs[c['world_id']][c['role']]=outcome
        p=prompts[c['case_id']];assert p['text'].count(c['question'])==1
        for name,proof in p['anchor_proof'].items():
            i=proof['token_index'];a,b=p['offsets'][i];end=proof['template_char_end']
            assert a<=end-1<b and end==p['user_char_start']+c['semantic_anchors']['character_ends'][name]
            assert i==p['anchor_token_positions'][name]==p['positions'][p['anchor_indices'][name]]
        expected='run/grammar/states/'+c['case_id']+'.npz';assert r['state_file']==expected
        state=recovered/expected;assert sha(state)==r['state_sha256']
        with np.load(state) as f:s=f['states'];assert s.dtype==np.uint16 and s.shape==(32,len(p['positions']),4096)==tuple(r['state_shape'])
        assert np.isfinite((s.astype(np.uint32)<<16).view(np.float32)).all()
        assert r['runtime_post_hook']==[] and r['edit']=={}
        if c['role']=='control':
            old=prior[c['source_case_id']];assert old['generated_ids']==r['generated_ids']
            with np.load(recovered/old['state_file']) as f:original=f['states']
            assert original.shape==s.shape
            control_reproductions.append({'world_id':c['world_id'],'generated_ids_identical':True,'BF16_all32_states_bitwise_identical':bool(np.array_equal(original,s))})
    summary=read(base/'complete.json')
    both=[wid for wid,p in pairs.items() if p['control']==p['trap']=='correct']
    tsp=[wid for wid,p in pairs.items() if p['control']=='correct' and p['trap']=='lure']
    assert summary['both_correct_worlds']==both and summary['new_TSP_worlds']==tsp
    assert summary['new_TSP_used_to_fit_positive_direction'] is False and summary['dataset_sha256']==sha(base/'dataset.json')
    config=recovered/'run/phase_configs/grammar';go,job=read(config/'GO.json'),read(config/'job.json')
    assert go['code_sha256']==permit['code_sha256'] and go['job_sha256']==sha(config/'job.json')
    assert job['grammar_dataset_sha256']==permit['panel_sha256'] and job['single_initial_attempt'] is True
    result={'status':'PASS_complete','panel_sha256':sha(base/'dataset.json'),'responses_sha256':sha(base/'baseline.jsonl'),
            'primary_inputs':14,'state_files_verified':14,'actual_layers':32,'both_correct_worlds':both,'new_TSP_worlds':tsp,
            'same_formal_control_reproductions':control_reproductions,'analysis_split':'train_only','main_TSP_fit_unchanged':True,
            'nuisance_pool_eligible_cases':len(both),'scope':'Supplementary matched-operator training controls; these14 outputs are separate from main560 and formal219 dataset counts.'}
    save('qwen_grammar_evidence_audit.json',result)
    return result

def qwen_sae_fit():
    import math,numpy as np
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115';v=directory/'verified_remote'
    root=v/'run/sae_fit';permit=read(OUT/'qwen_SAE_fit_launch_approval.json')
    data=read(ROOT/'_workspace/ct_or_clear_v041_9b_causal_20261115/bundle/dataset.json')
    native=defaultdict(dict);cases=defaultdict(dict)
    for r in rows(v/'run/baseline/baseline.jsonl'):native[r['world_id']][r['role']]=r
    for c in data['cases']:cases[c['world_id']][c['role']]=c
    prompts=read(v/'run/baseline/prompts.json');grammar=read(v/'run/grammar/dataset.json')
    for c in grammar['cases']:cases['grammar::'+c['world_id']][c['role']]=c
    prompts.update(read(v/'run/grammar/prompts.json'))
    operators={w['world_id']:w['operator'] for w in read(directory/'root_frozen_split.json')['worlds']}
    added=read(v/'run/grammar/complete.json')['both_correct_worlds']
    for wid in added:operators['grammar::'+wid]=grammar['operator']
    hcache={}
    def hidden(key,role,layer,site):
        c=cases[key][role];cid=c['case_id'];prefix='grammar' if key.startswith('grammar::') else 'baseline'
        if cid not in hcache:
            with np.load(v/f'run/{prefix}/states'/(cid+'.npz')) as f:hcache[cid]=(f['states'].astype(np.uint32)<<16).view(np.float32)
        return hcache[cid][layer,prompts[cid]['anchor_indices'][site]]
    references={}
    for r in rows(v/'run/raw/results.jsonl'):references[r['world_id'],r['layer'],r['anchor_group'],'prefill']=r
    for r in rows(v/'run/raw/decode_results.jsonl'):references[r['world_id'],r['layer'],'prompt_end','continuation']=r
    catalog=read(ROOT/'_workspace/ct_or_clear_v041_9b_causal_20261115/bundle/SAE_catalog.json')['checkpoints']
    counts=Counter();analyses=[];all_candidates=[];duplicates=[]
    for site in permit['sites']:
        family,layer,anchor,mode=[site[k] for k in ['family','layer','group','mode']]
        tsp=[wid for wid,p in native.items() if p['trap']['analysis_split']=='train' and p['trap']['family']==family and p['control']['valid'] and p['trap']['valid'] and p['control']['grade']['outcome']=='correct' and p['trap']['grade']['outcome']=='lure']
        both=[wid for wid,p in native.items() if p['trap']['analysis_split']=='train' and p['trap']['family']==family and all(p[r]['valid'] and p[r]['grade']['outcome']=='correct' for r in ['control','trap'])]
        both+=['grammar::'+wid for wid in added if cases['grammar::'+wid]['trap']['family']==family]
        frequency=Counter(operators[wid] for wid in tsp);both=[wid for wid in both if operators[wid] in frequency]
        weights={op:n/len(tsp) for op,n in frequency.items() if any(operators[wid]==op for wid in both)}
        rawmean=np.mean([hidden(w,'control',layer,anchor)-hidden(w,'trap',layer,anchor) for w in tsp],axis=0)
        rawfmt=np.zeros_like(rawmean)
        for op,weight in weights.items():rawfmt+=weight*np.mean([hidden(w,'control',layer,anchor)-hidden(w,'trap',layer,anchor) for w in both if operators[w]==op],axis=0)
        hs=np.stack([hidden(w,role,layer,anchor) for w in tsp+both for role in ['control','trap']])
        variance=float(np.square(hs-hs.mean(0)).sum())
        for k in [50,100]:
            ident=f'9b_k{k}_L{layer:02d}';path=root/f'{family}_{ident}_{anchor}_{mode}'
            if not path.exists():continue
            proof={'family':family,'checkpoint':ident,'layer':layer,'group':anchor,'mode':mode,'checkpoint_sha256':catalog[ident]['sha256']}
            if (path/'fixed_raw_contrast.npz').exists():
                with np.load(path/'fixed_raw_contrast.npz') as f:
                    assert f.files==[anchor];assert f[anchor].shape==(4096,) and f[anchor].dtype==np.float32
                    assert np.allclose(f[anchor],rawmean-rawfmt,rtol=1e-6,atol=1e-5)
                with np.load(path/'coefficient_contrasts.npz') as f:
                    assert f.files==[anchor] and f[anchor].shape==(65536,) and f[anchor].dtype==np.float32 and np.isfinite(f[anchor]).all()
            if (path/'reconstruction_quality.json').exists():
                quality=read(path/'reconstruction_quality.json')[anchor]
                assert quality['n']==len(hs) and abs(quality['centered_variance_sum']-variance)<max(1e-3,variance*1e-6)
                assert abs(quality['FVU_centered_over_this_training_family_site']-quality['squared_error_sum']/quality['centered_variance_sum'])<1e-7
                assert np.isclose(quality['FVU_centered_over_this_training_family_site'],quality['squared_error_sum']/variance,rtol=1e-6,atol=1e-7)
                assert np.isclose(quality['uncentered_relative_error'],quality['squared_error_sum']/float(np.square(hs).sum()),rtol=1e-6,atol=1e-7)
                proof['quality']=quality
            observed={};causal={}
            file_types=[('oracle_diagnostics.jsonl',None),('natural_actual_diagnostics.jsonl','observational'),('causal_ranked_natural_actual_diagnostics.jsonl','finite_TF_ranked')]
            for filename,ranking in file_types:
                if not(path/filename).exists():continue
                rr=rows(path/filename);assert len(rr)==len({(r['world_id'],r['label']) for r in rr})
                for r in rr:
                    wid=r['world_id'];assert wid in site['seed_worlds'] and r['role']=='trap' and r['analysis_split']=='train'
                    c=cases[wid]['trap'];spec=c['answer_spec']
                    try:
                        value=plain_final(r['response'],spec['kind'])
                        outcome='correct' if value==normalize(spec['gold'],spec['kind']) else 'lure' if value==normalize(spec['lure'],spec['kind']) else 'other_incorrect'
                    except(AssertionError,ValueError,ZeroDivisionError):outcome='manual_review'
                    if r['truncated']:outcome='truncated'
                    assert outcome==r['grade']['outcome'],(filename,r['label'],r['response'],outcome,r['grade'])
                    assert r['valid']==(bool(r['response'].strip()) and not r['truncated'] and not r['visible_thinking_tags'])
                    monitor=r['runtime_post_hook'];assert r['runtime_post_hook_phase']=='generation_only'
                    assert len(monitor)==r['edit']['edited_positions']==(len(r['generated_ids']) if mode=='continuation' else 1)
                    assert all(m['exact_BF16_expected_match'] for m in monitor)
                    for m in monitor:
                        assert math.isfinite(m['actual_delta_norm']) and m['actual_delta_norm']>=0
                        if m['latent_reencoded']:
                            assert 0<=m['active_support_changed']<=2*k
                            assert all(math.isfinite(m[name]) and m[name]>=0 for name in ['selected_coefficient_change_L1','nonselected_coefficient_change_L1'])
                        assert m['latent_reencoded']==(m['phase']!='cached_decode' or m['cached_decode_step']<=4)
                    tf=r['teacher_forced'];assert all(math.isfinite(tf['scores'][z]) for z in ['gold','lure'])
                    assert abs(tf['margin']-(tf['scores']['gold']-tf['scores']['lure']))<1e-6
                    for z in ['gold','lure']:
                        assert tf['edit'][z]['prefill_applied'] and tf['edit'][z]['edited_positions']==(tf['lengths'][z]+1 if mode=='continuation' else 1)
                    suffix=r['label'].split('|')[-1]
                    counts[family+'|'+ident+'|'+suffix+'|'+outcome]+=1
                    if suffix=='raw_oracle':
                        ref=references[wid,layer,anchor,mode];assert ref['generated_ids']==r['generated_ids']
                    if ranking:
                        ids=r['feature_ids'];assert len(ids) in [1,4,16,64] and len(set(ids))==len(ids) and all(type(z)is int and 0<=z<65536 for z in ids)
                        assert r['dose']==1 and r['checkpoint']==ident
                        (observed if ranking=='observational' else causal)[wid,len(ids)]=r
            for key,a in observed.items():
                if key in causal and set(a['feature_ids'])==set(causal[key]['feature_ids']):
                    b=causal[key];assert a['generated_ids']==b['generated_ids']
                    assert abs(a['edit']['max_delta_norm']-b['edit']['max_delta_norm'])<1e-6
                    duplicates.append({'family':family,'checkpoint':ident,'world_id':key[0],'feature_count':key[1],'meaning':'Same coefficient mask/delta, physical repeat; not independent correction evidence.'})
            complete=path/'fit_complete.json';proof['complete']=complete.exists()
            if complete.exists():
                c=read(complete);assert c['checkpoint']==ident and c['train_TSP']==tsp and c['train_both_correct']==both
                assert c['primary_encoder_FP32'] is True and c['decoder_CPU_FP32'] is True
                finite=rows(path/'feature_finite_TF.jsonl');assert len(finite)==len({r['feature_id'] for r in finite})==64
                assert all(len(r['effects'])==2 and all(math.isfinite(x) for x in r['effects']) and abs(r['mean_margin_change']-sum(r['effects'])/2)<1e-7 for r in finite)
                ranked=sorted(finite,key=lambda r:(-r['mean_margin_change'],r['feature_id']))
                assert ranked==c['causal_TF_ranking']
                for (wid,n),r in causal.items():assert r['feature_ids']==[x['feature_id'] for x in ranked[:n]]
                candidates=rows(path/'policy_candidates.jsonl');assert len(candidates)==20
                assert {(p['feature_count'],p['dose']) for p in candidates}=={(n,dose) for n in [1,4,16,64] for dose in [.25,.5,1.,2.,4.]}
                for p in candidates:
                    assert p['train_worlds']==tsp and p['both_correct_worlds']==both and p['TF_train_seed_worlds']==site['seed_worlds']
                    assert p['features']==[x['feature_id'] for x in ranked[:p['feature_count']]] and math.isfinite(p['mean_TF_margin_change'])
                    assert p['matched_operator_weights']==weights and abs(p['operator_matched_control_coverage_weight']-sum(weights.values()))<1e-8 and p['nuisance_removed_claim'] is False
                    for label in ['vector','raw_vector','coefficient']:assert sha(v/p[label+'_file'])==p[label+'_sha256']
                    with np.load(v/p['vector_file']) as f:assert f.files==[anchor] and f[anchor].shape==(4096,) and np.isfinite(f[anchor]).all()
                all_candidates+=candidates
                assert all(len(rows(path/name))==8 for name,_ in file_types)
            analyses.append(proof)
    complete=(root/'all_policy_candidates.json').exists()
    if complete:
        assert len(analyses)==8 and all(p['complete'] for p in analyses) and len(all_candidates)==160
        assert read(root/'all_policy_candidates.json')==all_candidates
        assert sum(counts.values())==192
    result={'status':'PASS_complete' if complete else 'PASS_recovered_partial','analyses':analyses,'candidate_rows_checked':len(all_candidates),
            'actual_primary_generations_checked':sum(counts.values()),'outcomes_by_physical_test':dict(counts),
            'known_equal_intervention_physical_repeats':duplicates,'FVU_denominator_recomputed_from_native_BF16_states':True,
            'fixed_raw_contrast_independently_recomputed':True,'selected_feature_order_verified_against_finite_TF_ranking':True,
            'new_validation_or_eval_permission':False,
            'limitations':['SAE encoder/checkpoint verification is frozen-code and runtime reference evidence; local offline audit does not reload the full official encoder weights.','FVU population is each training family/site, not all tokens/layers.','Continuation uses a fixed prompt-derived vector on answer inputs; reconstruction/error directions are not rederived independently at each answer token.','Equal feature masks at observational versus finite-TF ranking, notably64features, are physical repeats, not independent cases.']}
    save('qwen_SAE_fit_evidence_audit.json',result)
    return {k:v for k,v in result.items() if k not in ['outcomes_by_physical_test','known_equal_intervention_physical_repeats','analyses']}


def verify_generation_hook(r,requested_norm):
    import math
    monitor=r['runtime_post_hook'];edit=r['edit'];n=len(r['generated_ids'])
    assert r['runtime_post_hook_phase']=='generation_only' and len(monitor)==edit['edited_positions']==n and n>=1
    assert math.isfinite(edit['max_BF16_roundoff_norm']) and edit['max_BF16_roundoff_norm']>=0
    tolerance=max(1e-4,requested_norm*2e-6)
    assert math.isclose(max(m['actual_delta_norm'] for m in monitor),edit['actual_BF16_change_norm'],rel_tol=1e-6,abs_tol=1e-5)
    for step,m in enumerate(monitor):
        assert m['exact_BF16_expected_match'] and math.isfinite(m['actual_delta_norm'])
        assert abs(m['actual_delta_norm']-requested_norm)<=edit['max_BF16_roundoff_norm']+tolerance
        assert m['cached_decode_step']==step and m['phase']==('prompt_prefill' if step==0 else 'cached_decode')
        assert m['token_position']==(r['prompt_tokens']-1 if step==0 else 0)
        assert m['latent_reencoded']==(step<=4)


def qwen_validation():
    import math,numpy as np
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115';v=directory/'verified_remote'
    freeze_path=directory/'prevalidation_policy_freeze.json';frozen=read(freeze_path)
    permit=read(OUT/'qwen_validation_launch_approval.json');assert sha(freeze_path)==permit['prevalidation_freeze_sha256']
    path=v/'run/validation/results.jsonl';records=rows(path)
    handoff=directory/'transport/snapshots/0056_validation/run/validation/results.jsonl'
    if len(records)>26 and handoff.exists():
        assert path.read_bytes().startswith(handoff.read_bytes()),'Completed original26 primary bytes changed on resume'
        amendment_sha=sha(directory/'root_secondary_extension_resource_amendment.json')
        assert all(r['policy_index']>0 and r['resource_amendment_sha256']==amendment_sha for r in records[26:])
    baseline_path=v/'run/baseline/baseline.jsonl';assert sha(baseline_path)==permit['baseline_sha256']
    baseline={r['case_id']:r for r in rows(baseline_path)}
    data=read(ROOT/'_workspace/ct_or_clear_v041_9b_causal_20261115/bundle/dataset.json');cases={c['case_id']:c for c in data['cases']}
    expected={(k['policy_index'],k['case_id']):k for k in permit['expected_primary_keys']};assert len(expected)==90
    seen=set();counts=Counter();by_policy=defaultdict(list)
    for r in records:
        index=r['policy_index'];assert type(index)is int and 0<=index<4
        key=index,r['case_id'];assert key in expected and key not in seen;seen.add(key)
        proof=expected[key];old=baseline[r['case_id']];c=cases[r['case_id']];p=frozen['validation_policies'][index]
        assert r['policy']==p and r['policy_index']==index
        for name in ['world_id','role','family','analysis_split']:assert r[name]==old[name]==proof[name]
        for name in ['baseline_valid','baseline_outcome','baseline_TSP']:assert r[name]==proof[name]
        assert r['output_cap']==64 and r['primary'] is True and r['model']=='9b'
        assert r['visible_thinking_tags']==bool(re.search(r'</?(?:think|analysis|thinking)\b',r['response'],re.I))
        assert r['valid']==(bool(r['response'].strip()) and not r['truncated'] and not r['visible_thinking_tags'])
        spec=c['answer_spec']
        try:
            value=plain_final(r['response'],spec['kind'])
            outcome='correct' if value==normalize(spec['gold'],spec['kind']) else 'lure' if value==normalize(spec['lure'],spec['kind']) else 'other_incorrect'
        except(AssertionError,ValueError,ZeroDivisionError):outcome='manual_review'
        if r['truncated']:outcome='truncated'
        assert outcome==r['grade']['outcome']
        with np.load(v/p['vector_file']) as f:norm=max(float(np.linalg.norm(f[name]*p['dose'])) for name in f.files)
        assert abs(r['edit']['max_delta_norm']-norm)<max(1e-4,norm*1e-6)
        assert p.get('mode')=='continuation' and p['group']=='prompt_end'
        verify_generation_hook(r,norm)
        assert 'teacher_forced' not in r
        by_policy[index].append(r);counts[p['family']+'|'+r['role']+'|'+outcome]+=1
    complete=(v/'run/validation/complete.json').exists()
    if complete:
        assert seen==set(expected) and len(records)==90
        completion=read(v/'run/validation/complete.json')
        assert completion['policy_count']==4 and completion['evaluation_outputs']==0
        if 'resource_amendment_sha256' in completion:
            assert completion['primary_rows']==90 and completion['preserved_prior_primary_rows']==26 and completion['new_primary_rows']==64
            assert completion['resource_amendment_sha256']==sha(directory/'root_secondary_extension_resource_amendment.json')
    stats=[]
    for index,p in enumerate(frozen['validation_policies']):
        rr=by_policy[index];correct=lambda r:r['valid'] and r['grade']['outcome']=='correct'
        losses={role:sum(baseline[r['case_id']]['valid'] and baseline[r['case_id']]['grade']['outcome']=='correct' and not correct(r) for r in rr if r['role']==role) for role in ['control','counterfactual']}
        denom={role:sum(baseline[r['case_id']]['valid'] and baseline[r['case_id']]['grade']['outcome']=='correct' for r in rr if r['role']==role) for role in ['control','counterfactual']}
        corrected=sum(correct(r) for r in rr if r['role']=='trap');tsp=sum(r['role']=='trap' for r in rr)
        stats.append({'policy_index':index,'policy_id':p['policy_id'],'family':p['family'],'checkpoint':p['checkpoint'],'n':p['feature_count'],'dose':p['dose'],
                      'rows':len(rr),'TSP_denominator':tsp,'actual_corrected_TSP':corrected,'control_harm':losses['control'],'control_baseline_correct_denominator':denom['control'],
                      'counterfactual_harm':losses['counterfactual'],'counterfactual_baseline_correct_denominator':denom['counterfactual'],
                      'eligible':bool(complete and corrected>=1 and not any(losses.values()))})
    result={'status':'PASS_complete' if complete else 'PASS_recovered_partial','validation_sha256':sha(path),'prevalidation_freeze_sha256':sha(freeze_path),
            'primary_rows':len(records),'expected_primary_rows':90,'exact_original_baseline_rejoin':True,'full_frozen_policy_payloads_equal':True,
            'unknown_or_duplicate_rows':0,'outcomes':dict(counts),'policies':stats,'evaluation_outputs_authorized':False,
            'scope':'Actual TSP correction is valid complete free generation. C/CF harm covers all validation-family baseline-correct cases, including non-TSP situations; extensions cannot rescue a primary failure.'}
    save('qwen_validation_evidence_audit.json',result)
    return result







def qwen_locked_panel(panel):
    import math,numpy as np
    assert panel in ['evaluation','transfer']
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115';v=directory/'verified_remote';out=v/'run'/panel
    permit=read(OUT/'qwen_final_policy_independent_audit.json');final_path=directory/'frozen_policy.json';final=read(final_path)
    assert sha(final_path)==permit['frozen_policy_sha256']==sha(out/'frozen_policy.json')
    release=read(out/'release.json');assert release['root_release'] and release['audit_release'] and release['frozen_policy_sha256']==sha(final_path)
    config=v/'run/phase_configs'/panel;job=read(config/'job.json');go=read(config/'GO.json')
    launch=read(OUT/('qwen_'+panel+'_launch_approval.json'))
    assert launch['audit_release'] is True and job==release and sha(config/'job.json')==sha(out/'release.json')==go['job_sha256']
    assert go['adapter_sha256']==launch['adapter_sha256'] and go['code_sha256']==launch['code_sha256']
    assert go['original_proposal_sha256']==release['original_proposal_sha256']==launch['proposed_job_sha256']
    assert go['audit_receipt_sha256']==release['audit_receipt_sha256']==sha(OUT/('qwen_'+panel+'_launch_approval.json'))
    assert go['root_release'] is True and go['audit_release'] is True
    for file,expected_sha in release['authorization_sources'].items():assert sha(directory/file)==expected_sha
    dataset=directory/('locked_evaluation_dataset.json' if panel=='evaluation' else 'locked_additional_transfer_dataset.json')
    assert release['dataset_sha256']==sha(dataset)
    if panel=='evaluation':assert sha(dataset)==read(directory/'baseline_plan.json')['locked_evaluation_dataset_sha256']
    else:assert sha(dataset)==release['dataset_sha256'] and read(v/'run/evaluation/complete.json')['frozen_policy_sha256']==sha(final_path)
    data=read(dataset);cases={c['case_id']:c for c in data['cases']};assert len(cases)==(84 if panel=='evaluation' else 232)
    assert len({c['world_id'] for c in cases.values()})==(21 if panel=='evaluation' else 58)
    dev={c['world_id'] for c in read(ROOT/'_workspace/ct_or_clear_v041_9b_causal_20261115/bundle/dataset.json')['cases']}
    assert not dev&{c['world_id'] for c in cases.values()}
    primary=rows(out/'baseline.jsonl');base={r['case_id']:r for r in primary};assert len(base)==len(primary) and set(base)<=set(cases)
    prompts=read(out/'prompts.json');nativeqa=read(v/'run/runtime_QA.json');nativecase={c['case_id']:c for c in read(ROOT/'_workspace/ct_or_clear_v041_9b_causal_20261115/bundle/dataset.json')['cases']}[nativeqa['case_id']]
    template=nativeqa['rendered_prompt']['text'];state_count=0;grade_counts=Counter()
    def verify_grade(r,c):
        assert r['model']=='9b' and r['primary'] is True and r['output_cap']==64
        assert all(r[name]==c[name] for name in ['case_id','world_id','family','role','analysis_split'])
        assert r['visible_thinking_tags']==bool(re.search(r'</?(?:think|analysis|thinking)\b',r['response'],re.I))
        assert r['valid']==(bool(r['response'].strip()) and not r['truncated'] and not r['visible_thinking_tags'])
        if r['truncated']:outcome='truncated'
        else:
            try:
                spec=c['answer_spec'];answer=plain_final(r['response'],spec['kind'])
                outcome='correct' if answer==normalize(spec['gold'],spec['kind']) else 'lure' if answer==normalize(spec['lure'],spec['kind']) else 'other_incorrect'
            except(AssertionError,ValueError,ZeroDivisionError):outcome='manual_review'
        assert outcome==r['grade']['outcome'];return outcome
    for cid,r in base.items():
        c=cases[cid];outcome=verify_grade(r,c);grade_counts[c['family']+'|'+c['role']+'|'+outcome]+=1
        p=prompts[cid];assert p['text']==template.replace(nativecase['question'],c['question']) and p['text'].count(c['question'])==1
        assert r['prompt_tokens']==len(p['input_ids'])==len(p['offsets']) and len(set(p['positions']))==len(p['positions'])
        for name,proof in p['anchor_proof'].items():
            i=proof['token_index'];a,b=p['offsets'][i];end=p['user_char_start']+c['semantic_anchors']['character_ends'][name]
            assert proof['template_char_end']==end and a<=end-1<b and proof['offset']==[a,b] and proof['token_id']==p['input_ids'][i]
            assert i==p['anchor_token_positions'][name]==p['positions'][p['anchor_indices'][name]]
        if c['role'] in ['control','trap']:
            file=v/r['state_file'];assert sha(file)==r['state_sha256']
            with np.load(file) as f:
                s=f['states'];assert f.files==['states'] and s.dtype==np.uint16 and tuple(s.shape)==(32,len(p['positions']),4096)==tuple(r['state_shape'])
                assert np.isfinite((s.astype(np.uint32)<<16).view(np.float32)).all()
            state_count+=1
        else:assert 'state_file' not in r
    pairs=defaultdict(dict)
    for r in primary:pairs[r['world_id']][r['role']]=r
    correct=lambda r:r['valid'] and r['grade']['outcome']=='correct'
    tsp={wid for wid,rr in pairs.items() if 'control' in rr and 'trap' in rr and correct(rr['control']) and rr['trap']['valid'] and rr['trap']['grade']['outcome']=='lure'}
    policies={p['family']:p for p in final['policies']};labels=permit['controls']
    for p in policies.values():
        for name in ['vector','raw_vector','coefficient']:
            assert sha(v/p[name+'_file'])==p[name+'_sha256']
            saved=directory/'prevalidation_vector_bytes'/(p['policy_id']+'__'+name+'.npz')
            assert sha(saved)==p[name+'_sha256']
    expected={(cid,label) for cid,c in cases.items() if c['family'] in policies for label in labels}
    observations=rows(out/'interventions.jsonl') if (out/'interventions.jsonl').exists() else []
    seen=set();by=defaultdict(dict);control_proofs={}
    for r in observations:
        cid=r['case_id'];c=cases[cid];p=policies[c['family']];label=r['label'];key=cid,label
        assert key in expected and key not in seen;seen.add(key);assert cid in base and r['policy']==p and r['layer']==p['layer']
        assert r['frozen_policy_sha256']==sha(final_path) and not r['missing_semantic_roles'];verify_grade(r,c)
        assert r['runtime_post_hook_phase']=='generation_only' and 'teacher_forced' not in r
        meta=r['control_metadata'];ids=p['features'];monitor=ids
        with np.load(v/p['vector_file']) as f:targetnorm=sum(float(np.square(f[name]*p['dose']).sum()) for name in f.files)**.5
        if label.startswith('random_SAE_features_seed'):
            seed=int(label.rsplit('seed',1)[1]);rng=np.random.default_rng(seed);available=np.setdiff1d(np.arange(65536),np.array(ids));monitor=rng.choice(available,len(ids),replace=False).tolist()
            assert meta['seed']==seed and meta['random_feature_ids']==monitor and not set(monitor)&set(ids)
        assert meta['monitor_feature_ids']==monitor
        norm=0. if label=='zero_identity' else targetnorm
        assert math.isclose(meta['combined_site_L2'],norm,rel_tol=1e-6,abs_tol=1e-4)
        assert math.isclose(r['edit']['max_delta_norm'],norm,rel_tol=1e-6,abs_tol=1e-4),'Current locked policies have one prompt_end site'
        assert p.get('mode')=='continuation' and p['group']=='prompt_end';verify_generation_hook(r,norm)
        if label=='zero_identity':assert all(m['actual_delta_norm']==0 for m in r['runtime_post_hook'])
        if label=='zero_identity':assert r['generated_ids']==base[cid]['generated_ids'] and r['response']==base[cid]['response']
        by[p['family'],label][cid]=r;control_proofs[p['family'],label]=meta
    complete=(out/'complete.json').exists()
    if complete:
        report=read(out/'complete.json');assert set(base)==set(cases) and seen==expected
        assert report['panel']==panel and report['baseline_cases']==len(cases) and report['frozen_policy_sha256']==sha(final_path) and report['no_evaluation_fitting'] is True
        assert len(observations)==permit['expected_locked_intervention_inputs'][panel]
    stats=[]
    for (family,label),rr in sorted(by.items()):
        familytsp={wid for wid in tsp if pairs[wid]['trap']['family']==family}
        traps=[r for r in rr.values() if r['role']=='trap' and r['world_id'] in familytsp]
        harm={role:sum(correct(base[cid]) and not correct(r) for cid,r in rr.items() if r['role']==role) for role in ['control','counterfactual','paraphrase']}
        denom={role:sum(correct(base[cid]) for cid,r in rr.items() if r['role']==role) for role in harm}
        corrected=sum(correct(r) for r in traps)
        paired=sum(correct(rr[pairs[wid]['trap']['case_id']]) and correct(rr[pairs[wid]['control']['case_id']]) for wid in familytsp if all(pairs[wid][role]['case_id'] in rr for role in ['control','trap']))
        all_traps=[r for r in rr.values() if r['role']=='trap']
        stats.append({'family':family,'condition':label,'policy_role':policies[family]['policy_role'],'rows':len(rr),'native_TSP_denominator':len(familytsp),
                      'actual_corrected_TSP':corrected,'TSP_correction_rate':corrected/len(familytsp) if familytsp else None,
                      'paired_C_and_T_correct':paired,'baseline_correct_harm':harm,'baseline_correct_denominators':denom,
                      'all_trap_denominator':len(all_traps),'all_trap_native_correct':sum(correct(base[r['case_id']]) for r in all_traps),
                      'all_trap_after_correct':sum(correct(r) for r in all_traps),
                      'newly_corrected_non_TSP_traps':sum(not correct(base[r['case_id']]) and correct(r) and r['world_id'] not in familytsp for r in all_traps),
                      'loss_of_native_correct_traps':sum(correct(base[r['case_id']]) and not correct(r) for r in all_traps),
                      'main_policy':final['main_policy_by_family'][family]['main']})
    result={'status':'PASS_complete' if complete else 'PASS_recovered_partial','panel':panel,'frozen_policy_sha256':sha(final_path),'dataset_sha256':sha(dataset),
            'baseline_rows':len(primary),'intervention_rows':len(observations),'BF16_state_files_verified':state_count,'baseline_outcomes':dict(grade_counts),
            'native_TSP_worlds':sorted(tsp),'native_TSP_by_family':dict(Counter(pairs[wid]['trap']['family'] for wid in tsp)),'conditions':stats,
            'identity_IDs_equal_native_baseline':True,'all_actual_BF16_hook_edits_verified':True,'random_IDs_deterministically_reproduced':True,
            'all_seven_controls_norms_and_policy_provenance_checked':True,'no_policy_selection_or_retuning_in_this_audit':True,
            'scope':'A predefined diagnostic retains primary main=identity; its changes are secondary. Native TSP denominators are panel-specific. No correction rate is assigned if denominator is zero.'}
    save('qwen_'+panel+'_evidence_audit.json',result)
    return result


def qwen_resources():
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115';v=directory/'verified_remote';run=v/'run'
    counts={};actual=[]
    for name,rel in [('development_baseline','baseline/baseline.jsonl'),('raw_prefill','raw/results.jsonl'),('raw_continuation','raw/decode_results.jsonl'),
                     ('grammar_controls','grammar/baseline.jsonl'),('validation','validation/results.jsonl'),('evaluation_baseline','evaluation/baseline.jsonl'),
                     ('evaluation_intervention','evaluation/interventions.jsonl'),('transfer_baseline','transfer/baseline.jsonl'),('transfer_intervention','transfer/interventions.jsonl')]:
        p=run/rel;rr=rows(p) if p.exists() else [];counts[name]=len(rr);actual.extend(rr)
    fit=[]
    for glob in ['*/oracle_diagnostics.jsonl','*/natural_actual_diagnostics.jsonl','*/causal_ranked_natural_actual_diagnostics.jsonl']:
        for p in (run/'sae_fit').glob(glob):fit.extend(rows(p))
    assert len(fit)==192;counts['SAE_training_diagnostics']=len(fit);actual.extend(fit)
    secondary=[]
    for rel in ['baseline/truncation_extensions.jsonl','raw/extensions.jsonl','grammar/extensions.jsonl','sae_extensions.jsonl','evaluation/baseline_extensions.jsonl','transfer/baseline_extensions.jsonl']:
        p=run/rel;rr=rows(p) if p.exists() else [];counts['actual_secondary|'+rel]=len(rr);secondary.extend(rr)
    assert all(r['output_cap']==1024 and r['primary'] is False and 'response' in r and 'generated_ids' in r and r.get('actual_full_generation_executed') is not False for r in secondary)
    assert read(OUT/'qwen_named_QA/native_initial_ledger.json')=={'generations':3,'TF_forwards':8}
    counts.update(native_runtime_QA=3,new_phase_QA=1,recovery_QA=2)
    expected_gen=sum(counts.values());ledger=read(run/'ledger.json')
    expected_TF={'native_runtime_QA':8,'raw_prefill':1024,'new_phase_QA':4,'raw_continuation':256,'SAE_training':3104,'recovery_QA':4}
    assert ledger=={'generations':expected_gen,'TF_forwards':sum(expected_TF.values())}
    assert ledger['generations']<=4000 and ledger['TF_forwards']<=12000
    for r in actual:assert r['primary'] is True and r['output_cap']==64 and r.get('actual_full_generation_executed') is not False
    events=rows(run/'resource_not_executed_events.jsonl') if (run/'resource_not_executed_events.jsonl').exists() else []
    expected=[]
    for r in rows(run/'validation/results.jsonl'):
        if r['policy_index']!=0 and r['truncated']:expected.append(('run/sae_extensions.jsonl',r['label'],r['case_id']))
    for panel in ['evaluation','transfer']:
        for role,rel in [('baseline','baseline.jsonl'),('intervention','interventions.jsonl')]:
            p=run/panel/rel
            for r in rows(p) if p.exists() else []:
                if r['truncated']:expected.append((f'run/{panel}/baseline_extensions.jsonl' if role=='baseline' else 'run/sae_extensions.jsonl',r.get('label'),r['case_id']))
    observed=[]
    for e in events:
        assert not {'response','generated_ids','grade','primary'}&set(e)
        assert e['actual_full_generation_executed'] is False and e['secondary_status']=='not_executed' and e['requested_output_cap']==1024 and e['preserved_primary_output_cap']==64
        assert e['resource_amendment_sha256']==sha(directory/'root_secondary_extension_resource_amendment.json')
        observed.append((e['requested_log_path'],e.get('label'),e['case_id']))
    assert Counter(observed)==Counter(expected) and len(observed)==len(set(observed))
    start=read(v/'runtime_start.json')['unix'];assert start==1794739991.143881
    index_paths=[directory/'transport'/name for name in ['final_stream_index.json','main_evaluation_final_stream_index.json','transfer_final_stream_index.json']]
    index_paths=[p for p in index_paths if p.exists()];time_proof=None
    if index_paths:
        index_path=max(index_paths,key=lambda p:max(int(entry['batch_id'].split('_')[0]) for entry in read(p)['batches']))
        index={entry['batch_id']:entry for entry in read(index_path)['batches']}
        acks=[read(p) for p in (directory/'transport').glob('*.ack.json')]
        latest=max(acks,key=lambda a:a['utc_unix']);entry=index[latest['batch_id']]
        assert latest['locally_verified'] is True and latest['archive_sha256']==entry['archive_sha256']
        manifest=directory/'transport/snapshots'/latest['batch_id']/'checkpoint_manifest.json'
        canonical_manifest_sha=hashlib.sha256(json.dumps(read(manifest),sort_keys=True).encode()).hexdigest()
        assert canonical_manifest_sha==entry['manifest_sha256']
        elapsed=latest['utc_unix']-start;assert 0<=elapsed<6*3600
        time_proof={'checkpoint':latest['batch_id'],'verified_ACK_utc_unix':latest['utc_unix'],'archive_sha256':entry['archive_sha256'],
                    'index_manifest_canonical_sha256':canonical_manifest_sha,'raw_manifest_file_sha256':sha(manifest),
                    'index_path':str(index_path.relative_to(ROOT)).replace('\\','/'),'index_sha256':sha(index_path),'elapsed_through_verified_ACK_seconds':elapsed}
    result={'status':'PASS' if time_proof else 'PASS_counts_only_waiting_for_final_stream_index','physical_generation_components':counts,'physical_generations':expected_gen,'TF_forward_components':expected_TF,'TF_forwards':sum(expected_TF.values()),
            'actual_generated_secondary_rows':len(secondary),'secondary_not_executed_events':len(events),'all_skipped_events_are_nonresponses_and_not_counted_as_generations':True,
            'actual_ledger_exactly_reconciled':True,'original_allocation_start_unix':start,'time_cap_verified_through_latest_ACK':time_proof,
            'caps':{'generations':4000,'TF_forwards':12000,'original_allocation_wall_seconds':21600},
            'interpretation':'Counts refer only to locally recovered safe-checkpoint rows and ledger. Archived status time may refer to a prior batch and is not used as an upper bound for the six-hour limit. The bound ACK/index proof covers the latest recovered checkpoint, not unobserved later forwards. Initial missing QA-row and partial secondary-coverage limits remain explicit.'}
    save('qwen_physical_resource_reconciliation.json',result)
    return result


def qwen_native_joint():
    directory=ROOT/'results/ct_or_clear_v041_9b_causal_20261115';v=directory/'verified_remote'
    assert sha(SOURCE)=='07e241427bd467cae8f2c0047643cfc51cf427e1e57757ca9de07ab0fbf05f93'
    for name in ['qwen_baseline_evidence_audit.json','qwen_evaluation_evidence_audit.json','qwen_transfer_evidence_audit.json']:
        assert read(OUT/name)['status']=='PASS_complete'
    files=[v/'run/baseline/baseline.jsonl',v/'run/evaluation/baseline.jsonl',v/'run/transfer/baseline.jsonl']
    rr=[r for p in files for r in rows(p)];assert len(rr)==876 and len({r['case_id'] for r in rr})==876
    worlds=defaultdict(dict)
    for r in rr:
        assert r['role'] not in worlds[r['world_id']];worlds[r['world_id']][r['role']]=r
    formal=read(ROOT/'experiments/assets/ct_or_clear_v042_20261115/dataset.json')
    assert set(worlds)=={w['world_id'] for w in formal['worlds']} and len(worlds)==219
    correct=lambda r:r['valid'] and r['grade']['outcome']=='correct'
    tsp=lambda x:correct(x['control']) and x['trap']['valid'] and x['trap']['grade']['outcome']=='lure'
    families=sorted({w['family'] for w in read(SOURCE)['worlds']});stats=[];detail=[];cause=Counter()
    for wid,pair in worlds.items():
        assert set(pair)=={'control','trap','counterfactual','paraphrase'}
        c,t=pair['control'],pair['trap'];assert c['family']==t['family'] and c['analysis_split']==t['analysis_split']
        detail.append({'world_id':wid,'family':c['family'],'analysis_split':c['analysis_split'],'C_valid':c['valid'],'C_outcome':c['grade']['outcome'],
                       'T_valid':t['valid'],'T_outcome':t['grade']['outcome'],'TSP':tsp(pair),'control_response':c['response'],'trap_response':t['response']})
        if t['valid'] and t['grade']['outcome']=='lure' and not tsp(pair):cause[('invalid_' if not c['valid'] else '')+c['grade']['outcome']]+=1
    for family in families:
        group=[pair for pair in worlds.values() if pair['control']['family']==family]
        stats.append({'family':family,'worlds':len(group),'control_correct':sum(correct(p['control']) for p in group),
                      'trap_correct':sum(correct(p['trap']) for p in group),'trap_valid_designated_lure':sum(p['trap']['valid'] and p['trap']['grade']['outcome']=='lure' for p in group),
                      'TSP':sum(tsp(p) for p in group)})
    bysplit=[]
    for split in ['train','validation','evaluation','additional_transfer']:
        group=[p for p in worlds.values() if p['control']['analysis_split']==split]
        bysplit.append({'split':split,'worlds':len(group),'control_correct':sum(correct(p['control']) for p in group),
                        'trap_correct':sum(correct(p['trap']) for p in group),'trap_valid_designated_lure':sum(p['trap']['valid'] and p['trap']['grade']['outcome']=='lure' for p in group),'TSP':sum(tsp(p) for p in group)})
    result={'status':'PASS_complete','formal_dataset_sha256':sha(ROOT/'experiments/assets/ct_or_clear_v042_20261115/dataset.json'),
            'baseline_sources':{str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in files},'native_primary_inputs':876,'worlds':219,'formal_C_T_cases':438,
            'control_correct':sum(x['control_correct'] for x in stats),'trap_correct':sum(x['trap_correct'] for x in stats),
            'trap_valid_designated_lure':sum(x['trap_valid_designated_lure'] for x in stats),'Qwen_native_TSP':sum(x['TSP'] for x in stats),
            'designated_trap_lure_without_TSP_control_causes':dict(cause),'by_family':stats,'by_split':bysplit,'world_pairs':sorted(detail,key=lambda x:x['world_id']),
            'interpretation':'219 worlds are retained by frontier discovery criteria; Qwen native TSP is an independent per-model observation. The four roles include original-source CF/P diagnostics, not syntax-matched rewrites of each revised trap. No fresh-world confirmatory claim.'}
    assert result['trap_valid_designated_lure']==result['Qwen_native_TSP']+sum(cause.values())
    save('qwen_all219_native_joint_audit.json',result)
    return {key:value for key,value in result.items() if key not in ['world_pairs','baseline_sources']}




if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['baseline','raw','decode','grammar','sae-fit','validation','evaluation','transfer','resources','native-joint']);a=p.parse_args()
    actions={'baseline':qwen_baseline,'raw':qwen_raw,'decode':qwen_decode,'grammar':qwen_grammar,'sae-fit':qwen_sae_fit,'validation':qwen_validation,'evaluation':lambda:qwen_locked_panel('evaluation'),'transfer':lambda:qwen_locked_panel('transfer'),'resources':qwen_resources,'native-joint':qwen_native_joint}
    print(json.dumps(actions[a.action](),ensure_ascii=True))
