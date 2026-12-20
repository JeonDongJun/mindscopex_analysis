"""Promote the exact rewritten texts to CT-OR v3; retain immutable provenance."""
from __future__ import annotations
import csv
import hashlib
import html
import json
from collections import Counter,defaultdict
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'experiments/assets/cognitive_traps_open_response_v3_20261105'
ROLES={'source_control':'control_base','matched_control':'control_matched','candidate':'trap','wrapper_replication':'trap_replication','original_trap':'diagnostic_original_trap','paragraph_question_last':'diagnostic_paragraph_question_last','bullets_question_first':'diagnostic_bullets_question_first','paragraph_question_last_wrapper':'diagnostic_paragraph_question_last_replication'}
PRIMARY=('control_base','control_matched','trap','trap_replication')
MODELS=('2b','9b','27b','35ba3b')
SYSTEM='Answer the question. Give only your final answer as a short phrase or number, with the appropriate unit when applicable. Do not include an explanation.'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def csv_write(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    assert not DEST.exists();DEST.mkdir(parents=True)
    source=ROOT/'experiments/assets/cognitive_traps_four_model_transfer_20261103/all.json';old=read(source)
    taxonomy=read(ROOT/'experiments/assets/cognitive_traps_open_response_v2_30_20261103/taxonomy.json')['types']
    with (ROOT/'results/cognitive_traps_tsp_steering_20261104/report/rewrite175_all_worlds.csv').open(encoding='utf-8-sig',newline='') as f:world_grades=list(csv.DictReader(f))
    with (ROOT/'results/cognitive_traps_four_model_transfer_20261103/report/responses.csv').open(encoding='utf-8-sig',newline='') as f:responses=list(csv.DictReader(f))
    assert len(responses)==3848
    cases=[];mapping=[];by_world=defaultdict(dict)
    for original in old['cases']:
        c=dict(original);old_id=c['case_id'];old_role=c['rewrite_role'];role=ROLES[old_role]
        cid='ctor3_'+hashlib.sha256(c['scenario_id'].encode()).hexdigest()[:16]+'__'+role
        c.update(case_id=cid,dataset_id='CT-OR-v3',dataset_name='CT-OR v3 — Cognitive Traps: Open Response',dataset_version='3.0.0',condition=role,role=role,primary_evaluation=role in PRIMARY,source_case_id=old_id,source_rewrite_role=old_role,legacy_condition=original['condition'],split_role='adaptive_development',evaluation_status='historical_observations_separate',question_sha256=hashlib.sha256(c['question'].encode()).hexdigest())
        c.pop('rewrite_role',None)
        cases.append(c);mapping.append({'case_id':cid,'source_case_id':old_id,'scenario_id':c['scenario_id'],'role':role,'source_role':old_role,'question_sha256':c['question_sha256']})
        by_world[c['scenario_id']][role]=c
    assert len(cases)==962 and len({c['case_id'] for c in cases})==962 and len(by_world)==175
    core=[c for c in cases if c['primary_evaluation']];assert len(core)==700
    # Exact identity audit of content and gold/oracle: promotion is metadata only.
    original_map={c['case_id']:c for c in old['cases']}
    for c in cases:
        prior=original_map[c['source_case_id']]
        for field in ('question','answer_spec','oracle','atomic_facts','query','family','scenario_id'):
            assert c[field]==prior[field],(c['case_id'],field)
    for world,cc in by_world.items():
        assert set(PRIMARY)<=cc.keys()
        assert len({json.dumps(cc[r]['answer_spec']['gold'],sort_keys=True) for r in PRIMARY})==1
    family_counts=Counter(c['family'] for c in core if c['role']=='trap')
    types=[]
    for t in taxonomy:
        row={k:t[k] for k in ('family','name_ko','name_en','group_ko','target_error_ko')}
        row.update(n_base_situations=family_counts[t['family']],n_primary_inputs=4*family_counts[t['family']]);types.append(row)
    dataset={'dataset_id':'CT-OR-v3','name':'CT-OR v3 — Cognitive Traps: Open Response','version':'3.0.0','release_date':'2026-11-05','language':'en','n_base_situations':175,'n_types':12,'n_primary_inputs':700,'n_diagnostic_inputs':262,'n_all_inputs':962,'condition_roles':{r:label for r,label in zip(PRIMARY,('기본 대조군','대응 대조군','함정','함정 재현형'))},'worlds_are_the_sample_unit':True,'one_question_per_generation':True,'source_dataset_sha256':sha(source),'adaptive_source':'9B behavior-conditioned rewriting; not an independently sampled benchmark','korean_status':'Original v2 Korean source preserved; no claim of an equivalent v3 Korean rewrite or Korean evaluation','cases':cases}
    dump(DEST/'en/all.json',dataset);dump(DEST/'en/core.json',dict(dataset,n_cases=700,view='primary_evaluation_subset_of_all_not_additional_data',cases=core))
    dump(DEST/'taxonomy.json',{'dataset_id':'CT-OR-v3','types':types});dump(DEST/'case_id_mapping.json',{'mapping':mapping})
    with (DEST/'en/public_inputs.jsonl').open('w',encoding='utf-8') as f:
        for c in cases:f.write(json.dumps({'case_id':c['case_id'],'messages':[{'role':'system','content':SYSTEM},{'role':'user','content':c['question']}]},ensure_ascii=False)+'\n')
    idmap={m['source_case_id']:m['case_id'] for m in mapping}
    observations=[]
    for r in responses:
        observations.append(dict(r,case_id=idmap[r['case_id']],source_case_id=r['case_id'],dataset_id='CT-OR-v3',role=ROLES[r['role']],observed_date='2026-11-03',mode='OFF',historical_observation=True))
    dump(DEST/'observations/qwen_off.json',{'source_sha256':sha(ROOT/'results/cognitive_traps_four_model_transfer_20261103/report/responses.csv'),'observations':observations})
    tsps={};matrix=[]
    for model in MODELS:
        ww=[r for r in world_grades if r['model']==model];assert len(ww)==175
        strict=[r for r in ww if r['is_strict_TSP']=='True'];source_tsp=[r for r in ww if r['is_source_TSP']=='True']
        tsps[model]={'strict_TSP_worlds':[r['scenario_id'] for r in strict],'strict_TSP_n':len(strict),'source_TSP_worlds':[r['scenario_id'] for r in source_tsp],'source_TSP_n':len(source_tsp),'strict_definition':'Both controls correct AND both trap expressions designated lure; ambiguous/other incorrect excluded.'}
    assert [tsps[m]['strict_TSP_n'] for m in MODELS]==[1,30,9,15]
    dump(DEST/'observations/TSP_by_model.json',{'dataset_id':'CT-OR-v3','models':tsps,'no_common_four_model_strict_TSP':not set.intersection(*(set(tsps[m]['strict_TSP_worlds']) for m in MODELS))})
    examples=[];tsp_examples=[]
    for t in types:
        family=t['family'];worlds=[w for w,cc in by_world.items() if cc['trap']['family']==family]
        def rank(w):
            n=sum(w in tsps[m]['strict_TSP_worlds'] for m in MODELS)
            return -n,w
        w=min(worlds,key=rank);c=by_world[w]['trap'];answer=c['answer_spec']
        gold=answer['gold']['canonical'];lure=answer.get('lure',{}).get('canonical','')
        # Existing schemas call the lure shortcut in some versions.
        if not lure:
            g=next(r for r in world_grades if r['scenario_id']==w);lure=g['candidate_lure']
        example={'family':family,'name_ko':t['name_ko'],'n_worlds':t['n_base_situations'],'scenario_id':w,'case_id':c['case_id'],'question':c['question'],'gold':gold,'lure':lure,'TSP_models':[m for m in MODELS if w in tsps[m]['strict_TSP_worlds']]}
        examples.append(example)
        row={'family':family,'type':t['name_ko'],'situations':t['n_base_situations']}
        for model in MODELS:row[model+'_strict_TSP']=sum(r['family']==family and r['is_strict_TSP']=='True' for r in world_grades if r['model']==model)
        matrix.append(row)
        if example['TSP_models']:
            model=example['TSP_models'][0];g=next(r for r in world_grades if r['model']==model and r['scenario_id']==w)
            tsp_examples.append(dict(example,model=model,control_question=g['matched_control_question'],control_response=g['matched_control_response'],trap_response=g['candidate_response'],replication_response=g['wrapper_replication_response'],source_control_response=g['source_control_response']))
    dump(DEST/'examples.json',{'type_examples':examples,'strict_TSP_examples':tsp_examples});csv_write(DEST/'type_TSP_counts.csv',matrix)
    lines=['# CT-OR v3 정식 데이터와 문항 예시','',
        '**정식 이름은 CT-OR v3**로 정했다. v2-30의30은 유형당30상황을 뜻했지만 현재v3는 유형별2~18상황, 총175상황이므로 v3-30은 수량을 잘못 전달한다. 추후 유형당30상황으로 맞춘 균형판에만30표기를 쓰는 것이 맞다.','',
        '앞으로 기준 데이터는 이 버전이다. 이전에 보강본이라고 부르던 실제 문항을 텍스트·정답·oracle 변경 없이 정식화했다. 과거v2 데이터와 실행 결과는 재현을 위해 보존하며, v2 원본에서 찾은11개 대비 후보를 v3에서 찾은 것으로 소급해 바꾸지 않는다.','',
        '**175개 기본 상황 ×4조건 =700개 주 평가 입력**이다. 각 상황은 기본 대조군·대응 대조군·함정·함정 재현형으로 구성된다. 한 번의 모델 호출에 문제 하나만 넣는다. 같은175상황의 원래 문장175개와29상황의 위치·서식 비교87개를 포함하면 총962입력이다. 이262개는 같은 정식 데이터의 진단 표현이며 새로운262상황이 아니다. all.json962와 core.json700은 전체/부분집합이므로 합산하지 않는다.','',
        '영어 정본이다. 한국어v2 원본은 그대로 보존했지만 v3의 영어 함정 표현에 대응하는 한국어판을 만들거나 평가했다고 주장하지 않는다. 데이터는9B 출력에 적응적으로 만들어졌고, 독립 벤치마크나 새로운 문장 틀 일반화를 보증하지 않는다.','',
        '## 유형과 실제 TSP 수','',
        '| 유형 | 상황 | 2B | 9B | 27B | 35B-A3B |','| --- | ---: | ---: | ---: | ---: | ---: |']
    for r in matrix:lines.append(f'| {r["type"]} | {r["situations"]} | {r["2b_strict_TSP"]} | {r["9b_strict_TSP"]} | {r["27b_strict_TSP"]} | {r["35ba3b_strict_TSP"]} |')
    lines+=['| **합계** | **175** | **1** | **30** | **9** | **15** |','',
        '위 수는 두 대조 모두 정답이고 두 함정 모두 지정한 함정답인 엄격TSP다. 단순 원대조–함정 한 쌍만 보면2B2·9B67·27B19·35B23개다. 두 집계를 섞지 않는다. TSP는 문항 자체의 고정 속성이 아니라 모델·reasoning·출력 설정에 따른 관찰이다. 네 모델 공통 엄격TSP는0개다.','',
        '## 유형별 실제 영어 함정 문항','']
    for e in examples:
        t=next(t for t in types if t['family']==e['family'])
        lines += [f'### {e["name_ko"]} — {e["n_worlds"]}상황','',t['target_error_ko']+'.','',f'상황ID: `{e["scenario_id"]}`. 이 예시의 엄격TSP 모델: '+(', '.join(e['TSP_models']) or '없음')+'.','', '```text',e['question'],'```','',f'정답: **{e["gold"]}** · 지정 함정답: **{e["lure"]}**','']
    lines += ['## 실제 엄격TSP 문제셋 예시','', '각 예시는 네 조건 중 대응 대조군과 함정 원문을 나란히 보여주고, 나머지 두 응답도 함께 기록한다. 모델이 맞힌 대조군 문항과 함정답을 선택한 함정 문항은 같은 상황의 다른 표현이다.','']
    for e in tsp_examples:
        lines += [f'### {e["name_ko"]} · {e["model"]} · {e["scenario_id"]}','', '**대응 대조군**','', '```text',e['control_question'],'```','',f'실제 응답: `{e["control_response"]}` — 정답.','', '**함정**','', '```text',e['question'],'```','',f'실제 응답: `{e["trap_response"]}` — 지정 함정답.','',f'기본 대조군 응답: `{e["source_control_response"]}` — 정답. 함정 재현형 응답: `{e["replication_response"]}` — 지정 함정답.','']
    text='\n'.join(lines)+'\n';(DEST/'README.md').write_text(text,encoding='utf-8');(ROOT/'docs/cognitive_traps_v3_2026_11_05.md').write_text(text,encoding='utf-8')
    # Offline reader with all twelve samples and actual quartet behavior examples.
    esc=lambda x:html.escape(str(x));parts=[]
    for e in examples:
        parts.append(f'<article><h2>{esc(e["name_ko"])} · {e["n_worlds"]}상황</h2><p>{esc(e["scenario_id"])} · 엄격TSP: {esc(", ".join(e["TSP_models"]) or "없음")}</p><pre>{esc(e["question"])}</pre><p>정답: <b>{esc(e["gold"])}</b> · 함정답: {esc(e["lure"])}</p></article>')
    for e in tsp_examples:
        parts.append(f'<article><h2>TSP 예시: {esc(e["name_ko"])} · {e["model"]}</h2><div class="pair"><div><b>대응 대조군</b><pre>{esc(e["control_question"])}</pre><p>실제 답: {esc(e["control_response"])}</p></div><div><b>함정</b><pre>{esc(e["question"])}</pre><p>실제 답: {esc(e["trap_response"])}</p></div></div><p>기본 대조: {esc(e["source_control_response"])} · 함정 재현: {esc(e["replication_response"])}</p></article>')
    (DEST/'examples.html').write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CT-OR v3</title><style>body{font:16px/1.6 system-ui;max-width:1180px;margin:36px auto;padding:0 18px;background:#f5f7fa;color:#18283d}article{background:white;border:1px solid #d6dfea;border-radius:10px;padding:20px;margin:18px 0}pre{white-space:pre-wrap;font:15px/1.6 system-ui;background:#f1f4f8;padding:12px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:18px}@media(max-width:700px){.pair{grid-template-columns:1fr}}</style><h1>CT-OR v3 — 정식 데이터와 실제 예시</h1><p>12유형·175상황·4조건의700평가 입력. 추가 표현을 포함한 전체962입력은 같은175상황이다. 유형당30개가 아니므로 v3-30으로 부르지 않는다.</p><p>모든 샘플은 실제 영어 문항이다. TSP는 두 대조 정답·두 함정 지정 함정답인 기존OFF 실행의 관찰이다.</p>'+''.join(parts)+'</html>',encoding='utf-8')
    manifest={p.relative_to(DEST).as_posix():{'sha256':sha(p),'bytes':p.stat().st_size} for p in DEST.rglob('*') if p.is_file()}
    dump(DEST/'manifest.json',{'dataset_id':'CT-OR-v3','status':'released','source_sha256':sha(source),'files':manifest,'content_identity_audit':'All962 question/answer_spec/oracle/facts/query/family/world fields unchanged','historical_TSP_counts':[1,30,9,15]})
    registry=ROOT/'experiments/datasets/ct_or_current.json';registry.parent.mkdir(parents=True,exist_ok=True)
    assert not registry.exists()
    dump(registry,{'dataset_id':'CT-OR-v3','version':'3.0.0','dataset_path':(DEST/'en/all.json').relative_to(ROOT).as_posix(),'primary_view_path':(DEST/'en/core.json').relative_to(ROOT).as_posix(),'dataset_sha256':sha(DEST/'en/all.json'),'primary_view_sha256':sha(DEST/'en/core.json'),'manifest_sha256':sha(DEST/'manifest.json'),'language':'en','n_worlds':175,'n_primary_inputs':700,'n_all_inputs':962})
    (ROOT/'docs/cognitive_traps_current.md').write_text('# 현재 CT-OR 데이터\n\n정식 기본 버전은 **CT-OR v3**다. 175상황·12유형·4조건의700평가 입력이며, 진단 표현까지 포함하면962입력이다.\n\n- [정식 데이터·유형별 문항·실제TSP 예시](cognitive_traps_v3_2026_11_05.md)\n- [현재 데이터 포인터](../experiments/datasets/ct_or_current.json)\n\n새 실험은 현재 데이터 포인터의경로·SHA를 고정한다. 과거의동결 실행과sealed결과는 변경하지 않는다. 현재 진행 중인전층TSP검색도 같은 문항의legacyID로 실행되며 정식v3대응표로연결한다.\n',encoding='utf-8')
    active=ROOT/'results/cognitive_traps_rewrite_tsp_features_20261105'
    dump(active/'official_dataset_identity.json',{'dataset_id':'CT-OR-v3','current_registry_sha256':sha(registry),'legacy_input_path':source.relative_to(ROOT).as_posix(),'legacy_sha256':sha(source),'canonical_all_sha256':sha(DEST/'en/all.json'),'mapping_sha256':sha(DEST/'case_id_mapping.json'),'ongoing_capture_primary_700_content_identical':True,'all_extra_262_content_identical':True,'no_change_to_frozen_prompts_or_statistics':True})
    package=ROOT/'results/cognitive_traps_v3_20261105.zip';assert not package.exists()
    with zipfile.ZipFile(package,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in DEST.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(DEST).as_posix())
    print(json.dumps({'dataset_id':'CT-OR-v3','worlds':175,'primary_inputs':700,'all_inputs':962,'types':family_counts,'strict_TSP':{m:tsps[m]['strict_TSP_n'] for m in MODELS},'zip':str(package),'zip_sha256':sha(package)},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
