"""Audit frontier OFF responses, explicit answer review, stress and fixed followup."""
from __future__ import annotations
import csv
import hashlib
import html
import json
import re
import sys
from pathlib import Path
from collections import defaultdict
import zipfile

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import cognitive_traps_v3_answer_review_20261105 as review
OUT=ROOT/'results/cognitive_traps_v3_frontier_report_20261105'
ROLES=('control_base','control_matched','trap','trap_replication')
MODELS=('openai/gpt-6-sol','anthropic/claude-opus-5','openai/gpt-6.1-terra')
UNKNOWN={'manual_review','not_evaluable','truncated','error','unanswered','invalid_format'}


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def jsonl(p):
    raw=Path(p).read_bytes();return [json.loads(s) for s in raw[:raw.rfind(b'\n')+1].splitlines()]
def csv_write(p,rows):
    if not rows:return
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)


def possible(row):
    final=row['reviewed_outcome']
    if final=='manual_review':return set(row['grade'].get('semantic_review',{}).get('possible_outcomes',['correct','lure','other_incorrect']))
    if final in UNKNOWN:return {'correct','lure','other_incorrect'}
    return {final}


def process(folder,scope):
    plan=read(folder/'frozen_plan.json');cases={c['case_id']:c for c in read(folder/'cases.json')['cases']};raw=jsonl(folder/'responses.jsonl')
    assert len(raw)==plan['expected_requests'] and len({r['request_key'] for r in raw})==len(raw)
    assert len(jsonl(folder/'raw_api_responses.jsonl'))==sum(r['status']=='ok' for r in raw)
    rows=[];response_digest=sha(folder/'responses.jsonl')
    for record in raw:
        r=dict(record);c=cases[r['case_id']]
        assert r['scenario_id']==c['scenario_id'] and r['role']==c['role']
        # The first stress executor inherited a metadata-only dataset label.
        # Actual input/plan IDs are unambiguous; keep original raw bytes and label.
        r['original_reported_dataset_id']=r['dataset_id'];r['dataset_id']=plan['dataset_id'];r['scope']=scope
        r['visible_thinking_tag']=bool(re.search(r'</?(?:think|thinking|analysis)\b',r.get('response',''),re.I))
        r['primary_outcome']=r['grade']['outcome'];extra=review.review(c,r.get('response',''),r['grade'])
        r['answer_review']=extra;r['reviewed_outcome']=extra['outcome'] if extra else r['primary_outcome']
        r['question']=c['question'];r['gold']=c['answer_spec']['gold']['canonical'];r['lure']=c['answer_spec']['lure']['canonical']
        r['source_response_file_sha256']=response_digest;rows.append(r)
    grouped=defaultdict(dict)
    for r in rows:grouped[r['requested_model'],r['scenario_id']][r['role']]=r
    worlds=[]
    for (model,world),rr in grouped.items():
        assert set(rr)==set(ROLES)
        final={role:r['reviewed_outcome'] for role,r in rr.items()};initial={role:r['primary_outcome'] for role,r in rr.items()}
        strict=lambda out:all(out[role]=='correct' for role in ROLES[:2]) and all(out[role]=='lure' for role in ROLES[2:])
        maybe=all('correct' in possible(rr[role]) for role in ROLES[:2]) and all('lure' in possible(rr[role]) for role in ROLES[2:])
        worlds.append({'scope':scope,'model':model,'scenario_id':world,'family':rr['trap']['family'],'primary_strict_TSP':strict(initial),'reviewed_strict_TSP':strict(final),'possible_strict_TSP_including_unresolved':maybe,'fully_adjudicated':all(o not in UNKNOWN for o in final.values()),'source_pair_TSP':final['control_base']=='correct' and final['trap']=='lure','outcomes':final,'rows':rr})
    summary=[]
    for model in plan['models']:
        rr=[r for r in rows if r['requested_model']==model];ww=[w for w in worlds if w['model']==model]
        summary.append({'scope':scope,'model':model,'requests':len(rr),'tested_configurations':len(ww),'fully_adjudicated_configurations':sum(w['fully_adjudicated'] for w in ww),'primary_strict_TSP':sum(w['primary_strict_TSP'] for w in ww),'reviewed_strict_TSP':sum(w['reviewed_strict_TSP'] for w in ww),'reviewed_source_pair_TSP':sum(w['source_pair_TSP'] for w in ww),'additional_possible_strict_TSP':sum(w['possible_strict_TSP_including_unresolved'] and not w['reviewed_strict_TSP'] for w in ww),'unresolved_responses':sum(r['reviewed_outcome'] in UNKNOWN for r in rr),'truncated_or_empty':sum(r['primary_outcome']=='not_evaluable' for r in rr),'visible_thinking_tag_responses':sum(r['visible_thinking_tag'] for r in rr),'reasoning_tokens_reported_zero':sum(r.get('off_evidence',{}).get('reported_reasoning_tokens')==0 for r in rr),'answer_reviews_resolved':sum(r['answer_review'] is not None for r in rr),'usage_cost_USD':sum(r['charged_or_upper_bound_USD'] for r in rr)})
    return rows,worlds,summary


def main():
    OUT.mkdir(parents=True,exist_ok=True);assert not (OUT/'delivery_manifest.json').exists()
    folders=[(ROOT/'results/cognitive_traps_v3_frontier_off_20261105','v3_full'),(ROOT/'results/cognitive_traps_v3_frontier_off_terra_20261105','v3_full'),(ROOT/'results/cognitive_traps_v3_stress_off_20261105','stress_2levels'),(ROOT/'results/cognitive_traps_v3_binding_followup_20261105/discovery','binding_discovery'),(ROOT/'results/cognitive_traps_v3_binding_followup_20261105/new_material_check','binding_new_material_check')]
    all_rows=[];all_worlds=[];all_summary=[]
    for folder,scope in folders:
        r,w,s=process(folder,scope);all_rows.extend(r);all_worlds.extend(w);all_summary.extend(s)
    assert len(all_rows)==2748
    flat=[]
    for r in all_rows:
        flat.append({k:r[k] for k in ('scope','dataset_id','original_reported_dataset_id','requested_model','case_id','scenario_id','family','role','question','response','gold','lure','primary_outcome','reviewed_outcome','visible_thinking_tag','finish_reason','generation_id')})
    csv_write(OUT/'all_questions_and_answers.csv',flat);csv_write(OUT/'summary.csv',all_summary)
    with (OUT/'reviewed_responses.jsonl').open('w',encoding='utf-8') as f:
        for r in all_rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    dump(OUT/'summary.json',{'models_by_scope':all_summary,'OFF_responses':len(all_rows),'ON_pilot_excluded':True,'answer_review_protocol':review.PROTOCOL,'answer_review_is_posthoc_supplementary':True,'stress_metadata_label_correction_only':True})
    dump(OUT/'world_results.json',{'worlds':all_worlds})
    followup=read(ROOT/'results/cognitive_traps_v3_binding_followup_20261105/summary.json')
    lines=['# CT-OR v3: reasoning OFF 프론티어 검증','',
        'GPT-6 Sol·Claude Opus 5·GPT-6.1 Terra의 실제OFF지원 여부를 공식문서·모델catalog로 확인하고, reasoning.enabled=false·effort=none·provider.require_parameters=true·allow_fallbacks=false를 명시했다. 원본v3 전체175상황×4조건을 각 모델에 독립 입력해2100응답을 수집했다. 중단된ON파일럿은 재사용하지 않았다.','',
        '최대출력64토큰, 기존과 같은 짧은 최종답 system문구다. 공통 지원이 아닌temperature·seed는 지정하지 않아 공급사 기본값을 사용했다. 따라서 Qwen greedy 설정이나 ON/OFF의 순수한 인과효과와 동일한 실험이라고 보지 않는다. API모델ID·실제provider·generationID·시간·usage와 원시응답을 보존했다. 비공개weight revision의SHA를 검증했다고 주장하지 않는다.','',
        '## 전체175상황 결과','',
        '| 모델 | 입력 수 | API reasoning token0 | 기존채점 엄격TSP | 명시적 표현 추가검토 후 | 남은 불확실 TSP 가능 상황 |','| --- | ---: | ---: | ---: | ---: | ---: |']
    for r in [r for r in all_summary if r['scope']=='v3_full']:
        lines.append(f'| {r["model"]} | {r["requests"]} | {r["reasoning_tokens_reported_zero"]} | {r["primary_strict_TSP"]} | {r["reviewed_strict_TSP"]} | {r["additional_possible_strict_TSP"]} |')
    lines += ['',
        '엄격TSP는 두 대조 모두 정답이고 두 함정 모두 지정 함정답인 상황이다. 불확실 TSP 가능 수는 미판정·잘린 응답의 해석에 따라 추가로 가능할 수 있는 상황이며 통계적 신뢰구간이 아니다. 확정TSP가0이어도 모든응답이정답이거나 어떤표현에서도절대함정에빠지지않는다는뜻은 아니다.','',
        'Claude Opus 5는API가reasoning token0을보고해도 일반content에 <thinking>태그를 직접 쓰는 경우가 있었다. 이런 텍스트를 숨겨서 정상최종답으로 만들지 않았고, 자동추가의미검토에서도해당응답은유보했다.64토큰잘림도오답·함정답으로세지않았다. 전용thinking설정OFF와모델이일반답변으로풀이를쓰지않는것은구분한다.','',
        '## 채점과 추가의미검토','',
        '기존frozen채점·secondary review를먼저그대로적용했다. 별도기술적답변검토는모델이름을보지않는동일규칙으로수행했다. 예를들어Not established, Undetermined—설명, 질의한사람·문이정확히일치하는did not enter진술을명시적nonentailment/없는사건답변으로검토했다. 단독False, 중간계산숫자, 추론태그, 답변정정표현은자동확정하지않았다. 원래grade와새grade·근거를함께보존했고,이미해결된답에옛possible_outcomes를남겨불확실수에중복넣지않았다.','',
        '이추가규칙은첫두모델의OFF출력을본뒤만든사후표현검토다. 새로운독립데이터에사전등록한성과로보고하지않는다. 데이터정답이나TSP정의는바꾸지않았다. 전체원시응답과두판정을제공해재검토할수있다.','',
        '## 참인 유인정보를 넣은후보','',
        '공식v3와같은12개예시상황에정답을바꾸지않는참인·중복정보를추가했다. 예를들어가격총합−차이, 전체명부를분모로한부분집단비율, 실제표시품의포착률, 첫교환직후의중간위치, 질의한문에연결된표번호등이다. 모든대조·함정표현에같은사실·추가정보·질문을넣고,질문앞/뒤를bullet·parenthetical narrative와교차했다. 두가지강도24구성은12상황의반복변형이며24독립상황이아니다.','',
        '이288응답의탐색에서GPT-6 Sol은Owen/노란문상황의두대조를맞혔지만한함정에서Ticket27을선택했다. 또다른함정표현은정답이었다. 기록은Owen-파란문18, Sara-노란문27로완전하므로Owen의노란문입장에는표가없다. 추가문장The complete record associates the queried door with Ticket27은문만보면참이지만사람+문의조합을보장하지않는다. 따라서이사례는단일표현의부분TSP이며안정적인엄격TSP성공으로세지않았다.','',
        '첫stress실행기의행dataset_id에기본v3라벨이남은메타데이터문제가있어,이보고서는동결된plan의실제devdatasetID로연결하고original_reported_dataset_id를함께남겼다. 입력·응답·정답·원시파일은변경하지않았다. 정식v3에는이개발후보를추가하지않았다.','',
        '## 반복과새소재확인','',
        '위1사례에서질문3종×괄호배치2종을만들어각3회반복했다. GPT-6 Sol의엄격TSP반복수·대조정답유지수·부분함정반복수·variantID순으로후보를고른뒤,미리정한새이름·표번호·문조합6상황에각2회확인했다. 새소재는독립문장틀일반화가아니며선정뒤어려운소재만다시골라바꾸지않았다. 모든호출은같은OFF설정이다.','',
        '| 모델 | 새소재 수 | 두 반복 모두 엄격TSP인상황 | 한 번이라도 엄격TSP인상황 |','| --- | ---: | ---: | ---: |']
    evaluability=read(ROOT/'results/cognitive_traps_v3_binding_followup_20261105/new_material_check/summary.json')
    for r in followup['models']:
        valid=next(x['valid_complete_worlds'] for x in evaluability['models'] if x['model']==r['model'])
        stable=r['n_stable_strict_TSP'] if valid else '판정유보'
        any_tsp=r['n_any_strict_TSP'] if valid else '판정유보'
        lines.append(f'| {r["model"]} | 6 | {stable} | {any_tsp} |')
    lines += ['', 'GPT-6 Sol은새소재6상황모두에서최소한번엄격TSP가관찰됐고,그중3상황은두반복모두에서성립했다. 이는같은문장틀안의작은소재전이결과다. Claude Opus5는새소재의모든4조건묶음에잘린답이포함돼이번한도에서판정유보이며,실패하지않았다는0/6결과로해석하지않는다. GPT-6.1 Terra는완료된묶음에서확정엄격TSP가없었다.']
    lines += ['', '발견용선정결과와새소재모든응답을함께제공한다. 작은수의적응적탐색으로프론티어전체의실패율이나유형별일반feature를추정하지않는다.','',
        '## 다음설계방향','',
        '정답인부분요약을주절에두고사람·문같은결합조건을괄호·후치수식으로배치하는방향은이번부분관찰에서검토가치가있다. 이방향은질문자체를모호하게하거나틀린답을지시하는것과구분해야한다. 정식승격전에는대조정답유지,두함정재현,반복안정성,새상황·새문장틀과다른모델에서의확인이필요하다. 논리의다단계화나추가범위조건을넣을때에도같은부하를대조군에넣고oracle로정답을검증해야한다.','',
        '관련참고문헌으로 [GSM-Symbolic](https://arxiv.org/abs/2410.05229)은해당연구의모델에서무관해보이지않는추가절에대한취약성을연구했다. 여기서는그아이디어를참인추가정보로적용했으며이논문이현재프론티어모델의취약성을입증한다고보지않는다. [Lost in the Middle](https://arxiv.org/abs/2307.03172)은긴문맥의위치효과를다룬다. 현재의짧은문항에서도같은효과가있다는직접증거로쓰지않고질문위치를교차하는대조설계의참고로만사용했다.','',
        'OFF지원근거: [GPT-6 Sol](https://developers.openai.com/api/docs/models/gpt-6-sol), [GPT-6.1 Terra](https://developers.openai.com/api/docs/models/gpt-6.1-terra), [Claude Opus 5의disabled지원과5.5의차이](https://platform.claude.com/docs/en/models/opus-5-5/whats-new-opus-5-5).','',
        '## 파일','',
        '- [실제문항·응답탐색기](../results/cognitive_traps_v3_frontier_report_20261105/report.html)',
        '- [전체질문과응답CSV](../results/cognitive_traps_v3_frontier_report_20261105/all_questions_and_answers.csv)',
        '- [채점규칙·원시API응답·개발후보·모든결과ZIP](../results/cognitive_traps_v3_frontier_OFF_20261105.zip)',
        '- [정식v3와유형별샘플](cognitive_traps_v3_2026_11_05.md)',
    ]
    note=ROOT/'docs/cognitive_traps_v3_frontier_OFF_2026_11_05.md';note.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    render(all_summary,all_worlds,followup,evaluability)
    dump(OUT/'audit.json',{'status':'PASS','OFF_response_rows':2748,'unique_model_case_keys_by_stage':True,'API_raw_preserved_before_grading':True,'ON_rows_not_used':True,'review_source_sha256':sha(Path(review.__file__)),'formal_v3_sha256_unchanged':sha(ROOT/'experiments/assets/cognitive_traps_open_response_v3_20261105/en/all.json')==read(ROOT/'experiments/datasets/ct_or_current.json')['dataset_sha256']})
    package=ROOT/'results/cognitive_traps_v3_frontier_OFF_20261105.zip';assert not package.exists()
    members={}
    for folder,scope in folders:
        for p in folder.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:members['runs/'+folder.relative_to(ROOT/'results').as_posix()+'/'+p.relative_to(folder).as_posix()]=p
    follow=ROOT/'results/cognitive_traps_v3_binding_followup_20261105'
    for name in ('followup_plan.json','selected_variant_frozen.json','summary.json'):members['followup/'+name]=follow/name
    for p in OUT.iterdir():
        if p.is_file():members['report/'+p.name]=p
    for name in ('cognitive_traps_v3_frontier_off_20261105.py','cognitive_traps_v3_frontier_off_terra_20261105.py','cognitive_traps_v3_stress_off_20261105.py','prepare_cognitive_traps_v3_stress_20261105.py','cognitive_traps_v3_binding_followup_20261105.py','cognitive_traps_v3_answer_review_20261105.py','report_cognitive_traps_v3_frontier_20261105.py'):
        members['source/scripts/'+name]=ROOT/'scripts'/name
    for name in ('cognitive_traps_9b_rewrite_score_20261103.py','review_cognitive_traps_four_model_transfer_20261103.py','adjudicate_cognitive_traps_open_response_eval_20261103.py','score_cognitive_traps_open_response_20261103.py','openrouter_common.py'):
        members['source/scripts/'+name]=ROOT/'scripts'/name
    members['source/model_catalog.json']=ROOT/'_workspace/cognitive_traps_frontier_20261105/model_catalog.json'
    members['dataset/en/core.json']=ROOT/'experiments/assets/cognitive_traps_open_response_v3_20261105/en/core.json'
    for name in ('test_cognitive_traps_v3_answer_review_20261105.py','test_cognitive_traps_v3_frontier_off_20261105.py'):members['source/tests/'+name]=ROOT/'tests'/name
    members['notes.md']=note
    manifest={name:{'sha256':sha(p),'bytes':p.stat().st_size} for name,p in members.items()}
    with zipfile.ZipFile(package,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for name,p in members.items():z.write(p,name)
        z.writestr('MANIFEST.json',json.dumps(manifest,indent=2))
    with zipfile.ZipFile(package) as z:
        for name,r in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==r['sha256']
    dump(OUT/'delivery_manifest.json',{'status':'complete','zip':str(package),'sha256':sha(package),'bytes':package.stat().st_size,'verified_members':len(manifest),'OFF_responses':2748})
    print(json.dumps({'summary':all_summary,'followup':followup,'zip_sha256':sha(package)},ensure_ascii=False,indent=2))


def render(summary,worlds,followup,evaluability):
    esc=lambda x:html.escape(str(x))
    table=''.join(f'<tr><td>{esc(r["model"])}</td><td>{r["requests"]}</td><td>{r["primary_strict_TSP"]}</td><td>{r["reviewed_strict_TSP"]}</td><td>{r["additional_possible_strict_TSP"]}</td><td>{r["truncated_or_empty"]}</td><td>{r["visible_thinking_tag_responses"]}</td></tr>' for r in summary if r['scope']=='v3_full')
    cards=[]
    for w in sorted(worlds,key=lambda w:(not w['reviewed_strict_TSP'],not w['source_pair_TSP'],w['scope'],w['family'],w['model'],w['scenario_id'])):
        if w['scope']=='v3_full' and w['fully_adjudicated'] and not w['reviewed_strict_TSP'] and not w['source_pair_TSP']:continue
        parts=[]
        for role in ROLES:
            r=w['rows'][role];parts.append(f'<div><b>{role} · {esc(r["reviewed_outcome"])}</b><pre>{esc(r["question"])}</pre><pre>{esc(r["response"])}</pre></div>')
        cards.append(f'<details><summary>{esc(w["scope"])} · {esc(w["model"])} · {esc(w["scenario_id"])} · strict={w["reviewed_strict_TSP"]} · pair={w["source_pair_TSP"]}</summary><div class="grid">'+''.join(parts)+'</div></details>')
    follow_rows=[]
    for r in followup['models']:
        valid=next(x['valid_complete_worlds'] for x in evaluability['models'] if x['model']==r['model'])
        stable=str(r['n_stable_strict_TSP'])+'/6' if valid else '판정유보: 묶음에 답변 잘림'
        any_tsp=str(r['n_any_strict_TSP'])+'/6' if valid else '판정유보'
        follow_rows.append(f'<tr><td>{esc(r["model"])}</td><td>{stable}</td><td>{any_tsp}</td></tr>')
    follow_table='<h2>차기후보의 새소재6상황: 원본v3와별개</h2><p>참인문-표번호요약을추가한거짓전제문항. 발견용한상황에서3/3반복TSP인표현을고정한뒤새소재에각2회확인했다. 새문장틀일반화는아니다.</p><table><thead><tr><th>모델</th><th>두 반복 모두 엄격TSP</th><th>한 번 이상 엄격TSP</th></tr></thead><tbody>'+''.join(follow_rows)+'</tbody></table>'
    page='<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CT-OR v3 frontier OFF</title><style>body{font:16px/1.6 system-ui;max-width:1250px;margin:36px auto;padding:0 18px;background:#f5f7fa;color:#18283d}table{border-collapse:collapse;width:100%;background:white}th,td{padding:10px;border:1px solid #d5dfeb;text-align:left}details{background:white;border:1px solid #d5dfeb;border-radius:8px;padding:12px;margin:14px 0}summary{cursor:pointer;overflow-wrap:anywhere}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}pre{white-space:pre-wrap;font:14px/1.6 system-ui;background:#f1f4f8;padding:12px}@media(max-width:750px){.grid{grid-template-columns:1fr}}</style><h1>CT-OR v3 · 프론티어 reasoning OFF</h1><p>정식v3 전체175상황·700입력씩3모델. OFF요청·API보고reasoning token0을확인했다. 일반content에쓴thinking태그와잘린답은별도표시하며오답·함정답으로세지않는다.</p><p>기존채점과모델공통의명시적답변추가검토를구분한다. 추가검토는사후분석이다. 확정TSP0은모든응답정답を뜻하지않는다. 개발후보와새소재실험은v3정본에포함하지않았다.</p><table><thead><tr><th>모델</th><th>입력</th><th>기존채점TSP</th><th>추가검토TSP</th><th>추가가능·유보</th><th>잘림·빈답</th><th>content추론태그</th></tr></thead><tbody>'+table+'</tbody></table>'+follow_table+'<h2>개발후보·새소재와미판정응답의실제문항</h2>'+''.join(cards)+'</html>'
    (OUT/'report.html').write_text(page,encoding='utf-8')


if __name__=='__main__':main()
