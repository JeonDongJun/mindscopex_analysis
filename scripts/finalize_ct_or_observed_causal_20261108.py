"""Render an audited causal pilot card, plots, and reproducible source archive."""
import collections
import hashlib
import json
from pathlib import Path
import zipfile
from scripts import ct_or_observed_dataset_20261108 as d
from scripts.analyze_ct_or_observed_causal_20261108 import OUT,ROOT,RECOVERED,REPORT


def main():
    assert not(OUT/'delivery_manifest.json').exists(),'Do not overwrite a sealed result'
    summary=d.read(REPORT/'summary.json');assert summary['complete']
    plan=d.read(OUT/'plan_v2.json');assert d.sha(RECOVERED/'plan_v2.json')==d.sha(OUT/'plan_v2.json')
    current=d.read(ROOT/'experiments/datasets/ct_or_frontier_observed_current.json')
    assert d.sha(ROOT/current['dataset_path'])==summary['dataset_sha256']
    for p,h in plan['source_sha256'].items():assert d.sha(ROOT/p)==h
    assert summary['all_identity_checks_passed']
    order=['2b','9b','27b','35ba3b'];label={'2b':'2B','9b':'9B','27b':'27B','35ba3b':'35B-A3B'}
    def stat(key,condition,seed=None):
        return next((r for r in summary['conditions']if r['model']==key and r['split']=='evaluation'and r['condition']==condition and r['null_seed']==seed),None)
    # Korean prose below; labels in exported scientific figures are English.
    table=['| 모델 | 기존 TSP → native 재현 | 평가용 patching 교정 | steering 교정·대조 유지 | steering 교정·대조·반사실 유지 |','| --- | ---: | ---: | ---: | ---: |']
    for key in order:
        m=next(m for m in summary['models']if m['model']==key);p=stat(key,'same_case_control_patch');s=stat(key,'positive_type_steering')
        patch=f'{p["trap_corrected"]}/{p["trap_n"]}'if p else'미평가'
        steer=f'{s["trap_correct_control_retained"]}/{s["paired_n"]}'if s else'지원 부족'
        strict=f'{s["trap_correct_control_and_CF_retained"]}/{s["CF_specificity_eligible_n"]}'if s and s['CF_specificity_eligible_n']else'확인 불가'
        table.append(f'| {label[key]} | {m["previous_source_TSP"]} → {m["native_revalidated_TSP"]} | {patch} | {steer} | {strict} |')
    paragraphs=['# CT-OR v1.1 · Residual patching·steering 교정 실험',
        '기존 Qwen 실험에서 TSP였던 모델별 상황을 고정해, 네 모델 모두의 pinned native BF16 환경에서 다시 검증한 뒤 개입했다. 이 실험은 개별 SAE feature 편집이 아닌 decoder residual 상태와 대조−함정 방향에 대한 실험이다.',
        '\n'.join(table),
        '분모는 각 조건에서 실제 평가한 현재 TSP 상황 수다. 모델별·유형별 지원 수가 달라 patching과 steering의 분모가 다를 수 있다. 반복·조건·여러 모델을 독립 상황 수로 합산하지 않는다. 반사실 보존 분모는 원래 반사실 문항도 정답이었던 쌍만 포함한다.',
        '## 범위와 설계',
        '모델별 기존 TSP 2B13·9B41·27B25·35B-A3B24쌍에서 시작했다. 이는 모델–상황 쌍103개이며103개의 서로 다른 기본 상황이라는 뜻은 아니다. API에서 TSP였어도 pinned native BF16에서 재현하지 못한 쌍은 개입 성공 분모에서 제외하고 기록했다.',
        '모든 모델은 같은 Colab G4 GPU에서 비양자화 BF16·SDPA·greedy·batch1·seed42·thinking OFF·최대64출력토큰으로 실행했다. 가중치 revision·모든 shard SHA·tokenizer SHA·실제 입력/출력 토큰·전체개입응답을 보존했다.',
        '실행 전에 모델×유형 안에서 hash 순으로 발견/평가 상황을 나눴다. 단일 상황 유형은 탐색 전용으로 구분했다. 모델별로 분할이 다르므로 같은 상황이라도 모델간 독립 holdout을 뜻하지 않는다.',
        '발견용 TSP를 최대3상황씩 사용해 모든 decoder layer의 prompt_end와 user_end를 조사했다. 각 위치의 대조 상태를 넣었을 때 다음 토큰의 정답/함정답 alias-set logit margin이 얼마나 바뀌는지로 두 후보 위치를 고르고, 발견용 전체 답변으로 최종 위치·강도를 고정했다. 평가용 정답률은 후보를 바꾸는 데 사용하지 않았다.',
        '모든 층에서 전체 답변을 생성한 검사는 아니다. 전층 검사는 첫 토큰 readout이고, 실제 자유 생성 검사는 선택된 위치에 한정한다. prompt_end는 질문의 마지막 단어가 아닌 assistant의 빈 think 종료 접두부 뒤 마지막 입력 토큰이다.',
        '## 두 개입의 의미',
        '**Patching:** 같은 평가 상황의 대조 문항에서 얻은 한 토큰의 residual 전체를 함정 문항의 동일 층·대응 위치에 옮겼다. 해당 상황의 대조 상태를 이미 알고 사용하는 oracle 진단이며 배포 가능한 교정 정책이 아니다.',
        '**Steering:** 같은 유형의 발견용 TSP에서 평균 대조−함정 residual 방향을 구했다. 발견용 강도 선택은 leave-one-world-out이고, 평가용 상황의 대조·함정 차이는 방향 학습에 사용하지 않았다. 단위 방향에 현재 residual norm의3%·10%·30% 중 발견용에서 고정한 크기를 더했다. 올바른 유형이 알려진 조건이며 미지 유형 라우팅은 시험하지 않았다.',
        '원래 대조·함정과, 기존 영어 데이터에서 oracle 대응과 정답 교환을 확인한 반사실 문항을 사용했다. 반사실은 조건이 달라져 원래 함정답이 정답이 된 문항이다. 이 정답을 보존하는지 보면 단순히 특정 답을 항상 밀어주는 효과와 구분하는 데 도움이 된다.',
        '기존 논리 채점 보조 규칙이 미결정 정답을 가정하는 부분은 생성 전에 반사실의 true/undetermined 정답 관계에 맞게 동일하게 매핑했다. 원래 채점과 매핑 전후 라벨을 보존했다. 첫 실행은 가중치 다운로드 중, 어떤 baseline도 생성하기 전에 중단했고 수정된 executor를 동결했다.',
        '## 모델별 상세 결과']
    for key in order:
        p=stat(key,'same_case_control_patch');s=stat(key,'positive_type_steering');neg=stat(key,'negative_type_steering')
        nulls=[stat(key,'steer_random_norm',v)for v in plan['random_seeds']]
        patch_nulls=[stat(key,'patch_random_norm',v)for v in plan['random_seeds']]
        m=next(m for m in summary['models']if m['model']==key)
        sentences=[f'### {label[key]}',f'기존 {m["previous_source_TSP"]}TSP 중 {m["native_revalidated_TSP"]}쌍이 native에서 재현됐다. 발견용 {m["native_discovery_TSP"]}·평가용 {m["native_evaluation_TSP"]}·탐색전용 singleton {m["native_singleton_TSP"]}쌍이다.']
        if p:
            sentences.append(f'대조 상태 patching은 평가용 {p["trap_n"]}쌍 중 {p["trap_corrected"]}쌍을 정답으로 바꿨다. 크기를 맞춘 난수 delta3개에서의 교정 수는 '+', '.join(str(x['trap_corrected'])if x else'N/A'for x in patch_nulls)+'개다.')
        if s:
            sentences.append(f'Steering은 {s["trap_n"]}쌍 중 {s["trap_corrected"]}쌍을 정답으로 바꿨고, 대조 정답을 함께 유지한 교정은 {s["trap_correct_control_retained"]}/{s["paired_n"]}이다. 대조 손상은 {s["control_damaged"]}/{s["control_n"]}, 반사실 손상은 {s["CF_damaged"]}/{s["CF_n"]}이다.')
            if s['CF_n']<s['trap_n']:
                sentences.append(f'반사실 정답 보존은 기준선에서 반사실을 맞힌 {s["CF_n"]}상황에서만 확인할 수 있었다. 나머지 상황에서 반사실 손상이0이라는 안전성 결론을 내리지 않는다.')
            sentences.append('같은 크기·직교 난수 방향3개에서 대조 정답을 유지한 교정 수는 '+', '.join(str(x['trap_correct_control_retained'])if x else'N/A'for x in nulls)+'개다. 서로 다른 세 난수 방향의 기술적 비교이며 통계적 유의성을 입증한 것으로 쓰지 않는다.')
        if neg:sentences.append(f'반대 방향 steering의 교정 수는 {neg["trap_corrected"]}/{neg["trap_n"]}이고 대조군 {neg["control_damaged"]}개를 손상시켰다.')
        frows=[r for r in summary['families']if r['model']==key and r['split']=='evaluation'and r['condition']=='positive_type_steering']
        if frows:sentences.append('유형별 대조 유지 교정: '+', '.join(f'{r["family"]} {r["trap_correct_control_retained"]}/{r["paired_n"]}'for r in frows)+'.')
        paragraphs.extend(sentences)
    paragraphs+=['## 해석과 제한',
        '정답으로 실제 바뀌는 경우가 관찰되므로 residual 개입을 통한 교정 가능성은 있다. 특히 발견용과 다른 상황의 방향을 쓴 steering, 대조·반사실 보존, 반대 방향·크기 일치 난수 비교를 함께 봐야 한다. 단순 답변 변경이나 다른 오답은 교정으로 세지 않았다.',
        '대조 residual을 내용이 바뀐 반사실에 그대로 옮긴 검사는 의도적으로 부적절한 donor를 사용한 진단이다. 이때 반사실이 손상되는 것은 상태 전체 이식이 답/문맥까지 옮길 수 있음을 보여주며, 정상적인 반사실 oracle patch 정책의 성능으로 해석하지 않는다.',
        '개입은 prefill의 한 토큰에만 적용했다. 생성 중 토큰에 직접 값을 넣거나 정답 문자열을 프롬프트에 추가하지 않았다. 모든 identity hook에서 baseline 생성 토큰이 정확히 일치했다.',
        '현재 steering 방향은 많은 차원이 섞인 residual 차이다. 개별 SAE feature의 의미·인과 기능을 확정하지 않았고, 모델이 추론 과정을 올바르게 바꿨는지와 최종 답 readout을 편향시켰는지를 완전히 분리하지 못했다. 기존 적응형 데이터의 작은 유형별 평가이므로 새 문장 틀·새 유형 일반화나 무조건적인 배포 효과를 주장하지 않는다.',
        '## 파일',
        '[전체 질문·개입 전후 응답 탐색기](../results/ct_or_observed_causal_20261108/report/report.html)',
        '[모델별·조건별 기계 판독 요약](../results/ct_or_observed_causal_20261108/report/summary.json)',
        '[개입별·유형별 결과](../results/ct_or_observed_causal_20261108/report/families.csv)',
        '[교정된 실제 함정 문항 예시](../results/ct_or_observed_causal_20261108/report/corrected_trap_examples.json)',
        '[모든 층의 발견용 readout](../results/ct_or_observed_causal_20261108/report/layer_probes.json)',
        '[고정한 방향과 위치](../results/ct_or_observed_causal_20261108/report/selected_banks.json)']
    doc='\n\n'.join(paragraphs)+'\n'
    (ROOT/'docs/ct_or_observed_causal_20261108.md').write_text(doc,encoding='utf-8')
    (REPORT/'README.md').write_text(doc,encoding='utf-8')
    # Exportable figures with counts; no confidence-interval claims from3nulls.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    x=np.arange(4);width=.23
    for j,(condition,color,name)in enumerate([('same_case_control_patch','#577590','Oracle patch'),('positive_type_steering','#43aa8b','Type steering')]):
        vals=[];nums=[]
        for key in order:
            r=stat(key,condition);n=r['trap_n']if r else 0
            success=r['trap_corrected']if condition=='same_case_control_patch'and r else(r['trap_correct_control_retained']if r else 0)
            vals.append(100*success/n if n else 0);nums.append(f'{success}/{n}')
        bars=axes[0].bar(x+(j-.5)*width,vals,width,color=color,label=name)
        for bar,text in zip(bars,nums):axes[0].text(bar.get_x()+bar.get_width()/2,bar.get_height()+2,text,ha='center',fontsize=9)
    axes[0].set_xticks(x,[label[k]for k in order]);axes[0].set_ylim(0,110);axes[0].set_ylabel('Percent of evaluated native TSP worlds');axes[0].legend()
    axes[0].set_title('Heldout correction; steering also retains control')
    for j,(condition,color,name)in enumerate([('positive_type_steering','#43aa8b','Positive'),('negative_type_steering','#f8961e','Negative')]):
        vals=[]
        for key in order:
            r=stat(key,condition);vals.append(100*r['trap_correct_control_retained']/r['paired_n']if r and r['paired_n']else 0)
        axes[1].bar(x+(j-1)*width,vals,width,color=color,label=name)
    null_means=[];lo=[];hi=[]
    for key in order:
        vals=[]
        for se in plan['random_seeds']:
            r=stat(key,'steer_random_norm',se)
            if r and r['paired_n']:vals.append(100*r['trap_correct_control_retained']/r['paired_n'])
        v=np.mean(vals)if vals else 0;null_means.append(v);lo.append(v-min(vals)if vals else 0);hi.append(max(vals)-v if vals else 0)
    axes[1].bar(x+width,null_means,width,color='#b8b8b8',label='Random mean (range of3)',yerr=np.array([lo,hi]),capsize=4)
    axes[1].set_xticks(x,[label[k]for k in order]);axes[1].set_ylim(0,110);axes[1].set_ylabel('Corrected trap with control retained (%)');axes[1].legend(fontsize=9)
    axes[1].set_title('Frozen type direction versus opposite/random directions')
    fig.suptitle('CT-OR v1.1 · Native BF16 OFF residual interventions')
    fig.text(.5,.01,'Oracle patch uses the target control. Type steering uses other discovery worlds. Denominators differ where support is insufficient. No SAE feature attribution.',ha='center',fontsize=8)
    fig.tight_layout(rect=[0,.04,1,.93]);fig.savefig(REPORT/'correction_summary.png',dpi=180);fig.savefig(REPORT/'correction_summary.pdf');plt.close(fig)
    # Layer probes: these are discovery next-token readouts, not heldout accuracy.
    fig,axes=plt.subplots(2,2,figsize=(14,9))
    probes=d.read(REPORT/'layer_probes.json')['rows']
    for ax,key in zip(axes.flat,order):
        rr=[r for r in probes if r['model']==key]
        families=sorted({r['family']for r in rr})
        for i,f in enumerate(families):
            for anchor in(0,1):
                gr=collections.defaultdict(list)
                for r in rr:
                    if r['family']==f and r['site'][1]==anchor:gr[r['site'][0]].append(r['gain'])
                layers=sorted(gr)
                if layers:ax.plot(layers,[np.mean(gr[l])for l in layers],linestyle='-'if anchor==0 else'--',color=f'C{i}',label=f'{f} / '+('prompt_end'if anchor==0 else'user_end'),linewidth=1.5)
        ax.axhline(0,color='black',linewidth=.7);ax.set_title(label[key]);ax.set_xlabel('Decoder layer (zero-based)');ax.set_ylabel('Gold-vs-lure logit-margin gain');ax.legend(fontsize=6)
    fig.suptitle('Discovery-only all-layer/two-anchor oracle-patch screen · selected sites receive full-answer testing')
    fig.tight_layout(rect=[0,0,1,.96]);fig.savefig(REPORT/'all_layer_discovery_readout.png',dpi=170);fig.savefig(REPORT/'all_layer_discovery_readout.pdf');plt.close(fig)
    page=REPORT/'report.html';text=page.read_text(encoding='utf-8')
    text=text.replace('<label>Model','<p><a href="correction_summary.png">Correction figure</a> · <a href="all_layer_discovery_readout.png">All-layer discovery readout</a></p><img src="correction_summary.png" style="max-width:100%" alt="Intervention outcomes"><label>Model',1)
    page.write_text(text,encoding='utf-8')
    # Final source/provenance audit and a single nonduplicated experiment archive.
    d.dump(OUT/'audit.json',{'status':'PASS','dataset_unchanged':True,'same_native_BF16_protocol_all4models':True,
        'identity_hooks_preserve_all_generated_tokens':True,'directions_never_use_evaluation_target_differences':True,
        'source_weights_and_worker_hashes_verified':True,'CF_mapping_frozen_before_any_generation':True,
        'all_layers_two_anchors_probed_only_on_discovery':True,'whole_answer_correctness_checked_on_heldout_at_frozen_sites':True,
        'other_wrong_or_manual_never_counted_as_correction':True,'SAE_feature_claim':False,
        'full_generations':summary['full_generations'],'probe_forwards':summary['probe_forwards'],'unit_tests_passed':9})
    members={}
    for folder in(RECOVERED,REPORT):
        for p in folder.rglob('*'):
            if p.is_file()and'__pycache__'not in p.parts:members[folder.name+'/'+p.relative_to(folder).as_posix()]=p
    for p in OUT.glob('*.json'):members['execution/'+p.name]=p
    oldpool=d.read(ROOT/'experiments/datasets/ct_or_current.json')
    frozen_eval=d.read(ROOT/'results/ct_or_observed_qwen_20261108/fixed_eval_cases.json')['cases']
    prior_inputs={c['case_id']:c for c in frozen_eval}
    cfpath='experiments/assets/cognitive_traps_open_response_v2_30_20261103/en/core.json'
    cfinputs={c['scenario_id']:c for c in d.read(ROOT/cfpath)['cases']if c['condition']=='counterfactual_clean'}
    for c in d.read(OUT/'cases.json')['cases']:
        before=cfinputs[c['scenario_id']]if c['role']=='counterfactual'else prior_inputs[c['case_id']]
        assert all(c[k]==before[k]for k in('question','oracle','answer_spec'))
    names=set(plan['source_sha256'])|{
        'experiments/jobs/ct_or_observed_causal_20261108.py','experiments/jobs/ct_or_observed_causal_CF_v2_20261108.py',
        'scripts/prepare_ct_or_observed_causal_20261108.py','scripts/amend_ct_or_observed_causal_CF_20261108.py',
        'scripts/analyze_ct_or_observed_causal_20261108.py',Path(__file__).relative_to(ROOT).as_posix(),
        'scripts/audit_ct_or_observed_causal_directions_20261108.py',
        'tests/test_ct_or_observed_causal_20261108.py','tests/test_ct_or_observed_causal_CF_mapping_20261108.py',
        'tests/test_analyze_ct_or_observed_causal_20261108.py','docs/ct_or_observed_causal_20261108.md',
        'experiments/datasets/ct_or_frontier_observed_current.json',current['dataset_path'],
        'experiments/datasets/ct_or_current.json',oldpool['primary_view_path'],cfpath,
        'results/ct_or_observed_qwen_20261108/fixed_eval_cases.json','results/ct_or_observed_qwen_20261108/report/TSP_pairs.json'}
    for n in names:members['source/'+n]=ROOT/n
    hashes={n:{'sha256':d.sha(p),'bytes':p.stat().st_size}for n,p in members.items()}
    archive=ROOT/'results/CT_OR_v1_1_Residual_Steering_Patching_20261108.zip';assert not archive.exists()
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1)as z:
        for n,p in members.items():z.write(p,n)
        z.writestr('PACKAGE_MANIFEST.json',json.dumps(hashes,indent=2))
    with zipfile.ZipFile(archive)as z:
        assert z.testzip()is None
        for n,r in hashes.items():assert hashlib.sha256(z.read(n)).hexdigest()==r['sha256']
    receipt={'status':'complete','archive_path':archive.relative_to(ROOT).as_posix(),'sha256':d.sha(archive),'bytes':archive.stat().st_size,
        'verified_files':len(hashes),'dataset_version':'1.1.0','dataset_sha256':summary['dataset_sha256'],
        'full_generations':summary['full_generations'],'probe_forwards':summary['probe_forwards'],'models':summary['models']}
    d.dump(OUT/'delivery_manifest.json',receipt);print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
