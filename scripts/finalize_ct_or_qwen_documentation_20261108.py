"""Write final local/Notion result sections and standard scientific figures."""
import collections
import json
from pathlib import Path
from scripts import ct_or_observed_qwen_20261108 as q
from scripts.report_ct_or_observed_qwen_20261108 import MODEL_ORDER

d=q.data;ROOT=q.ROOT;REPORT=q.OUT/'report'


def main():
    s=d.read(REPORT/'summary.json');types=d.read(ROOT/'experiments/datasets/releases/ct_or_frontier_observed/v1.1.0.json')['types']
    label=dict(zip(MODEL_ORDER,('2B','9B','27B','35B-A3B')))
    table=['| 모델 | 대조 정답 /138 | 함정 정답 /138 | 함정답 /138 | TSP | 대조 정답 중 TSP |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for m in s['models']:
        table.append(f'| {label[m["model"]]} | {m["control_correct"]} | {m["trap_correct"]} | {m["trap_lure"]} | {m["TSP"]} | {100*m["TSP_among_control_correct"]:.1f}% |')
    family_table=['| 유형 | 상황 수 | 2B TSP | 9B TSP | 27B TSP | 35B-A3B TSP |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for t in types:
        rr={r['model']:r for r in s['families']if r['family']==t['family']}
        family_table.append('| '+t['name_ko']+' | '+str(t['n_worlds'])+' | '+' | '.join(str(rr[m]['TSP'])for m in MODEL_ORDER)+' |')
    family_table.append('| **합계** | **138** | **13** | **41** | **25** | **24** |')
    manual=['| 모델 | 대조 미판정 | 함정 미판정 |','| --- | ---: | ---: |']
    for m in s['models']:manual.append(f'| {label[m["model"]]} | {m["control_manual"]} | {m["trap_manual"]} |')
    blocks=['## Qwen OFF 평가 완료',
        '**네 Qwen 모델 모두에서 대조 정답·함정답의 동시 관찰(TSP)을 확인했다.** 단, 데이터에12유형이 모두 있다는 것과 모든 모델이12유형 모두에서 TSP를 보였다는 것은 다르다.27B의 확정 TSP는3유형에 집중됐다.',
        '138상황 × 함정·대조2입력 ×4모델 = 총1,104개의 새 응답을 수집했다. 기본275입력에 대조 미확정1상황의 원문 대조를 진단용으로 추가했다. 정식 데이터 원문·정답·구성원은 바꾸지 않았다.',
        'TSP는 같은 현재 모델·실행 경로에서 대조 문항은 정답, 함정 문항은 미리 지정한 함정답인 상황이다. 다른 오답과 모호한 응답은 확정 TSP에 넣지 않았다. 아래 표는1회 관찰 결과이며 반복 안정성을 뜻하지 않는다.',
        '\n'.join(table),
        '9B는 대조131개를 맞혔지만 함정 정답은72개로 줄었고,41상황에서 TSP가 나타났다.27B도 대조131개 대비 함정 정답78개, TSP25개로 표현에 따른 성능 저하가 확인됐다.',
        '2B는 함정답95개만 보면 오류가 매우 많지만, 대조 정답 자체가29개뿐이다. 대조에서도 함정답이68개였다. 따라서95개 모두를 표현 때문에 새로 함정에 빠진 사례로 해석하면 안 되며, 대조 정답을 확인한13개 TSP를 따로 봐야 한다.',
        '35B-A3B는24개 TSP 중14개가 양화사 범위다.27B의25개는 거짓 전제13개·조건문 방향6개·범주 포함 관계6개다.9B는 거짓 전제17개·범주 포함 관계8개·조건문 방향6개에 많이 분포했다.',
        '### 유형별 TSP 상황 수',
        '다음 표는 지정 함정답만 센다.0은 이번 실행에서 확정 TSP가 없었다는 뜻이며, 완벽한 정답이나 미판정이 없었다는 뜻은 아니다. 유형별 대조 정답 분모와 실제 응답은 families.csv와 pairs.csv에 있다.',
        '\n'.join(family_table),
        '### 대조군과 판정 범위를 맞춘 확인',
        '대조·함정의 추가 정보와 질문을 맞춘108상황만 보면 TSP는2B8개·9B31개·27B18개·35B-A3B19개다. 원대조와 수정 함정을 비교한29상황의 관찰과 구분해 저장했다.',
        '네 모델이 공통으로 대조군 정답을 낸29상황에서는 TSP가2B13개, 나머지 각 모델1개였다. API세 모델이 공통으로 맞힌 대조 상황은97개다. 각 모델에서 대조를 맞힌 집합이 달라 전체 조건부 비율만으로 순위를 매기지 않는다.',
        '네 모델 모두에서 동시에 TSP로 판정된 공통 상황은0개다. 같은138상황을 사용해도 모델별 확정 TSP 상황과 유형 분포는 서로 다르다.',
        '\n'.join(manual),
        '미판정은 원시 응답과 함께 유지했으며 정답·TSP 확정 수에 넣지 않았다. 모델별 응답을 본 뒤 동의어 규칙을 바꾸지 않고 네 모델에 같은 기존 동결 채점기를 적용했다.',
        '### 실행 경로와 해석 범위',
        '2B: Qwen/Qwen3.5-2B, revision15852e8c16360a2fea060d615a32b45270f8a8fc. Colab L4, 비양자화 BF16, SDPA, batch1, greedy, seed42, native enable_thinking=false, 최대64출력토큰이다. 실제 모델·tokenizer 파일SHA와 모든 입력/출력 토큰을 보존했다.',
        '9B: DeepInfra BF16.27B: Novita BF16.35B-A3B: DeepInfra FP8. 경로를 고정하고 fallback을 막았다. temperature0·top_p1·reasoning.enabled=false·최대64출력토큰이며,828응답 모두 reasoning 토큰0과 추론 필드 부재를 확인했다. API의 가중치 revision과 chat template을 로컬 검증한 것은 아니다.',
        '2B native와 API실행,35B의FP8과MoE구조가 함께 달라지므로, 이 결과로 순수한 모델 크기 효과를 결론내릴 수 없다. 이번 확인은 고정 문항이 각 실행 경로의 Qwen에서도 함정·대조 차이를 보이는지에 대한 전이 평가다. 새 SAE·feature steering 실험은 수행하지 않았다.',
        '대조군이 미확정이었던1상황은 이번 Qwen9B·27B에서 대조 정답과 함정답이 관찰됐다. 이는 새로운 Qwen 실험 결과로만 기록하며, 과거 프론티어 선별 근거 수준이나 정식 데이터 버전을 소급 변경하지 않았다.',
        '2B의276응답을 내려받아 해시와 전체 건수를 확인한 뒤 이 작업에서 만든 Colab 세션 ctorobs1108-2b만 종료했다.',
        '### 결과 파일',
        '전체 응답 탐색기: `results/ct_or_observed_qwen_20261108/report/report.html`',
        '모델·유형·대조 근거 수준별 기계 판독 요약: `results/ct_or_observed_qwen_20261108/report/summary.json`',
        '모든138쌍×4모델의 질문·실제 답·판정: `results/ct_or_observed_qwen_20261108/report/pairs.csv`',
        '확정 TSP 문항: `results/ct_or_observed_qwen_20261108/report/TSP_pairs.json`',
        '유형별 분포: `results/ct_or_observed_qwen_20261108/report/families.csv`',
        '전체 응답·실험 계획·원시 API응답·2B모델/토큰 근거는 같은 결과 디렉터리에 보존했다. 새 평가 결과는 데이터v1.1.0의 근거를 덮어쓰지 않는다.']
    result='\n\n'.join(blocks)+'\n'
    (REPORT/'notion_results.md').write_text(result,encoding='utf-8')
    doc=ROOT/'docs/ct_or_frontier_observed_v1_1_20261108.md'
    content=doc.read_text(encoding='utf-8')
    old='QWEN_RESULTS_PENDING: 2B는 Colab L4의 고정 revision·비양자화 BF16·native thinking OFF로 실행 중이다. 9B·27B·35B-A3B의API828응답은 수집 완료했으며, 유형별·상황별 집계를 진행한다.'
    if old in content:content=content.replace(old,'QWEN_RESULTS_COMPLETE: 네 모델의1,104응답을 모두 수집·검증했다. 상세 수치와 실행 경로는 아래 평가 완료 절에 기록했다.')
    if '\n\n## Qwen OFF 평가 완료' in content:content=content.split('\n\n## Qwen OFF 평가 완료',1)[0]
    doc.write_text(content+'\n'+result,encoding='utf-8')
    d.dump(q.OUT/'native_2b/runtime_cleanup_receipt.json',{'session':'ctorobs1108-2b','status':'terminated_after_verified_download',
        'remote_rows':276,'local_rows':276,'local_behavior_sha256':d.sha(q.OUT/'native_2b/recovered/run/behavior.jsonl'),
        'other_sessions_modified':False})
    # Standard exportable plots; English labels avoid font substitution.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import Normalize
    fig,(a,b)=plt.subplots(1,2,figsize=(15,7),gridspec_kw={'width_ratios':[1,1.5]})
    x=np.arange(4);width=.24
    for offset,key,name,color in ((-1,'control_accuracy','Control correct','#277da1'),(0,'trap_accuracy','Trap correct','#43aa8b'),(1,'trap_lure_rate','Trap lure','#f3722c')):
        vals=[100*m[key]for m in s['models']];bars=a.bar(x+offset*width,vals,width,label=name,color=color)
        a.bar_label(bars,fmt='%.1f',fontsize=8)
    a.set_xticks(x,list(label.values()));a.set_ylim(0,110);a.set_ylabel('Percent of all 138 situations');a.legend(loc='upper right',fontsize=9)
    a.set_title('Fixed-panel accuracy and designated lures')
    arr=np.array([[next(r['TSP_among_control_correct']for r in s['families']if r['family']==t['family'] and r['model']==m)if any(r['family']==t['family']and r['model']==m and r['control_correct']for r in s['families'])else np.nan for m in MODEL_ORDER]for t in types])
    im=b.imshow(arr,vmin=0,vmax=1,cmap='Oranges',aspect='auto')
    b.set_xticks(range(4),list(label.values()));b.set_yticks(range(12),[t['name_en']for t in types])
    for i,t in enumerate(types):
        for j,m in enumerate(MODEL_ORDER):
            r=next(r for r in s['families']if r['family']==t['family']and r['model']==m)
            b.text(j,i,f'{r["TSP"]}/{r["control_correct"]}'if r['control_correct']else 'N/A',ha='center',va='center',fontsize=9,color='white'if r['control_correct']and r['TSP']/r['control_correct']>.65 else 'black')
    b.set_title('TSP / control-correct situations by type');fig.colorbar(im,ax=b,label='Conditional TSP rate',fraction=.03)
    fig.suptitle('CT-OR Frontier-Observed v1.1: Qwen OFF transfer (one observation per input)')
    fig.text(.5,.01,'2B: native BF16 L4; 9B/27B: hosted BF16; 35B-A3B: hosted FP8. Serving and precision differ; this is not a pure size comparison.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.03,1,.95]);fig.savefig(REPORT/'qwen_OFF_summary.png',dpi=180);fig.savefig(REPORT/'qwen_OFF_summary.pdf');plt.close(fig)
    page=REPORT/'report.html';h=page.read_text(encoding='utf-8')
    h=h.replace('<label>Model','<p><a href="qwen_OFF_summary.png">Exportable result figure</a></p><img src="qwen_OFF_summary.png" style="max-width:100%" alt="Qwen OFF results"><label>Model',1)
    page.write_text(h,encoding='utf-8')
    print(json.dumps({'documentation_complete':True,'notion_results':str(REPORT/'notion_results.md'),'plot':str(REPORT/'qwen_OFF_summary.png')}))


if __name__=='__main__':main()
