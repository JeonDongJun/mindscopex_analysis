"""Freeze release metadata and derive the dataset card from actual case records."""
import collections
import json
from pathlib import Path
from scripts import ct_or_observed_dataset_20261108 as d

ROOT=d.ROOT


def main():
    pointer=d.read(ROOT/'experiments/datasets/ct_or_frontier_observed_current.json')
    path=ROOT/pointer['dataset_path'];assert d.sha(path)==pointer['dataset_sha256']
    core=d.read(path);traps=[c for c in core['cases'] if c['role']=='trap']
    counts=collections.Counter(c['scenario_id'] for c in traps)
    assert len(counts)==138 and set(counts.values())=={1}
    taxonomy=d.read(path.parents[1]/'taxonomy.json')['types'];families=collections.Counter(c['family'] for c in traps)
    assert len(families)==12 and sum(families.values())==138
    typed=[]
    for t in taxonomy:
        cc=[c for c in traps if c['family']==t['family']]
        typed.append({'family':t['family'],'name_ko':t['name_ko'],'name_en':t['name_en'],
            'description_ko':t['target_error_ko'],'n_worlds':len(cc),
            'matched_control_confirmed':sum(c['matched_information_control'] for c in cc),
            'source_control_only_confirmed':sum(c['correct_control_confirmed'] and not c['matched_information_control'] for c in cc),
            'control_unconfirmed':sum(not c['correct_control_confirmed'] for c in cc)})
    assert sum(t['matched_control_confirmed'] for t in typed)==108
    assert sum(t['source_control_only_confirmed'] for t in typed)==29
    assert sum(t['control_unconfirmed'] for t in typed)==1
    delivery=d.read(ROOT/'results/cognitive_traps_remaining_search_20261108/current_delivery_manifest.json')
    release={'dataset_id':'CT-OR-Frontier-Observed-v1.1','version':'1.1.0','status':'frozen',
        'release_date':'2026-11-08','source_parent':'CT-OR-v3','source_parent_worlds':175,
        'previous_version':'1.0.0','previous_worlds':111,'added_worlds':27,'n_worlds':138,'n_types':12,
        'n_inputs':275,'n_traps':138,'n_controls':137,'paired_control_confirmed_worlds':137,'control_unconfirmed_worlds':1,
        'dataset_path':pointer['dataset_path'],'dataset_sha256':pointer['dataset_sha256'],
        'release_manifest_sha256':pointer['manifest_sha256'],'archive_path':str(Path(delivery['full_dataset_zip']).relative_to(ROOT)).replace('\\','/'),
        'archive_sha256':delivery['sha256'],'language':'en','response_format':'short_open_response',
        'unit':'unique parent/scenario world; expressions/repeats/models are nested observations',
        'selection':'at least one valid OFF designated-lure observation in the approved frontier models, with explicit control-evidence tier',
        'types':typed,'evaluation_extra_control':'One diagnostic original control may be added in a separately frozen evaluation plan; this does not alter the275-input release.',
        'version_policy':{'major':'Change task definitions, oracle/gold/lure, inclusion meaning, or sample unit.',
            'minor':'Add/remove situations or change actual question wording; preserve prior release.',
            'patch':'Documentation/metadata correction only with unchanged questions, answers, and memberships.',
            'evaluation':'New results and Qwen labels live in new experiment IDs, never overwrite selection evidence or bump dataset version merely for evaluation.'}}
    reg=ROOT/'experiments/datasets/releases/ct_or_frontier_observed/v1.1.0.json'
    if reg.exists():assert d.read(reg)==release
    else:d.dump(reg,release)
    old=ROOT/'experiments/assets/cognitive_traps_frontier_observed_v1_20261108/release/en/core.json'
    versions={'dataset_family':'CT-OR-Frontier-Observed','current_version':'1.1.0',
        'current_pointer':'experiments/datasets/ct_or_frontier_observed_current.json',
        'versions':[{'version':'1.0.0','n_worlds':111,'n_inputs':222,'dataset_path':old.relative_to(ROOT).as_posix(),'dataset_sha256':d.sha(old),'status':'preserved'},
            {'version':'1.1.0','n_worlds':138,'n_inputs':275,'release_record':reg.relative_to(ROOT).as_posix(),'release_record_sha256':d.sha(reg),'status':'current_frozen'}]}
    d.dump(ROOT/'experiments/datasets/ct_or_frontier_observed_versions.json',versions)
    table=['| 유형 | 상황 수 | 설명 |','| --- | ---: | --- |']
    for t in typed:table.append(f'| {t["name_ko"]} (`{t["family"]}`) | {t["n_worlds"]} | {t["description_ko"]} |')
    table.append('| **합계** | **138** | **12유형 모두 포함** |')
    body=['## 현재 버전과 집계 단위',
        '**CT-OR Frontier-Observed v1.1.0**은 영어 주관식 138상황·12유형의 고정 선별판이다. 기존 v1.0.0의111상황을 보존하고, 남은64상황에 최대3개 추가 표현을 시험해27상황을 추가했다. 나머지37상황은 미관찰로 보존했다.',
        '한 상황은 동일한 사실·질문 대상·정답을 공유하는 하나의 parent/scenario다. 함정과 대조, 문장 변형, 여러 모델 응답, 반복 관찰은 독립 상황으로 세지 않는다. 모든 유형이 있으나 유형별2~18상황으로 균형 집합은 아니다.',
        '## 유형별 상황 수와 설명','\n'.join(table),
        '## 대조군 근거 수준과 입력 수',
        '대응 대조군 정답 확인108상황, 원대조군 정답 확인29상황, 대조 정답 미확정1상황이다. 마지막1개는 함정답 관찰만으로 포함했으므로 TSP로 확정하지 않는다.',
        '기본 입력은 대조·함정137쌍(274입력)과 대조 미확정 상황의 함정1개, 총275개다. 대조 정답을 요구하는 분석은 correct_control_confirmed=true인137상황을 사용한다. 추가 정보와 질문을 맞춘 대응 대조만 원하는 분석은 matched_information_control=true인108상황을 사용한다.',
        '원대조군 정답 확인29상황은 수정 표현의 대응 대조군 정답을 확인한108상황과 구분한다. 이 근거 수준은 프론티어 선별 당시의 기록이며, Qwen에서 대조군을 맞히거나 함정답을 내는지는 새 응답으로 다시 판정한다.',
        '1회 관찰은 반복 재현성이나 문장 구조의 인과적 증명을 뜻하지 않는다. 적응적으로 선별한 도전 집합이므로 일반적인 모델 실패율을 추정하는 무작위 벤치마크와 구분한다.',
        '## 버전 관리',
        'v1.0.0:111상황·222입력. v1.1.0:138상황·275입력. 이번 문서화와 Qwen 평가를 위해 원문을 바꾸거나 불필요하게 데이터 버전을 올리지 않고, 현재 v1.1.0을 SHA와 함께 동결했다.',
        '정답·oracle·포함 기준·샘플 단위 변경은 major, 상황 추가/삭제·실제 문장 변경은 minor, 문항/정답/구성원이 같은 문서·메타데이터 수정은 patch로 기록한다. 새 모델 평가 결과는 별도 실험 ID에 저장하며 데이터 버전이나 과거 결과를 덮어쓰지 않는다.',
        f'현재 데이터 경로: `{pointer["dataset_path"]}`',
        f'데이터 SHA-256: `{pointer["dataset_sha256"]}`',
        f'배포 ZIP SHA-256: `{delivery["sha256"]}`',
        '버전 이력: `experiments/datasets/ct_or_frontier_observed_versions.json`. 버전별 고정 기록: `experiments/datasets/releases/ct_or_frontier_observed/v1.1.0.json`.',
        '## Qwen 함정·대조 평가',
        'QWEN_RESULTS_PENDING: 2B는 Colab L4의 고정 revision·비양자화 BF16·native thinking OFF로 실행 중이다. 9B·27B·35B-A3B의API828응답은 수집 완료했으며, 유형별·상황별 집계를 진행한다.',
        '평가에서는 동일한 고정138상황을 사용한다. 기본275입력에 대조 미확정1상황의 원문 대조를 진단용으로 추가해 모델당276입력이다. 진단 입력은 실험 계획에만 추가하며 정식 데이터275입력을 변경하지 않는다.',
        '한 호출에 한 문항을 넣고 매번 새 문맥을 사용한다. 정답·함정답·oracle은 모델 입력에 넣지 않는다. OFF, 최대64출력토큰, 새 응답으로만 평가하며, 대조 정답+함정 지정 오답을 동시에 만족할 때 해당 모델의 TSP로 센다. 단순한 다른 오답·잘림·오류·미판정은 함정 성공으로 세지 않는다.',
        '9B는 DeepInfra BF16,27B는 Novita BF16,35B-A3B는 DeepInfra FP8 경로를 고정했다. API의 가중치 revision·chat template을 로컬에서 검증한 것은 아니며,2B의 native 실행과도 프로토콜이 다르다. 따라서 네 모델 결과로 순수한 크기 효과나 정밀도 효과를 분리했다고 주장하지 않는다.',
        '모델별 대조 정답률·함정 정답률·지정 함정답률·TSP 수와 유형별 분포를 보고한다. 모델마다 대조 정답 집합이 다르므로 공통 대조 정답 상황에서도 비교하고, 유형 수 불균형을 반영해 전체 합산과 유형별 결과를 함께 기록한다.',
        '결과 디렉터리: `results/ct_or_observed_qwen_20261108`.2B의원시토큰·모델revision·가중치SHA,API의실제응답·generation ID·제공경로·OFF telemetry를보존한다.']
    content='\n\n'.join(body)+'\n'
    (ROOT/'docs/ct_or_frontier_observed_v1_1_20261108.md').write_text(content,encoding='utf-8')
    d.dump(ROOT/'_workspace/ct_or_observed_qwen_20261108/notion_draft.json',{'title':'CT-OR Frontier-Observed v1.1.0 · 138상황·12유형과 Qwen OFF 검증','content':content})
    print(json.dumps({'release_record':reg.relative_to(ROOT).as_posix(),'types':typed,'notion_content_ready':True},ensure_ascii=False))


if __name__=='__main__':main()
