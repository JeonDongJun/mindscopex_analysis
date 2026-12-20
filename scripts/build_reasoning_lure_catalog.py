"""Build a self-contained, searchable HTML catalog of normalized lure datasets."""

from __future__ import annotations

import html
import json
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "src" / "mindscopex_analysis" / "data"
OUTPUT = ROOT / "docs" / "reasoning_lure_catalog.html"


def collect_datasets() -> list[dict[str, Any]]:
    datasets: list[dict[str, Any]] = []
    for path in sorted(DATA_DIR.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        cases = payload.get("cases", [])
        family_counts = payload.get("family_counts") or dict(
            Counter(case.get("family", "") for case in cases)
        )
        datasets.append(
            {
                "id": path.stem,
                "title": payload.get("title", path.stem),
                "description": payload.get("description", ""),
                "task_kind": payload.get("task_kind", ""),
                "scoring": payload.get("scoring", ""),
                "family_counts": family_counts,
                "source": payload.get("source", {}),
                "cases": [
                    {
                        "case_id": case.get("case_id", ""),
                        "family": case.get("family", ""),
                        "condition": case.get("condition") or "unspecified",
                        "pair_id": case.get("pair_id", ""),
                        "template_id": case.get("template_id", ""),
                        "question": case.get("question", ""),
                        "correct_answer": case.get("correct_answer", ""),
                        "lure_answer": case.get("lure_answer", ""),
                        "control_question": case.get("control_question", ""),
                        "reference_answer": case.get("reference_answer", ""),
                        "rationale": case.get("rationale", ""),
                        "note": case.get("note", ""),
                    }
                    for case in cases
                ],
            }
        )
    return datasets


def build_html(datasets: list[dict[str, Any]]) -> str:
    raw = json.dumps(datasets, ensure_ascii=False, separators=(",", ":"))
    # Prevent JSON strings from closing the data script element.
    raw = raw.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    title = "Reasoning-lure 데이터셋 카탈로그"
    return f'''<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root {{ color-scheme: light; --ink:#17212b; --muted:#5b6774; --line:#d9e0e7; --paper:#fff; --wash:#f3f6f8; --accent:#126b65; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; color:var(--ink); background:var(--wash); font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif; }}
header {{ background:#123d3b; color:white; padding:28px max(22px,calc((100vw - 1320px)/2)); }}
header h1 {{ margin:0 0 6px; font-size:25px; }} header p {{ margin:0; max-width:900px; color:#d5e7e4; }}
main {{ max-width:1320px; margin:22px auto; padding:0 18px 60px; }}
.filters {{ position:sticky; top:0; z-index:2; background:var(--paper); border:1px solid var(--line); border-radius:12px; padding:14px; display:grid; grid-template-columns:minmax(200px,2fr) repeat(3,minmax(150px,1fr)); gap:10px; box-shadow:0 5px 18px #1828380a; }}
input,select,button {{ font:inherit; color:inherit; border:1px solid #c8d2dc; border-radius:8px; padding:9px 10px; background:white; }}
.summary {{ margin:14px 2px; color:var(--muted); }}
.glossary {{ background:white; border:1px solid var(--line); border-radius:10px; padding:12px 15px; margin-bottom:12px; }}
.glossary summary {{ cursor:pointer; color:var(--accent); font-weight:700; }} .glossary h2 {{ margin-top:14px; }} .glossary p {{ margin:6px 0; color:var(--muted); }}
.datasets {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(250px,1fr)); gap:10px; margin:16px 0 26px; }}
.dataset {{ background:white; border:1px solid var(--line); border-radius:10px; padding:12px 14px; }}
.dataset h3 {{ font-size:14px; margin:0 0 4px; overflow-wrap:anywhere; }} .dataset p {{ color:var(--muted); margin:0; font-size:13px; }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(min(100%,440px),1fr)); gap:12px; }}
article {{ background:var(--paper); border:1px solid var(--line); border-radius:12px; padding:16px; min-width:0; }}
.meta {{ display:flex; flex-wrap:wrap; gap:6px; margin-bottom:10px; }}
.tag {{ background:#e7f2f0; color:#174e49; border-radius:20px; padding:2px 8px; font-size:12px; }}
.id {{ color:var(--muted); font:12px ui-monospace,monospace; overflow-wrap:anywhere; }}
h2 {{ font-size:16px; margin:11px 0 5px; }}
.question {{ white-space:pre-wrap; overflow-wrap:anywhere; }}
.answers {{ display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-top:12px; }}
.answer {{ border-radius:8px; padding:9px; background:#eff6f3; overflow-wrap:anywhere; }} .answer.lure {{ background:#fff2e8; }}
.answer b {{ display:block; font-size:11px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); margin-bottom:3px; }}
details {{ margin-top:10px; border-top:1px solid var(--line); padding-top:8px; }} summary {{ cursor:pointer; color:var(--accent); font-weight:600; }}
.detail {{ white-space:pre-wrap; overflow-wrap:anywhere; color:#344250; margin:8px 0 0; font-size:14px; }}
.empty {{ background:white; border-radius:10px; padding:24px; color:var(--muted); }}
.more {{ display:block; margin:18px auto; min-width:180px; cursor:pointer; background:var(--accent); color:white; border-color:var(--accent); }}
.hidden {{ display:none; }}
@media(max-width:760px) {{ .filters {{ position:static; grid-template-columns:1fr 1fr; }} .filters input {{ grid-column:1/-1; }} header {{ padding:22px; }} }}
</style>
</head>
<body>
<header><h1>{html.escape(title)}</h1><p>정규화된 레포 데이터 JSON을 이 파일 안에 담았습니다. 네트워크 연결 없이 검색하고 데이터셋·family·condition별로 문항을 살펴볼 수 있습니다. 같은 pair나 wording 변형은 독립 문항 수로 중복 해석하지 마세요.</p></header>
<main>
<details class="glossary"><summary>family · condition 설명</summary>
<p><b>family</b>는 데이터셋 내부에서 문항을 묶는 이름이며 계열마다 뜻하는 축이 다릅니다. CRT는 <code>crt_difference</code>(합계·차이), <code>crt_rate</code>(작업률), <code>crt_growth</code>(배가 성장), <code>crt_counting</code>(경우·개수), <code>crt_percentage</code>/<code>crt_arithmetic</code>(산술), <code>crt_verbal</code>(언어 추론)을 씁니다.</p>
<p>Goal-Affordance v1/v2.1: <code>target_transport</code>(대상을 이동), <code>tool_transport</code>(도구를 가져감), <code>required_resource</code>(필수 자원), <code>agent_capability</code>(자격 있는 행위자), <code>prerequisite_state</code>(먼저 만들 상태), <code>means_end_conflict</code>(효율과 목표 충돌). v2: <code>stipulated_resource_binding</code>(규정 자원), <code>entity_swap_tracking</code>(지정 개체 추적), <code>authorization_binding</code>(역할 권한), <code>ordering_dependency</code>(선행 순서), <code>capacity_compatibility</code>(용량·호환성). Canonical의 <code>months</code>, <code>race</code> 등은 유명 퍼즐 이름이며 공통 연산 태그가 아닙니다.</p>
<p><b>condition</b>은 pair/scenario 안의 조건 변형입니다. Goal-Affordance: <code>hostile</code>(미끼 단서), <code>explicit</code>(규칙 연결을 직접 밝힘), <code>neutral</code>(미끼 약화/제거), <code>counterfactual</code>(목표를 바꿔 lure 행동이 정답이 됨). Canonical: <code>original</code>(유명 원형), <code>backgrounded</code>(수정 조건을 덜 두드러지게 함), <code>focused</code>(수정을 강조). Clean-twin·후보 파일은 <code>trap</code>/<code>clean_twin</code> 또는 <code>trap</code>/<code>clean</code>을 씁니다.</p>
<p>Dose 데이터의 <code>none</code>/<code>weak</code>/<code>strong</code> 또는 <code>absent</code>/<code>offered</code>/<code>immediate</code>는 미끼 단서 강도·즉시성 조작입니다. 값이 없는 legacy condition은 <code>unspecified</code>로 표시하며, dose의 <code>none</code>과 다릅니다. 조건명은 조작 이름이지 정답 여부나 모델 성능 라벨이 아닙니다. 세부 정의와 데이터 계열별 의미는 레포의 <code>docs/reasoning_lure_taxonomy.md</code>를 참고하세요.</p>
</details>
<section class="filters" aria-label="문항 필터">
<input id="search" type="search" placeholder="질문, 정답, lure, case ID 검색" aria-label="문항 검색">
<select id="dataset"><option value="">모든 데이터셋</option></select>
<select id="family"><option value="">모든 family</option></select>
<select id="condition"><option value="">모든 condition</option></select>
</section>
<div id="summary" class="summary" role="status"></div>
<section id="datasets" class="datasets" aria-label="데이터셋 목록"></section>
<section id="cards" class="cards" aria-live="polite"></section>
<div id="empty" class="empty hidden">조건에 맞는 문항이 없습니다.</div>
<button id="more" class="more hidden" type="button">문항 더 보기</button>
</main>
<script id="catalog-data" type="application/json">{raw}</script>
<script>
const DATA = JSON.parse(document.getElementById('catalog-data').textContent);
const PAGE_SIZE = 60;
const allCases = DATA.flatMap(d => d.cases.map(c => ({{...c, dataset_id:d.id, dataset_title:d.title, task_kind:d.task_kind, scoring:d.scoring}})));
const $ = id => document.getElementById(id);
const datasetSelect = $('dataset'), familySelect = $('family'), conditionSelect = $('condition');
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
const unique = xs => [...new Set(xs.filter(Boolean))].sort((a,b)=>String(a).localeCompare(String(b)));
for (const d of DATA) {{ const o=document.createElement('option'); o.value=d.id; o.textContent=`${{d.id}} (${{d.cases.length}})`; datasetSelect.append(o); }}
for (const v of unique(allCases.map(c=>c.family))) {{ const o=document.createElement('option'); o.value=v; o.textContent=v; familySelect.append(o); }}
for (const v of unique(allCases.map(c=>c.condition))) {{ const o=document.createElement('option'); o.value=v; o.textContent=v; conditionSelect.append(o); }}
$('datasets').innerHTML = DATA.map(d => `<div class="dataset"><h3>${{esc(d.id)}}</h3><p>${{d.cases.length}} cases · ${{esc(d.task_kind)}} · ${{esc(d.scoring)}}</p>${{Object.keys(d.family_counts).length?`<p>family: ${{Object.entries(d.family_counts).map(([k,v])=>`${{esc(k)}} ${{v}}`).join(' · ')}}</p>`:''}}${{d.description?`<details><summary>설명</summary><p>${{esc(d.description)}}</p></details>`:''}}</div>`).join('');
let shown = PAGE_SIZE;
function matches(c) {{
 const q=$('search').value.trim().toLocaleLowerCase();
 return (!datasetSelect.value || c.dataset_id===datasetSelect.value)
 && (!familySelect.value || c.family===familySelect.value)
 && (!conditionSelect.value || c.condition===conditionSelect.value)
 && (!q || [c.dataset_id,c.case_id,c.family,c.condition,c.question,c.correct_answer,c.lure_answer,c.rationale,c.note,c.reference_answer].join(' ').toLocaleLowerCase().includes(q));
}}
function card(c) {{
 const answerBlock = (label,value,kind='') => value ? `<div class="answer ${{kind}}"><b>${{label}}</b>${{esc(value)}}</div>` : '';
 const extras = [['Rationale',c.rationale],['Control question',c.control_question],['Reference answer',c.reference_answer],['Note',c.note],['Pair / template',[c.pair_id,c.template_id].filter(Boolean).join(' · ')]];
 const details=extras.filter(([,v])=>v).map(([k,v])=>`<p class="detail"><b>${{k}}:</b> ${{esc(v)}}</p>`).join('');
 return `<article><div class="meta"><span class="tag">${{esc(c.dataset_id)}}</span>${{c.family?`<span class="tag">${{esc(c.family)}}</span>`:''}}${{c.condition?`<span class="tag">${{esc(c.condition)}}</span>`:''}}<span class="tag">${{esc(c.task_kind)}} / ${{esc(c.scoring)}}</span></div><div class="id">${{esc(c.case_id)}}</div><h2>Question</h2><div class="question">${{esc(c.question)}}</div><div class="answers">${{answerBlock('Correct answer',c.correct_answer)}}${{answerBlock('Lure answer',c.lure_answer,'lure')}}</div>${{details?`<details><summary>Rationale, controls & metadata</summary>${{details}}</details>`:''}}</article>`;
}}
function render(reset=false) {{
 if(reset) shown=PAGE_SIZE;
 const rows=allCases.filter(matches), slice=rows.slice(0,shown);
 $('summary').textContent=`${{DATA.length}}개 JSON 데이터셋 · ${{allCases.length.toLocaleString()}}개 case · 현재 ${{rows.length.toLocaleString()}}개 일치`;
 $('cards').innerHTML=slice.map(card).join('');
 $('empty').classList.toggle('hidden',rows.length!==0);
 $('more').classList.toggle('hidden',shown>=rows.length);
}}
for(const control of [datasetSelect,familySelect,conditionSelect]) control.addEventListener('change',()=>render(true));
$('search').addEventListener('input',()=>render(true));
$('more').addEventListener('click',()=>{{shown+=PAGE_SIZE;render();}});
render(true);
</script>
</body>
</html>
'''


def main() -> None:
    datasets = collect_datasets()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(build_html(datasets), encoding="utf-8")
    total = sum(len(dataset["cases"]) for dataset in datasets)
    print(f"Wrote {OUTPUT.relative_to(ROOT)}: {len(datasets)} datasets, {total} cases")


if __name__ == "__main__":
    main()
