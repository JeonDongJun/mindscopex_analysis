"""Build a self-contained HTML report from comparable Hagendorff J-lens runs."""

# ruff: noqa: E501

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from mindscopex_analysis.j_lens_analysis import compare_j_lens_to_logit_lens

MODEL_ORDER = {
    "Qwen/Qwen3.5-2B": 0,
    "Qwen/Qwen3.5-9B": 1,
    "Qwen/Qwen3.5-27B": 2,
    "Qwen/Qwen3.5-35B-A3B": 3,
}


def _model_label(model_id: str) -> str:
    return model_id.rsplit("/", 1)[-1].replace("Qwen3.5-", "")


def _finite(value: Any) -> float | None:
    number = float(value)
    return number if math.isfinite(number) else None


def _family_behavior(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_case: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row["condition"] == "hostile":
            by_case.setdefault(str(row["case_id"]), row)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in by_case.values():
        grouped[str(row["family"])].append(row)
    return [
        {
            "family": family.replace("crt_", ""),
            "n": len(group),
            "lure": sum(float(row["hostile_choice_margin"]) > 0 for row in group),
        }
        for family, group in sorted(grouped.items())
    ]


def load_run(run_dir: Path) -> dict[str, Any]:
    artifacts = run_dir / "artifacts"
    summary = json.loads((artifacts / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((artifacts / "manifest.json").read_text(encoding="utf-8"))
    rows = json.loads((artifacts / "j_lens_readouts.json").read_text(encoding="utf-8"))
    comparisons = summary.get("lens_comparison") or compare_j_lens_to_logit_lens(rows)
    comparisons = [
        {
            **item,
            "j_final_correlation": _finite(item["j_final_correlation"]),
            "logit_lens_final_correlation": _finite(
                item["logit_lens_final_correlation"]
            ),
        }
        for item in comparisons
    ]
    valid_corr = [item for item in comparisons if item["j_final_correlation"] is not None]
    best_j = max(valid_corr, key=lambda item: item["j_final_correlation"], default=None)
    valid_delta = [
        item
        for item in comparisons
        if item["j_final_correlation"] is not None
        and item["logit_lens_final_correlation"] is not None
    ]
    best_delta = max(
        valid_delta,
        key=lambda item: item["j_final_correlation"]
        - item["logit_lens_final_correlation"],
        default=None,
    )
    return {
        "model_id": summary["model_id"],
        "label": _model_label(summary["model_id"]),
        "run": run_dir.name,
        "n_fit": summary["n_fit_cases"],
        "n_eval": summary["n_eval_cases"],
        "lure": summary["n_hostile_lure_preferred"],
        "behavior_valid": summary["n_behavior_valid_pairs"],
        "family_behavior": _family_behavior(rows),
        "layers": manifest["source_layers"],
        "target_layer": manifest["target_layer"],
        "positions": manifest["positions"],
        "elapsed_seconds": manifest.get("elapsed_seconds"),
        "gpu": manifest.get("cuda_device"),
        "finished_at": manifest.get("finished_at"),
        "comparisons": comparisons,
        "best_j": best_j,
        "best_delta": best_delta,
    }


def discover_runs(runs_root: Path) -> list[dict[str, Any]]:
    latest: dict[str, tuple[str, Path]] = {}
    for run_dir in runs_root.glob("*_hagendorff_j_lens_pilot_*"):
        if not (run_dir / "artifacts" / "summary.json").is_file():
            continue
        summary = json.loads(
            (run_dir / "artifacts" / "summary.json").read_text(encoding="utf-8")
        )
        model_id = str(summary["model_id"])
        stamp = run_dir.name.split("_", 1)[0]
        if model_id not in latest or stamp > latest[model_id][0]:
            latest[model_id] = (stamp, run_dir)
    return sorted(
        (load_run(item[1]) for item in latest.values()),
        key=lambda item: (MODEL_ORDER.get(item["model_id"], 99), item["model_id"]),
    )


def _latest_summary(runs_root: Path, suffix: str) -> dict[str, Any] | None:
    candidates = sorted(runs_root.glob(f"*_{suffix}"), reverse=True)
    for run_dir in candidates:
        path = run_dir / "artifacts" / "summary.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return None


def discover_followups(runs_root: Path) -> list[dict[str, Any]]:
    """Summarize the causal follow-ups in plain language for the web report."""

    output: list[dict[str, Any]] = []
    direction = _latest_summary(runs_root, "hagendorff_jlens_guided_steering_2b")
    if direction:
        target = next(
            item for item in direction["evaluation_selected"] if item["arm"] == "target"
        )
        output.append(
            {
                "title": "J-lens 위치에서 공통 방향 빼기",
                "meaning": "J-lens가 잘 읽은 한 지점에서 ‘함정 문구의 평균적인 흔적’을 지웠습니다.",
                "result": f"정답 전환 {target['lure_to_correct']}개 · 새 CRT 전환 0개",
                "verdict": "효과 없음",
                "tone": "fail",
            }
        )
    token = _latest_summary(runs_root, "hagendorff_jlens_token_patch_2b")
    if token:
        best = token["best_site"]
        output.append(
            {
                "title": "질문 속 한 토큰의 전체 상태 교체",
                "meaning": "작은 feature 대신 해당 위치의 정보를 통째로 정상 질문 상태로 바꿨습니다.",
                "result": f"16개 위치 중 정답 전환 0개 · 최고 L{best['layer']}",
                "verdict": "효과 없음",
                "tone": "fail",
            }
        )
    window = _latest_summary(runs_root, "hagendorff_jlens_window_patch_2b")
    if window:
        best = window["best_site"]
        output.append(
            {
                "title": "질문 구간을 최대 64토큰까지 교체",
                "meaning": "신호가 한 단어가 아니라 문장 여러 곳에 퍼졌는지 확인했습니다.",
                "result": f"정답 전환 0개 · 최고 L{best['layer']}, {best['window']}토큰",
                "verdict": "효과 없음",
                "tone": "fail",
            }
        )
    last_patch = _latest_summary(runs_root, "hagendorff_last_token_patch_2b")
    if last_patch:
        sites = last_patch["sites"]
        rescue = max(int(item["control_to_hostile_flips"]) for item in sites)
        harmful = max(int(item["hostile_to_control_flips"]) for item in sites)
        harmful_site = max(sites, key=lambda item: int(item["hostile_to_control_flips"]))
        output.append(
            {
                "title": "답 출력 직전의 전체 상태 교체",
                "meaning": "질문을 다 읽고 첫 답을 내기 직전 상태가 실제 선택을 움직이는지 봤습니다.",
                "result": f"함정→정답 {rescue}개 · 정답→함정 {harmful}개 (L{harmful_site['layer']})",
                "verdict": "해로운 신호만 확인",
                "tone": "mixed",
            }
        )
    last_direction = _latest_summary(runs_root, "hagendorff_last_token_direction_2b")
    if last_direction:
        target = next(
            item
            for item in last_direction["evaluation_selected"]
            if item["arm"] == "target"
        )
        transfer = next(
            item
            for item in last_direction["transfer_selected"]
            if item["arm"] == "target"
        )
        output.append(
            {
                "title": "답 직전의 공통 함정 방향 제거",
                "meaning": "마지막 상태 전체가 아니라 여러 문항에서 공통인 함정 방향만 뺐습니다.",
                "result": (
                    f"정답 전환 {target['lure_to_correct']} · 오답 전환 "
                    f"{target['correct_to_lure']} · 새 CRT 정답 전환 "
                    f"{transfer['lure_to_correct']}"
                ),
                "verdict": "순효과 없음",
                "tone": "fail",
            }
        )
    return output


def build_html(
    runs: list[dict[str, Any]], followups: list[dict[str, Any]] | None = None
) -> str:
    if not runs:
        raise ValueError("No completed Hagendorff J-lens pilot runs were found")
    generated = datetime.now().astimezone().isoformat(timespec="minutes")
    payload = json.dumps(runs, ensure_ascii=False, separators=(",", ":"))
    followup_payload = json.dumps(
        followups or [], ensure_ascii=False, separators=(",", ":")
    )
    return f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hagendorff CRT · J-lens 모델 비교</title>
<style>
:root{{--bg:#f3f5f1;--paper:#fffdf8;--ink:#18231d;--muted:#657069;--green:#126b4b;--lime:#cfe86b;--orange:#eb7646;--blue:#417b9c;--line:#dce2db;--shadow:0 18px 55px #213a2c14}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);font-family:Inter,Pretendard,"Noto Sans KR",system-ui,sans-serif;line-height:1.55}}
main{{max-width:1180px;margin:auto;padding:56px 26px 80px}} .eyebrow{{font:700 12px/1.2 ui-monospace,monospace;letter-spacing:.14em;color:var(--green);text-transform:uppercase}}
h1{{font-size:clamp(36px,6vw,72px);line-height:1.02;letter-spacing:-.055em;margin:16px 0 18px;max-width:850px}} .lead{{font-size:19px;color:var(--muted);max-width:800px}}
.meta{{display:flex;gap:10px;flex-wrap:wrap;margin:26px 0 44px}} .pill{{border:1px solid var(--line);background:#ffffffa8;border-radius:99px;padding:7px 12px;font-size:13px}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}} .card,.panel{{background:var(--paper);border:1px solid var(--line);border-radius:18px;box-shadow:var(--shadow)}} .card{{padding:20px;min-height:180px;position:relative;overflow:hidden}}
.card:after{{content:"";position:absolute;width:90px;height:90px;border-radius:50%;background:var(--lime);right:-35px;top:-35px;opacity:.65}} .model{{font-size:25px;font-weight:800}} .big{{font-size:42px;font-weight:850;letter-spacing:-.06em;margin-top:18px}} .small{{font-size:13px;color:var(--muted)}}
.families{{display:flex;gap:5px;flex-wrap:wrap;margin-top:12px}} .family{{font:650 11px ui-monospace,monospace;background:#eef2e9;border-radius:6px;padding:3px 6px}}
.bar{{height:8px;background:#e8ece7;border-radius:8px;overflow:hidden;margin:8px 0}} .bar>i{{display:block;height:100%;background:var(--orange);border-radius:8px}}
section{{margin-top:54px}} h2{{font-size:27px;letter-spacing:-.035em;margin:0 0 7px}} .sub{{color:var(--muted);margin:0 0 22px}} .panel{{padding:24px}}
.chart-row{{display:grid;grid-template-columns:88px 1fr 62px;gap:12px;align-items:center;margin:13px 0}} .track{{height:22px;background:#e9eee9;border-radius:7px;overflow:hidden;position:relative}} .fill{{height:100%;display:block;border-radius:7px}} .fill.lure{{background:linear-gradient(90deg,#f2ad66,var(--orange))}} .value{{font:700 13px ui-monospace,monospace;text-align:right}}
.callout{{display:grid;grid-template-columns:1.1fr 1fr;gap:22px;background:var(--ink);color:#f7faef;padding:28px;border-radius:18px}} .callout h2{{color:var(--lime)}} .callout p{{color:#cbd5cd}} .steps{{counter-reset:s}} .step{{counter-increment:s;border-top:1px solid #ffffff24;padding:12px 0}} .step:before{{content:counter(s);display:inline-grid;place-items:center;width:25px;height:25px;border-radius:50%;background:var(--lime);color:var(--ink);font-weight:800;margin-right:10px}}
.controls{{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:18px}} select{{font:inherit;border:1px solid var(--line);border-radius:10px;padding:8px 12px;background:white}} table{{width:100%;border-collapse:collapse;font-size:14px}} th,td{{padding:10px 11px;border-bottom:1px solid var(--line);text-align:right}} th:first-child,td:first-child{{text-align:left}} th{{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.05em}} .delta{{border-radius:6px;font-weight:750}}
.legend{{display:flex;gap:16px;font-size:12px;color:var(--muted)}} .dot{{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:5px}} .good{{background:var(--green)}} .bad{{background:var(--orange)}}
.note{{font-size:13px;color:var(--muted);border-left:3px solid var(--lime);padding-left:13px}} footer{{margin-top:50px;padding-top:20px;border-top:1px solid var(--line);font-size:13px;color:var(--muted)}} a{{color:var(--green)}}
.follow-grid{{display:grid;grid-template-columns:repeat(2,1fr);gap:12px}} .follow{{padding:18px;border:1px solid var(--line);border-radius:14px;background:#fff}} .follow h3{{margin:0 0 7px;font-size:17px}} .follow p{{margin:5px 0;color:var(--muted);font-size:14px}} .badge{{display:inline-block;margin-top:9px;padding:4px 8px;border-radius:7px;font-size:12px;font-weight:800}} .badge.fail{{background:#fce5dc;color:#9a3f20}} .badge.mixed{{background:#fff1bf;color:#715500}}
@media(max-width:850px){{.grid{{grid-template-columns:repeat(2,1fr)}}.callout{{grid-template-columns:1fr}}}} @media(max-width:520px){{main{{padding:35px 16px}}.grid{{grid-template-columns:1fr}}.panel{{padding:15px}}table{{font-size:12px}}th,td{{padding:8px 5px}}}}
</style>
</head>
<body><main>
<div class="eyebrow">MindScopeX / Mechanistic Interpretability</div>
<h1>CRT의 답은<br>어디서 만들어지는가?</h1>
<p class="lead">검증된 Hagendorff CRT에서 Qwen3.5 모델별 함정 반응을 측정하고, 중간 표현을 최종 답 방향으로 읽는 <b>Jacobian lens</b>가 단순 logit lens보다 나은지 비교한 탐색 리포트입니다.</p>
<div class="meta"><span class="pill">생성 {generated}</span><span class="pill">학습 15 · 평가 30 / 모델</span><span class="pill">사고 모드 OFF</span><span class="pill">양수 margin = 함정답 선호</span></div>
<div id="cards" class="grid"></div>

<section><h2>먼저 확인할 것: 실제로 함정에 빠지는가</h2><p class="sub">평가 30문항 중 직관적인 오답의 첫 토큰 확률이 정답보다 높은 문항 수입니다.</p><div class="panel" id="behavior"></div></section>

<section class="callout"><div><div class="eyebrow" style="color:#cfe86b">How to read</div><h2>J-lens가 높다고 곧바로 ‘직관 회로’는 아닙니다.</h2><p>이 렌즈는 중간 상태가 최종 답과 얼마나 같은 방향인지 읽습니다. 함정에 실제로 빠지는 문항이 있어야 억제 실험 후보가 되며, 그 다음 활성 패칭과 steering으로 인과성을 확인해야 합니다.</p></div><div class="steps"><div class="step">함정 반응이 있는 모델·문항 선택</div><div class="step">J-lens가 logit lens보다 좋아지는 구간 찾기</div><div class="step">그 구간에서 방향 억제 후 정답률·부작용 측정</div></div></section>

<section><h2>후속 실험: 실제로 답을 바꿀 수 있었나</h2><p class="sub">쉬운 요약: 중간 정보를 읽는 데는 성공했지만, 한 위치나 한 방향을 지워 정답으로 고치는 데는 아직 실패했습니다.</p><div class="panel"><div id="followups" class="follow-grid"></div><p class="note" style="margin-top:18px">답 직전 상태에서 함정 신호를 정상 질문에 넣으면 일부 정답이 오답으로 바뀌었습니다. 신호의 인과성은 일부 보였지만, 반대로 제거해 복구하는 개입은 재현되지 않았습니다.</p></div></section>

<section><h2>원하는 최종 결론과 현재 상태</h2><div class="panel"><p><b>① 사고 모드 OFF에서 함정답</b> — 2B에서 16/30으로 관찰됨.</p><p><b>② 사고 모드 ON에서 reasoning을 내고 정답</b> — 같은 문항의 직접 비교 실험이 아직 필요함.</p><p><b>③ 직관 억제 후 reasoning 출력 없이 정답</b> — 현재 단일 위치·단일 방향 개입으로는 달성하지 못함.</p><p><b>④ 다른 벤치마크에서도 성능 향상</b> — ③이 먼저 재현되어야 진행할 수 있음.</p><p class="note">여기서 <code>reasoning_tokens=0</code>은 Qwen의 &lt;think&gt; 채널이 없다는 뜻일 뿐입니다. 모델이 일반 답변 칸에 풀이를 쓸 수 있으므로, “reasoning 출력 없음”은 원문 출력까지 따로 검사해야 합니다.</p></div></section>

<section><h2>레이어 × 토큰 위치 상세 비교</h2><p class="sub">상관계수는 중간 시점의 예측과 최종 선택 margin이 함께 움직이는 정도입니다. Δ가 양수면 J-lens가 같은 위치의 logit lens보다 낫습니다.</p><div class="panel"><div class="controls"><label for="modelSelect">모델</label><select id="modelSelect"></select><div class="legend"><span><i class="dot good"></i>J-lens 우세</span><span><i class="dot bad"></i>logit lens 우세</span></div></div><div style="overflow:auto"><table><thead><tr><th>구간</th><th>토큰 위치</th><th>J 상관</th><th>Logit 상관</th><th>Δ</th><th>J 부호 일치</th></tr></thead><tbody id="detail"></tbody></table></div></div></section>

<section><h2>현재 결론</h2><div class="panel" id="conclusions"></div><p class="note">각 렌즈는 15개 control prompt로만 학습했습니다. Anthropic 예시는 보통 더 많은 usable prompt를 권하므로, 이 결과는 후보 구간을 좁히는 파일럿이지 확정적인 인과 증거가 아닙니다.</p></section>
<footer>데이터: <a href="https://osf.io/w5vhp/">Hagendorff et al. 원본</a> · 방법: <a href="https://github.com/anthropics/jacobian-lens">Anthropic Jacobian Lens</a> · 모든 그래프와 데이터는 이 HTML에 포함되어 있습니다.</footer>
</main>
<script>
const runs={payload};
const followups={followup_payload};
const pct=(a,b)=>b?Math.round(a/b*100):0;
const f=v=>v===null?'—':Number(v).toFixed(2);
const cards=document.querySelector('#cards');
cards.innerHTML=runs.map(r=>`<article class="card"><div class="model">${{r.label}}</div><div class="big">${{r.lure}} / ${{r.n_eval}}</div><div class="small">함정답 선호 · ${{pct(r.lure,r.n_eval)}}%</div><div class="bar"><i style="width:${{pct(r.lure,r.n_eval)}}%"></i></div><div class="small">행동 유효 pair ${{r.behavior_valid}} · 실행 ${{r.elapsed_seconds?Math.round(r.elapsed_seconds/60)+'분':'—'}}</div><div class="families">${{r.family_behavior.map(x=>`<span class="family">${{x.family}} ${{x.lure}}/${{x.n}}</span>`).join('')}}</div></article>`).join('');
const behavior=document.querySelector('#behavior');
behavior.innerHTML=runs.map(r=>`<div class="chart-row"><b>${{r.label}}</b><div class="track"><span class="fill lure" style="width:${{pct(r.lure,r.n_eval)}}%"></span></div><span class="value">${{pct(r.lure,r.n_eval)}}%</span></div>`).join('');
document.querySelector('#followups').innerHTML=followups.map(x=>`<article class="follow"><h3>${{x.title}}</h3><p>${{x.meaning}}</p><b>${{x.result}}</b><br><span class="badge ${{x.tone}}">${{x.verdict}}</span></article>`).join('') || '<p>아직 완료된 후속 실험이 없습니다.</p>';
const select=document.querySelector('#modelSelect');
select.innerHTML=runs.map((r,i)=>`<option value="${{i}}">${{r.label}}</option>`).join('');
function renderTable(){{const r=runs[Number(select.value)];document.querySelector('#detail').innerHTML=r.comparisons.map(x=>{{const d=x.j_final_correlation===null||x.logit_lens_final_correlation===null?null:x.j_final_correlation-x.logit_lens_final_correlation;const hue=d===null?'transparent':d>=0?`rgba(18,107,75,${{Math.min(.35,.08+Math.abs(d)*.28)}})`:`rgba(235,118,70,${{Math.min(.35,.08+Math.abs(d)*.28)}})`;return `<tr><td>L${{x.layer}} → L${{r.target_layer}}</td><td>${{x.position}}</td><td>${{f(x.j_final_correlation)}}</td><td>${{f(x.logit_lens_final_correlation)}}</td><td><span class="delta" style="background:${{hue}};padding:4px 7px">${{d===null?'—':(d>=0?'+':'')+d.toFixed(2)}}</span></td><td>${{Math.round(x.j_sign_accuracy*100)}}%</td></tr>`}}).join('')}}
select.addEventListener('change',renderTable);renderTable();
document.querySelector('#conclusions').innerHTML=runs.map(r=>{{const bj=r.best_j;const delta=bj&&bj.j_final_correlation!==null&&bj.logit_lens_final_correlation!==null?bj.j_final_correlation-bj.logit_lens_final_correlation:null;const behavior=r.lure===0?'이 평가에서는 함정 현상이 없어 steering 표적으로 쓰기 어렵습니다.':r.lure<3?`함정 문항이 ${{r.lure}}개뿐이라 개입 결과를 일반화하기 어렵습니다.`:`함정 문항 ${{r.lure}}개가 있어 인과 개입 후보를 만들 수 있습니다.`;let lens='렌즈 비교 불가';if(delta!==null){{lens=delta>.1?`가장 예측력이 높은 J-lens는 L${{bj.layer}}, 위치 ${{bj.position}}에서 상관 ${{f(bj.j_final_correlation)}}이며, 같은 위치의 logit lens보다 ${{delta.toFixed(2)}} 높습니다.`:`가장 예측력이 높은 J-lens가 같은 위치의 logit lens를 뚜렷하게 앞서지는 못했습니다.`}}return `<p><b>${{r.label}}</b> — ${{behavior}} ${{lens}}</p>`}}).join('');
</script></body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, default=Path("results/runs"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/reports/j_lens_hagendorff_2026_09_13.html"),
    )
    args = parser.parse_args()
    runs = discover_runs(args.runs_root)
    followups = discover_followups(args.runs_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(build_html(runs, followups), encoding="utf-8")
    print(
        f"Wrote {args.output} with {len(runs)} model runs and "
        f"{len(followups)} follow-ups"
    )


if __name__ == "__main__":
    main()
