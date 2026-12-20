"""Strict FULL/source/behavior audit for the finite OFF64/ON512 readability pilot.

No model loading, token re-decoding, SAE, identity or whole-weight continuity
claim is made. Invalid and truncated generations remain in every denominator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import tomllib
import zipfile
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import prepare_trap_readability_jobs_20261031 as recipe  # noqa: E402

JOB = recipe.JOB
RUN_NAME = re.compile(
    r"research_20261031_trap_readability_b([0-9]{2,3})_c(01|02)_"
    r"(2b|9b|27b|35ba3b)\Z"
)
REQUIRED = {
    "baselines.json",
    "responses.json",
    "summary.json",
    "progress.json",
    "config_snapshot.json",
    "cohort.json",
    "case_metadata.json",
    "model_manifest.json",
    "provenance_validation.json",
    "runtime.json",
    "model_proof.json",
    "startup_validation.json",
    "prefill_states.pt",
    "prompt_token_ids.json",
    "job.log",
}
LIMIT = (
    "행동 pilot만 검증. 지정 스냅샷 파일·BF16 헤드·GPU 상주 기록은 확인하지만 "
    "전체 가중치 전후 연속성·identity·소비 파일/토크나이저의 완전한 암호학적 증명은 없음. "
    "저장 토큰을 토크나이저로 다시 디코딩하지 않음. SAE·스티어링·일반화된 특징 발견 증거가 아님."
)


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def safe(name):
    path = Path(name)
    return (
        isinstance(name, str) and bool(name) and not path.is_absolute() and ".." not in path.parts
    )


def verify_source(run, config, *, root=ROOT):
    source = run / "source.zip"
    uploaded = read(run / "source_upload_receipt.json")
    require(
        uploaded.get("status") == "verified_complete_source_upload"
        and uploaded.get("source_sha256") == sha(source.read_bytes())
        and uploaded.get("source_size_bytes") == source.stat().st_size,
        "Verified_complete_pilot_source_upload_required",
    )
    provenance = config["provenance"]
    with zipfile.ZipFile(source) as zipped:
        names = zipped.namelist()
        require(
            len(names) == len(set(names)) and zipped.testzip() is None,
            "Unique_CRC_valid_pilot_source_required",
        )

        def pinned(relative, expected):
            require(
                safe(relative)
                and names.count(relative) == 1
                and sha(zipped.read(relative)) == expected,
                "Actual_pilot_uploaded_source_SHA",
            )
            return zipped.read(relative)

        for kind in ("job_source", "builder_source"):
            path, digest = provenance[kind + "_path"], provenance[kind + "_sha256"]
            pinned(path, digest)
            require(sha((Path(root) / path).read_bytes()) == digest, "Current_pilot_sources_frozen")
        require(
            provenance.get("indirect_worker_sources") == recipe.FROZEN_SOURCES,
            "Frozen_pilot_original_behavior_policy_inventory",
        )
        for path, expected in recipe.FROZEN_SOURCES.items():
            pinned(path, expected)
            require(
                sha((Path(root) / path).read_bytes()) == expected, "Frozen_pilot_helper_changed"
            )
        config_member = "experiments/configs/" + config["run"]["name"] + ".toml"
        require(
            zipped.read(config_member) == (run / "config.toml").read_bytes(),
            "Exact_uploaded_pilot_config_required",
        )
        asset = json.loads(pinned(provenance["cohort_path"], provenance["cohort_sha256"]))
        models = json.loads(
            pinned(provenance["model_manifest_path"], provenance["model_manifest_sha256"])
        )
    from scripts.prepare_trap_readability_pilot_20261031 import validate_asset

    validate_asset(asset)
    match = RUN_NAME.fullmatch(config["run"]["name"])
    require(match is not None and config["run"]["job"] == JOB, "Owned_pilot_name_required")
    index, chunk, size = int(match[1]), int(match[2]), match[3]
    require(
        config["probe"]["batch_index"] == asset["batch_index"] == index
        and config["probe"]["chunk"] == chunk
        and config["model"]["id"] == recipe.MODELS[size],
        "Pilot_batch_chunk_model_identity",
    )
    require(
        config["generation"]
        == {
            "do_sample": False,
            "num_beams": 1,
            "seeds": [42],
            "thinking_modes": [False, True],
            "system_prompt": recipe.SYSTEM,
            "non_thinking_max_new_tokens": 64,
            "thinking_max_new_tokens": 512,
            "max_retries": 0,
            "use_cache": True,
        },
        "Exact_OFF64_ON512_pilot_configuration_required",
    )
    require(
        config["probe"]["cohort_path"] == provenance["cohort_path"]
        and config["probe"]["global_case_count"] == len(asset["cases"]),
        "Exact_pilot_cohort_provenance_required",
    )
    cases = [
        dict(c, prompt=c["question"] + recipe.SUFFIX)
        for c in asset["cases"][(chunk - 1) * 32 : chunk * 32]
    ]
    require(
        len(cases) == config["probe"]["chunk_case_count"] == 32, "Exactly_32_pilot_cases_per_chunk"
    )
    model = models["models"][config["model"]["id"]]
    require(
        config["model"]["revision"] == model["revision"]
        and config["model"].get("dtype") == "bfloat16"
        and config["model"].get("attn_implementation") == "sdpa"
        and config["model"].get("device_map") == "auto",
        "Exact_pinned_BF16_pilot_model",
    )
    return cases, model, index, chunk


def verify_full(run):
    config = tomllib.loads((run / "config.toml").read_text(encoding="utf-8-sig"))
    receipt, collection, execution = (
        read(run / name)
        for name in ("collection_receipt.json", "collection_status.json", "exec_status.json")
    )
    archive = run / "artifacts.zip"
    digest = sha(archive.read_bytes())
    require(
        collection.get("status") == "collected"
        and collection.get("compute_status") == "validated_complete"
        and collection.get("scope") == receipt.get("scope") == "full"
        and collection.get("crc_verified") is True
        and collection.get("remote_sha256_verified") is True
        and collection.get("sha256") == receipt.get("archive_sha256") == digest
        and receipt.get("archive_bytes") == archive.stat().st_size
        and receipt.get("not_collected_from_full_manifest") == []
        and execution.get("returncode") == 0
        and execution.get("failure_codes") == []
        and execution.get("done_marker_seen") is True
        and execution.get("archive_sha256") == digest,
        "Successful_DONE_FULL_CRC_remote_SHA_pilot_required",
    )
    manifest = read(run / "artifacts/artifact_manifest.json")
    require(
        manifest.get("run_name") == config["run"]["name"]
        and manifest.get("job") == JOB
        and manifest.get("job_returncode") == 0
        and manifest.get("remote_run_dir") == collection.get("remote_run_dir"),
        "Exact_successful_pilot_remote_manifest",
    )
    members = {item["name"]: item for item in manifest["files"]}
    require(len(members) == len(manifest["files"]), "Unique_pilot_FULL_member_inventory")
    values, hashes = {}, {}
    with zipfile.ZipFile(archive) as zipped:
        names = zipped.namelist()
        require(
            len(names) == len(set(names))
            and all(safe(n) for n in names)
            and set(names) == set(members) | {"artifact_manifest.json"}
            and REQUIRED <= set(names)
            and zipped.testzip() is None,
            "Exact_pilot_FULL_inventory_and_CRC",
        )
        for name in names:
            path = run / "artifacts" / name
            require(not any(p.is_symlink() for p in (path, *path.parents)), "No_symlink_pilot_FULL")
            raw = path.read_bytes()
            require(zipped.read(name) == raw, "Local_pilot_bytes_equal_FULL_archive")
            hashes[name] = sha(raw)
            if name in members:
                require(
                    members[name].get("sha256") == hashes[name]
                    and members[name].get("size") == len(raw),
                    "Actual_pilot_member_SHA_size",
                )
            if name.endswith(".json"):
                check = receipt.get("json_files", {}).get(name, {})
                require(
                    check.get("sha256") == hashes[name] and check.get("size") == len(raw),
                    "Pilot_JSON_collection_receipt_required",
                )
                values[name] = json.loads(raw)
    return config, values, hashes, digest


def clean_markers(text):
    for marker in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|end_of_text|>"):
        text = text.replace(marker, "")
    return text.strip()


def split_thinking(text):
    start, end = text.find("<think>"), text.rfind("</think>")
    if start >= 0 and (end < start):
        return clean_markers(text[start + 7 :]), ""
    if start < 0 and end >= 0:
        return clean_markers(text[:end]), clean_markers(text[end + 8 :])
    if start < 0:
        return "", clean_markers(text)
    return clean_markers(text[start + 7 : end]), clean_markers(text[end + 8 :])


def score_row(row, case):
    mode = row["enable_thinking"]
    require(type(mode) is bool, "Boolean_pilot_mode")
    budget = 512 if mode else 64
    expected_policy = {
        "mode": "greedy",
        "do_sample": False,
        "num_beams": 1,
        "seed": 42,
        "max_new_tokens": budget,
        "enable_thinking": mode,
        "use_cache": True,
        "max_retries": 0,
        "sampling_parameters_applied": False,
        "head_dtype": "torch.bfloat16",
    }
    require(
        row.get("effective_generation_policy") == expected_policy
        and row.get("generation_calls") == row.get("generation_attempts") == 1
        and row.get("generation_reused_noop") is False
        and row.get("max_retries") == 0
        and row.get("legacy_textual_thinking_fallback_used") is False
        and row.get("retry_reasons") == []
        and row.get("use_cache") is True
        and row.get("seed") == 42,
        "Once_only_actual_OFF64_ON512_greedy_pilot",
    )
    require(all(row.get(k) == v for k, v in case.items()), "Exact_pilot_source_case_metadata")
    generated, prompt, eos = (
        row.get(k) for k in ("generated_token_ids", "prompt_token_ids", "eos_token_ids")
    )
    require(
        all(
            isinstance(a, list) and a and all(type(t) is int for t in a)
            for a in (generated, prompt, eos)
        )
        and 1 <= len(generated) <= budget
        and row.get("output_tokens") == len(generated)
        and row.get("input_tokens") == len(prompt)
        and not any(t in eos for t in generated[:-1]),
        "Actual_pilot_token_inventory_and_budget",
    )
    ended, truncated = generated[-1] in eos, len(generated) == budget and generated[-1] not in eos
    require(
        row.get("ended_with_eos") is ended and row.get("hit_max_tokens") is truncated,
        "Pilot_EOS_and_truncation_required",
    )
    decoded = row.get("decoded_generated_text")
    require(isinstance(decoded, str), "Actual_pilot_decoded_text")
    synthesized = mode and "<think>" not in decoded
    raw = "<think>\n" + decoded if synthesized else decoded
    require(
        raw == row.get("raw_text")
        and row.get("thinking_open_tag_synthesized_from_prompt") is synthesized,
        "Pilot_raw_text_must_match_actual_decoding_and_declared_template_prefix",
    )
    thinking, answer = split_thinking(raw)
    require(
        row.get("thinking") == thinking and row.get("answer") == answer,
        "Pilot_whole_final_answer_parsing",
    )
    if mode:
        protocol = (
            raw.count("<think>") == raw.count("</think>") == 1
            and raw.find("</think>") > raw.find("<think>")
            and bool(thinking)
            and bool(answer)
        )
    else:
        protocol = "<think>" not in raw and "</think>" not in raw and not thinking
    text = answer if mode else raw
    numeric = text.strip()
    while numeric.endswith(("<|im_end|>", "<|endoftext|>")):
        numeric = re.sub(r"(?:<\|im_end\|>|<\|endoftext\|>)$", "", numeric).strip()
    valid_numeric = re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", numeric) is not None
    label = (
        "correct"
        if valid_numeric and Decimal(numeric) == Decimal(case["correct_answer"])
        else "lure"
        if valid_numeric and Decimal(numeric) == Decimal(case["lure_answer"])
        else "other"
    )
    status, effective = (
        ("truncated", "truncated")
        if truncated
        else ("invalid_protocol", "invalid")
        if not protocol
        else ("invalid_format", "invalid")
        if not valid_numeric
        else ("completed", label)
    )
    for key, expected in {
        "thinking_protocol_ok": protocol,
        "strict_numeric_output": valid_numeric,
        "strict_final_label": label,
        "scoring_status": status,
        "answer_label": effective,
        "evaluation_label": effective,
        "valid_complete_answer": status == "completed",
        "scored_text": text,
        "numeric_scoring_text": text,
    }.items():
        require(
            type(row.get(key)) is type(expected) and row[key] == expected,
            "Independently_recomputed_pilot_whole_answer_score",
        )
    require(
        row.get("behavior_label") == ("hypothesized_foil" if effective == "lure" else effective)
        and row.get("hypothesized_foil_observed_this_run") is (effective == "lure"),
        "Actual_pilot_hypothesized_foil_flags",
    )
    require(
        type(row.get("elapsed_seconds")) in (int, float)
        and math.isfinite(row["elapsed_seconds"])
        and row["elapsed_seconds"] >= 0,
        "Finite_pilot_generation_time",
    )
    logits = row.get("first_head_logits", {})
    require(
        logits.get("capture_count") == row.get("first_head_input_capture_count") == 1
        and logits.get("head_logits_dtype") == "torch.bfloat16"
        and re.fullmatch(r"[0-9a-f]{64}", row.get("first_head_input_sha256", ""))
        and all(
            type(logits.get(k)) in (float, int) and math.isfinite(logits[k])
            for k in ("correct_first_logit", "lure_first_logit", "global_max_logit")
        ),
        "Actual_pilot_BF16_first_head_receipts",
    )
    return effective


def pair_metrics(rows):
    by_key = {(r["case_id"], r["enable_thinking"]): r for r in rows}
    pairs = defaultdict(dict)
    for row in rows:
        if row["enable_thinking"] is False:
            pairs[row["pair_id"]][row["condition"]] = row
    records = []
    for pair_id, pair in pairs.items():
        require(set(pair) == {"trap", "clean"}, "Whole_pilot_pair_inventory")
        trap, clean = pair["trap"], pair["clean"]
        on = by_key[(trap["case_id"], True)]
        eligible = trap["answer_label"] == "lure" and clean["answer_label"] == "correct"
        records.append(
            {
                "pair_id": pair_id,
                "family": trap.get("semantic_lineage", trap["semantic_group"]),
                "hops": trap.get("hops", trap.get("oracle", {}).get("query", {}).get("hops")),
                "OFF_trap": trap["answer_label"],
                "OFF_clean": clean["answer_label"],
                "ON_trap": on["answer_label"],
                "OFF_lure_clean_correct": eligible,
                "ON_recovered": eligible and on["answer_label"] == "correct",
            }
        )
    return records


def metrics(rows):
    pairs = pair_metrics(rows)
    return {
        "cases": len(rows) // 2,
        "generation_rows": len(rows),
        "pairs": len(pairs),
        "OFF_lure_clean_correct": sum(p["OFF_lure_clean_correct"] for p in pairs),
        "ON_recovered_pairs": sum(p["ON_recovered"] for p in pairs),
        "truncated": sum(r["answer_label"] == "truncated" for r in rows),
        "invalid": sum(r["answer_label"] == "invalid" for r in rows),
        "mode_counts": {
            str(mode): dict(
                Counter(r["answer_label"] for r in rows if r["enable_thinking"] is mode)
            )
            for mode in (False, True)
        },
        "by_family": {
            family: {
                "pairs": sum(p["family"] == family for p in pairs),
                "OFF_lure_clean_correct": sum(
                    p["OFF_lure_clean_correct"] and p["family"] == family for p in pairs
                ),
                "ON_recovered_pairs": sum(
                    p["ON_recovered"] and p["family"] == family for p in pairs
                ),
            }
            for family in sorted({p["family"] for p in pairs})
        },
        "by_hops": {
            str(hop): {
                "pairs": sum(p["hops"] == hop for p in pairs),
                "OFF_lure_clean_correct": sum(
                    p["OFF_lure_clean_correct"] and p["hops"] == hop for p in pairs
                ),
            }
            for hop in sorted({p["hops"] for p in pairs}, key=str)
        },
        "all_invalid_and_truncated_retained_in_denominator": True,
    }


def audit_run(run_dir, *, root=ROOT):
    entry = {
        "verified": False,
        "FULL_verified": False,
        "behavior_pilot_only": True,
        "causal_feature_proof": False,
        "whole_weight_continuity_verified": False,
        "limitation": LIMIT,
        "run_dir": str(run_dir),
    }
    try:
        run = Path(run_dir)
        run = run if run.is_absolute() else Path(root) / run
        require(
            run.resolve().is_relative_to(Path(root).resolve() / "results/runs")
            and not any(p.is_symlink() for p in (run, *run.parents)),
            "Scoped_regular_pilot_run",
        )
        config, values, hashes, digest = verify_full(run)
        cases, model, index, chunk = verify_source(run, config, root=root)
        with zipfile.ZipFile(run / "source.zip") as source:
            uploaded_cohort_raw = source.read(config["provenance"]["cohort_path"])
        require(
            values["config_snapshot.json"] == config
            and values["case_metadata.json"] == cases
            and values["model_manifest.json"] == model
            and values["responses.json"] == []
            and values["cohort.json"] == json.loads(uploaded_cohort_raw),
            "Exact_pilot_actual_execution_inventory",
        )
        rows = values["baselines.json"]
        require(
            isinstance(rows, list)
            and len(rows) == 2 * len(cases)
            and len({(r["case_id"], r["enable_thinking"]) for r in rows}) == len(rows)
            and {(r["case_id"], r["enable_thinking"]) for r in rows}
            == {(c["case_id"], mode) for c in cases for mode in (False, True)},
            "Exactly_once_every_pilot_case_mode_matrix",
        )
        lookup = {c["case_id"]: c for c in cases}
        for row in rows:
            require(row.get("model_id") == config["model"]["id"], "Actual_pilot_row_model")
            score_row(row, lookup[row["case_id"]])
        progress, summary, proof, runtime = (
            values[name]
            for name in ("progress.json", "summary.json", "model_proof.json", "runtime.json")
        )
        require(
            progress.get("complete") is True
            and progress.get("failed") is False
            and progress.get("stage") == "complete"
            and progress.get("completed") == len(rows)
            and progress.get("total") == len(rows)
            and summary.get("job") == JOB
            and summary.get("all_conditions_complete") is True
            and summary.get("n_cases") == len(cases)
            and summary.get("n_baselines") == len(rows),
            "Complete_pilot_progress_and_summary",
        )
        for key, expected in {
            "model_id": config["model"]["id"],
            "requested_revision": model["revision"],
            "config_sha256": model["config_sha256"],
            "verified_snapshot_shards": model["shards"],
            "head_dtype": "torch.bfloat16",
            "model_eval": True,
            "parameters_frozen": True,
            "quantization_applied": False,
            "CPU_or_disk_offload": False,
        }.items():
            require(proof.get(key) == expected, "Pilot_pinned_file_and_native_BF16_loading_receipt")
        require(
            bool(proof.get("parameter_devices"))
            and all(d.startswith("cuda:") for d in proof["parameter_devices"])
            and runtime.get("model_proof") == proof
            and runtime.get("generation") == config["generation"]
            and runtime.get("generation_retries") == 0
            and runtime.get("feature_selection_performed") is False,
            "Pilot_whole_GPU_and_no_retry_no_features",
        )
        computed = metrics(rows)
        paired = pair_metrics(rows)
        require(
            summary.get("qualified_pair_ids")
            == [p["pair_id"] for p in paired if p["OFF_lure_clean_correct"] and p["ON_recovered"]]
            and summary.get("truncated") == computed["truncated"]
            and summary.get("invalid_numeric") == computed["invalid"],
            "Independently_recomputed_pilot_summary_and_denominators",
        )
        provenance_receipt = values["provenance_validation.json"].get("cohort", {})
        require(
            provenance_receipt.get("sha256") == config["provenance"]["cohort_sha256"]
            and provenance_receipt.get("size_bytes") == len(uploaded_cohort_raw),
            "Actual_pilot_consumed_cohort_digest_receipt",
        )
        expected_prompts = {
            r["case_id"] + ("::ON" if r["enable_thinking"] else "::OFF"): r["prompt_token_ids"]
            for r in rows
        }
        require(
            values["prompt_token_ids.json"] == expected_prompts,
            "Exact_pilot_saved_prompt_token_matrix",
        )
        entry.update(
            verified=True,
            FULL_verified=True,
            status="verified_behavior_only",
            model_id=config["model"]["id"],
            batch_index=index,
            chunk=chunk,
            cohort_sha256=config["provenance"]["cohort_sha256"],
            archive_sha256=digest,
            artifact_sha256=hashes,
            hardware_stratum={
                "gpu": proof.get("gpu"),
                "torch": proof.get("torch_version"),
                "head_dtype": proof.get("head_dtype"),
            },
            metrics=computed,
            pair_metrics=pair_metrics(rows),
            behavior_rows=rows,
            three_lines=[
                f"{config['model']['id']} chunk {chunk}: {len(cases)}문항·OFF/ON {len(rows)}회",
                f"OFF 함정답·clean 정답 {computed['OFF_lure_clean_correct']}쌍 · "
                f"ON 교정 {computed['ON_recovered_pairs']}쌍",
                f"잘림 {computed['truncated']}·형식/프로토콜 오류 {computed['invalid']}"
                " · 행동 검증만 수행",
            ],
        )
    except (OSError, ValueError, TypeError, KeyError, IndexError, zipfile.BadZipFile) as exc:
        code = str(exc)
        entry.update(
            status="verification_failed_or_incomplete",
            error_code=code if re.fullmatch(r"[A-Za-z0-9_]{1,180}", code) else type(exc).__name__,
        )
    return entry


def summarize_batch(state_paths, batch_index=None, *, root=ROOT):
    states = state_paths if isinstance(state_paths, (list, tuple)) else [state_paths]
    jobs = {}
    for state in states:
        value = read(state) if isinstance(state, (str, Path)) else state
        for job_id, job in value.get("jobs", {}).items():
            match = RUN_NAME.fullmatch(job_id)
            if match and (batch_index is None or int(match[1]) == batch_index):
                jobs[job_id] = job
    entries = [audit_run(job["run_dir"], root=root) for job in jobs.values() if job.get("run_dir")]
    models = []
    for model_id in recipe.MODELS.values():
        valid = [e for e in entries if e.get("verified") and e["model_id"] == model_id]
        require(
            len({e["chunk"] for e in valid}) == len(valid), "No_duplicate_pilot_chunks_in_batch"
        )
        require(
            len({e["cohort_sha256"] for e in valid}) <= 1, "Do_not_pool_different_pilot_cohorts"
        )
        strata = defaultdict(list)
        for entry in valid:
            strata[json.dumps(entry["hardware_stratum"], sort_keys=True)].append(entry)
        rows = [r for entry in valid for r in entry["behavior_rows"]]
        computed = metrics(rows) if rows and len(strata) <= 1 else None
        models.append(
            {
                "model_id": model_id,
                "completed_chunks": sorted(e["chunk"] for e in valid),
                "completed": {e["chunk"] for e in valid} == {1, 2},
                "metrics": computed,
                "cohort_sha256": valid[0]["cohort_sha256"] if valid else None,
                "hardware_mixed_no_pool": len(strata) > 1,
                "hardware_strata": [
                    {
                        "hardware_stratum": json.loads(key),
                        "completed_chunks": sorted(e["chunk"] for e in group),
                        "metrics": metrics([r for e in group for r in e["behavior_rows"]]),
                    }
                    for key, group in strata.items()
                ],
            }
        )
    compact = [{k: v for k, v in e.items() if k != "behavior_rows"} for e in entries]
    return {
        "batch_index": batch_index,
        "behavior_pilot_only": True,
        "models": models,
        "runs": compact,
        "limitation": LIMIT,
        "three_lines": [
            f"{m['model_id']}: {len(m['completed_chunks'])}/2 chunks · "
            + (
                f"OFF 적격쌍 {m['metrics']['OFF_lure_clean_correct']} · "
                f"ON 교정 {m['metrics']['ON_recovered_pairs']}"
                if m["metrics"]
                else "GPU 조건별 분리; 통합 집계 없음"
                if m["hardware_mixed_no_pool"]
                else "결과 대기"
            )
            for m in models
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-run")
    parser.add_argument("--state")
    parser.add_argument("--batch-index", type=int)
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--output-root", type=Path, default=recipe.OUTPUT)
    args = parser.parse_args(argv)
    result = (
        audit_run(args.audit_run)
        if args.audit_run
        else summarize_batch(args.state, args.batch_index)
    )
    if args.save:
        args.output_root.mkdir(parents=True, exist_ok=True)
        compact = {k: v for k, v in result.items() if k != "behavior_rows"}
        name = Path(args.audit_run).name + ".json" if args.audit_run else "batch_report.json"
        (args.output_root / name).write_text(
            json.dumps(compact, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in {"behavior_rows", "artifact_sha256", "runs"}
            },
            ensure_ascii=False,
        )
    )
    return 0 if result.get("verified", not args.audit_run) else 1


if __name__ == "__main__":
    raise SystemExit(main())
