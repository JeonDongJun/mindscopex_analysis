"""Synthetic two-layer fixtures only: no empirical model result is fabricated."""

import copy
import gzip
import json
import math
import re
import shutil
import subprocess

import pytest

from scripts import report_cognitive_traps_2b_sae_pilot_20261102 as report


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def lines(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(value) + "\n" for value in values), encoding="utf-8")


def synthetic_run(root, *, extra_on_tokens=0, omit_prediction_for=None):
    """Four synthetic conditions, eight sequences, two layers, two tiny codebooks."""
    conditions = ("trap", "clean", "counterfactual", "counterfactual_clean")
    cases = [
        {
            "case_id": "synthetic_" + condition,
            "scenario_id": "synthetic_world",
            "family": "synthetic_family",
            "condition": condition,
            "question": "Synthetic fact.\nSynthetic query?",
            "atomic_facts": ["Synthetic fact."],
            "decisive_evidence": {"query": "Synthetic query?"},
            "options": dict(zip("ABCD", ("one", "two", "three", "four"), strict=True)),
            "correct_answer": "B" if condition.startswith("counterfactual") else "A",
            "lure_answer": "A" if condition.startswith("counterfactual") else "B",
        }
        for condition in conditions
    ]
    dataset = root / "pilot.json"
    dump(dataset, {"fixture": "SYNTHETIC ONLY", "cases": cases})
    entries = [
        {"variant": variant, "layer": layer, "top_k": 2, "sha256": "f" * 64}
        for variant in ("synthetic_K50", "synthetic_K100")
        for layer in (0, 1)
    ]
    config = {"dataset_path": "/content/synthetic/pilot.json", "sae_entries": entries}
    dump(root / "config_snapshot.json", config)
    (root / "worker_source.py").write_bytes(b"# SYNTHETIC FIXTURE: not a model worker\n")
    dump(
        root / "model_receipt.json",
        {"decoder_blocks": 2, "decoder_block_path": "synthetic.decoder.layers"},
    )
    dump(
        root / "run_receipt.json",
        {
            "dataset_sha256": report.file_hash(dataset),
            "selected_cases_sha256": report.digest(cases),
            "config_sha256": report.file_hash(root / "config_snapshot.json"),
            "source_sha256": report.file_hash(root / "worker_source.py"),
            "encoding_id": "SYNTHETIC_encoding",
            "state_policy": "post-decoder-block; synthetic fixture only",
        },
    )
    behavior, states, annotations = [], [], {}
    for case in cases:
        for mode in ("off", "on"):
            key = case["case_id"] + "_" + mode
            answer = (
                case["lure_answer"]
                if case["condition"] == "trap" and mode == "off"
                else case["correct_answer"]
            )
            extra = extra_on_tokens if mode == "on" else 0
            generated = [22] * extra + [21, 91]
            row = {
                "run_key": key,
                "case_id": case["case_id"],
                "scenario_id": case["scenario_id"],
                "family": case["family"],
                "condition": case["condition"],
                "mode": mode,
                "enable_thinking": mode == "on",
                "status": "ok",
                "correct_answer": case["correct_answer"],
                "lure_answer": case["lure_answer"],
                "answer": answer,
                "outcome": "lure" if answer == case["lure_answer"] else "correct",
                "score_text": "<think>" + "x " * extra + "</think>" + answer if extra else answer,
                "generated_ids": generated,
                "generated_tokens": len(generated),
                "generated_ids_sha256": report.digest(generated),
                "max_new_tokens": 100,
                "finish_reason": "eos",
                "eos_terminated": True,
                "prompt": {
                    "text": "SYS\n" + case["question"],
                    "input_ids": [90, 10, 11],
                    "ids_sha256": report.digest([90, 10, 11]),
                    "initial_thinking": False,
                    "offsets": [[0, 0], [4, 19], [20, 36]],
                },
            }
            behavior.append(row)
            tokens = [
                {
                    "position": 0,
                    "token_id": 90,
                    "decoded_piece": "<synthetic_special>",
                    "source": "prompt",
                    "regions": ["prompt_template"],
                    "char_offset": [0, 0],
                },
                {
                    "position": 1,
                    "token_id": 10,
                    "decoded_piece": "fact",
                    "source": "prompt",
                    "regions": ["prompt_fact_0"],
                    "char_offset": [4, 19],
                },
                {
                    "position": 2,
                    "token_id": 11,
                    "decoded_piece": "query",
                    "source": "prompt",
                    "regions": ["prompt_query"],
                    "char_offset": [20, 36],
                },
            ]
            tokens += [
                {
                    "position": 3 + i,
                    "token_id": 22,
                    "decoded_piece": "thinking",
                    "source": "generated",
                    "regions": ["generation_reasoning"],
                }
                for i in range(extra)
            ]
            tokens += [
                {
                    "position": 3 + extra,
                    "token_id": 21,
                    "decoded_piece": answer,
                    "source": "generated",
                    "regions": ["generation_final"],
                },
                {
                    "position": 4 + extra,
                    "token_id": 91,
                    "decoded_piece": "<eos>",
                    "source": "generated",
                    "regions": ["generation_special"],
                },
            ]
            for token in tokens:
                token["is_answer_prediction_position"] = (
                    token["position"] == 2 + extra
                    and (case["case_id"], mode) != omit_prediction_for
                )
                token["is_final_label"] = token["position"] == 3 + extra
            annotations[key] = tokens
            token_path = root / "states" / key / "tokens.json"
            dump(token_path, tokens)
            layers = []
            for layer in (0, 1):
                path = token_path.parent / f"layer{layer:02d}.pt"
                path.write_bytes(b"SYNTHETIC FIXTURE: not a tensor or a model state")
                layers.append(
                    {
                        "layer": layer,
                        "path": f"/content/synthetic/states/{key}/{path.name}",
                        "sha256": report.file_hash(path),
                        "shape": [len(tokens), 2],
                    }
                )
            states.append(
                {
                    "run_key": key,
                    "case_id": case["case_id"],
                    "family": case["family"],
                    "condition": case["condition"],
                    "mode": mode,
                    "outcome": row["outcome"],
                    "layers": layers,
                    "token_path": f"/content/synthetic/states/{key}/tokens.json",
                    "token_sha256": report.file_hash(token_path),
                    "tokens_selected": len(tokens),
                    "tokens_total": len(tokens),
                    "token_stride": 1,
                    "all_ids_sha256": report.digest([90, 10, 11] + generated),
                }
            )
    lines(root / "behavior.jsonl", behavior)
    lines(root / "states_index.jsonl", states)
    receipts = []
    for entry in entries:
        path = root / "sparse" / f"{entry['variant']}_layer{entry['layer']:02d}.jsonl.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            for state in states:
                for token in annotations[state["run_key"]]:
                    region = token["regions"][0]
                    value = (
                        999
                        if region == "prompt_template"
                        else 888
                        if region == "generation_special"
                        else 100
                        if region == "generation_reasoning"
                        else 4
                        if region == "prompt_query"
                        else 2
                    )
                    value += entry["layer"]
                    sparse = {
                        **{
                            key: state[key]
                            for key in (
                                "run_key",
                                "case_id",
                                "family",
                                "condition",
                                "mode",
                                "outcome",
                            )
                        },
                        **token,
                        "variant": entry["variant"],
                        "layer": entry["layer"],
                        "feature_namespace": "SYNTHETIC/" + entry["variant"],
                        "feature_ids": [3, 7],
                        "feature_values": [value, value / 2],
                        "feature_contribution_norm_over_hidden": [value / 10, value / 20],
                        "activation_max": value,
                        "activation_sum": value * 1.5,
                        "hidden_l2": 10,
                        "contribution_norm_sum_over_hidden_l2": value * 0.15,
                        "contribution_norm_max_over_hidden_l2": value / 10,
                    }
                    handle.write(json.dumps(sparse) + "\n")
                    count += 1
        receipts.append(
            {
                **entry,
                "checkpoint_sha256": entry["sha256"],
                "states_index_sha256": report.file_hash(root / "states_index.jsonl"),
                "feature_namespace": "SYNTHETIC/" + entry["variant"],
                "encoding_id": "SYNTHETIC_encoding",
                "input_normalization": "identity",
                "subtract_decoder_bias": False,
                "sparse_path": f"/content/synthetic/sparse/{path.name}",
                "sparse_sha256": report.file_hash(path),
                "tokens": count,
                "fvu_centered_global": 1 + entry["layer"],
                "uncentered_error_energy_ratio": 0.1 + entry["layer"],
            }
        )
    lines(root / "sae_index.jsonl", receipts)
    return cases, behavior


def test_complete_fixture_coverage_hashes_and_denominators(tmp_path):
    synthetic_run(tmp_path)
    summary = report.build_summary(tmp_path, expected_layers=(0, 1), verify_state_files=True)
    coverage = summary["coverage"]
    assert coverage["artifact_audit_passed"]
    assert coverage["expected_sequences"] == coverage["observed_sequences"] == 8
    assert coverage["verified_sparse_hashes"] == coverage["verified_sparse_token_coverage"] == 4
    assert coverage["locally_rehashed_state_files"] == 16
    assert all(scan["stream_passes"] == 1 for scan in summary["sparse_audits"])
    assert summary["representative"]["actual_misfire"]
    assert summary["representative"]["case_id"] == "synthetic_trap"
    off = next(
        row
        for row in summary["behavior"]["groups"]
        if (row["mode"], row["family"], row["condition"]) == ("off", "ALL", "ALL")
    )
    assert off["correct"] == 3 and off["lure"] == 1 and off["planned"] == 4


@pytest.mark.parametrize("tamper_snapshot_value", [False, True])
def test_source_config_exact_bytes_and_snapshot_parsed_values_are_distinct_checks(
    tmp_path, tamper_snapshot_value
):
    synthetic_run(tmp_path)
    config_path = tmp_path / "config_snapshot.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    source_path = tmp_path / "source_config.json"
    source_path.write_text(json.dumps(config, indent=7, sort_keys=True) + "\n", encoding="utf-8")
    assert report.file_hash(source_path) != report.file_hash(config_path)
    receipt_path = tmp_path / "run_receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["config_sha256"] = report.file_hash(source_path)
    dump(receipt_path, receipt)
    if tamper_snapshot_value:
        config["seed"] = 999
        dump(config_path, config)
    summary = report.build_summary(tmp_path, expected_layers=(0, 1))
    audit = summary["provenance"]["config_audit"]
    assert audit["receipt_hash_basis"] == "source_config_exact_bytes"
    assert audit["receipt_config_sha256"] == receipt["config_sha256"]
    assert audit["parsed_source_snapshot_values_match"] is not tamper_snapshot_value
    codes = {row["code"] for row in summary["issues"]}
    assert "config_receipt_hash_mismatch" not in codes
    assert ("source_config_snapshot_value_mismatch" in codes) is tamper_snapshot_value
    assert summary["coverage"]["artifact_audit_passed"] is not tamper_snapshot_value


def test_missing_and_truncated_keep_planned_denominators(tmp_path):
    _, behavior = synthetic_run(tmp_path)
    behavior.pop()
    row = next(
        row for row in behavior if row["case_id"] == "synthetic_trap" and row["mode"] == "on"
    )
    row.update(finish_reason="length", eos_terminated=False, outcome="truncated")
    lines(tmp_path / "behavior.jsonl", behavior)
    summary = report.build_summary(tmp_path, expected_layers=(0, 1))
    on = next(
        row
        for row in summary["behavior"]["groups"]
        if (row["mode"], row["family"], row["condition"]) == ("on", "ALL", "ALL")
    )
    assert on["planned"] == 4 and on["missing"] == 1 and on["truncated"] == 1
    assert on["correct"] == 2
    assert not summary["coverage"]["artifact_audit_passed"]
    assert all(
        row["on_mean"] is None and row["on_minus_off"] is None
        for row in summary["on_minus_off_answer_prediction"]
        if row["case_id"] == "synthetic_trap"
    )


def test_generation_costs_include_truncation_and_separate_valid_completion(tmp_path):
    _, behavior = synthetic_run(tmp_path, extra_on_tokens=3)
    on_rows = [row for row in behavior if row["mode"] == "on"]
    for row, duration in zip(on_rows, (10.0, 20.0, None, 40.0), strict=True):
        row["elapsed_seconds"] = duration
    on_rows[0].update(
        finish_reason="length", eos_terminated=False, outcome="truncated", max_new_tokens=5
    )
    lines(tmp_path / "behavior.jsonl", behavior)
    summary = report.build_summary(tmp_path, expected_layers=(0, 1))
    all_on = next(
        row
        for row in summary["generation_costs"]
        if row["mode"] == "on" and row["cohort"] == "all_observed"
    )
    valid_on = next(
        row
        for row in summary["generation_costs"]
        if row["mode"] == "on" and row["cohort"] == "valid_completed"
    )
    assert all_on["selected_runs"] == all_on["observed_runs"] == all_on["planned_runs"] == 4
    assert all_on["truncated_runs"] == 1 and all_on["generated_tokens_sum"] == 20
    assert all_on["generated_tokens_mean"] == all_on["generated_tokens_median"] == 5
    assert all_on["generated_tokens_max"] == 5
    assert all_on["time_observations"] == 3 and all_on["missing_time_measurements"] == 1
    assert all_on["elapsed_seconds_sum"] == 70 and all_on["elapsed_seconds_median"] == 20
    assert valid_on["selected_runs"] == valid_on["token_observations"] == 3
    assert valid_on["truncated_runs"] == 0 and valid_on["generated_tokens_sum"] == 15
    assert valid_on["time_observations"] == 2 and valid_on["missing_time_measurements"] == 1
    assert valid_on["elapsed_seconds_sum"] == 60 and valid_on["elapsed_seconds_median"] == 30
    assert "토큰 합/평균/중앙/최대" in report.markdown_report(summary)
    assert 'id="costs"' in report.html_report(summary)


def test_length_bias_excluded_from_exact_common_prompt_comparison(tmp_path):
    synthetic_run(tmp_path, extra_on_tokens=7)
    summary = report.build_summary(tmp_path, expected_layers=(0, 1))
    assert all(row["on_minus_off"] == 0 for row in summary["on_off_common_prompt"])
    assert all(
        row["off_tokens"] == row["on_tokens"] == 1 for row in summary["on_off_common_prompt"]
    )
    maxima = summary["activation_maxima"]
    assert max(row["value"] for row in maxima if row["scope"] == "special_template") > max(
        row["value"] for row in maxima if row["scope"] == "content"
    )
    assert any(
        row["position"] > 2 and row["regions"] == ["generation_reasoning"]
        for row in maxima
        if row["scope"] == "content" and row["mode"] == "on"
    )


def test_region_reconstruction_ratio_weights_energy_and_preserves_missing_denominators(tmp_path):
    synthetic_run(tmp_path, extra_on_tokens=2)
    entries = list(report.jsonl(tmp_path / "sae_index.jsonl"))
    for entry in entries:
        path = tmp_path / "sparse" / entry["sparse_path"].rsplit("/", 1)[-1]
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle]
        for row in rows:
            measurement = None
            if row["mode"] == "on" and row["regions"] == ["generation_reasoning"]:
                if row["case_id"] == "synthetic_trap":
                    measurement = (1.0, 1.0) if row["position"] == 3 else (9.0, 99.0)
                elif row["case_id"] == "synthetic_clean" and row["position"] == 3:
                    measurement = (2.0, 0.0)
            if measurement is not None:
                error, energy = measurement
                row.update(
                    reconstruction_error_sq=error,
                    hidden_energy_sq=energy,
                    hidden_l2=math.sqrt(energy),
                )
                normalized = (
                    [value / math.sqrt(energy) for value in row["feature_values"]]
                    if energy > 0
                    else None
                )
                row["feature_contribution_norm_over_hidden"] = normalized
                row["contribution_norm_sum_over_hidden_l2"] = (
                    sum(normalized) if normalized else None
                )
                row["contribution_norm_max_over_hidden_l2"] = (
                    max(normalized) if normalized else None
                )
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        entry["sparse_sha256"] = report.file_hash(path)
    lines(tmp_path / "sae_index.jsonl", entries)
    summary = report.build_summary(tmp_path, expected_layers=(0, 1))

    def phase(case, region):
        return next(
            row
            for row in summary["phase_means"]
            if row["variant"] == "synthetic_K50"
            and row["layer"] == 0
            and row["mode"] == "on"
            and row["case_id"] == case
            and row["region"] == region
        )

    weighted = phase("synthetic_trap", "generation_reasoning")
    assert weighted["reconstruction_error_sq_sum"] == 10
    assert weighted["hidden_energy_sq_sum"] == 100
    assert weighted["weighted_uncentered_error_energy_ratio"] == pytest.approx(0.1)
    assert weighted["weighted_uncentered_error_energy_ratio"] != pytest.approx((1 + 9 / 99) / 2)
    assert weighted["reconstruction_energy_observations"] == 2
    assert weighted["missing_reconstruction_energy_observations"] == 0
    missing = phase("synthetic_trap", "prompt_query")
    assert missing["reconstruction_energy_observations"] == 0
    assert missing["missing_reconstruction_energy_observations"] == 1
    assert (
        missing["reconstruction_error_sq_sum"] is None and missing["hidden_energy_sq_sum"] is None
    )
    zero = phase("synthetic_clean", "generation_reasoning")
    assert zero["reconstruction_energy_observations"] == 1
    assert zero["missing_reconstruction_energy_observations"] == 1
    assert zero["zero_hidden_energy_observations"] == 1
    assert zero["hidden_energy_sq_sum"] == 0 and zero["reconstruction_error_sq_sum"] == 2
    assert zero["weighted_uncentered_error_energy_ratio"] is None


def test_missing_checkpoint_and_wrong_sparse_hash_are_detected(tmp_path):
    synthetic_run(tmp_path)
    entries = list(report.jsonl(tmp_path / "sae_index.jsonl"))
    entries.pop()
    entries[0]["sparse_sha256"] = "0" * 64
    lines(tmp_path / "sae_index.jsonl", entries)
    summary = report.build_summary(tmp_path, expected_layers=(0, 1))
    codes = {row["code"] for row in summary["issues"]}
    assert {"missing_sae_checkpoint", "sparse_compressed_hash_mismatch"} <= codes
    assert summary["coverage"]["observed_sae_checkpoints"] == 3


def test_decision_regions_require_valid_final_flags_and_preserve_raw_regions():
    row = {
        "regions": ["generation_final"],
        "outcome": "correct",
        "is_answer_prediction_position": True,
        "is_final_label": True,
    }
    assert report.normalized_regions(row) == {
        "generation_final",
        "answer_prediction",
        "final_answer_label",
    }
    assert row["regions"] == ["generation_final"]
    row["outcome"] = "truncated"
    assert report.normalized_regions(row) == {"generation_final"}
    assert report.normalized_regions(row, valid_final=True) == {
        "generation_final",
        "answer_prediction",
        "final_answer_label",
    }


def test_decision_stage_contrast_and_missing_measurements_are_not_imputed(tmp_path):
    synthetic_run(tmp_path / "complete", extra_on_tokens=3)
    summary = report.build_summary(tmp_path / "complete", expected_layers=(0, 1))
    decision = summary["on_minus_off_answer_prediction"]
    assert len(decision) == 16 and all(row["valid_pair"] for row in decision)
    assert all(row["on_minus_off"] == pytest.approx(14.4) for row in decision)
    assert all(row["off_positions"] == [2] and row["on_positions"] == [5] for row in decision)
    assert all("prior_context_differ" in row["comparison_scope"] for row in decision)
    assert all(row["on_minus_off"] == 0 for row in summary["on_off_common_prompt"])
    synthetic_run(
        tmp_path / "missing", extra_on_tokens=3, omit_prediction_for=("synthetic_trap", "on")
    )
    missing = report.build_summary(tmp_path / "missing", expected_layers=(0, 1))
    coverage = missing["decision_contrast_coverage"]
    assert coverage["valid_pairs"] == 12 and coverage["missing_pairs"] == 4
    assert coverage["missing_flag_or_measurement_with_valid_behavior_finals"] == 4
    absent = [
        row
        for row in missing["on_minus_off_answer_prediction"]
        if row["case_id"] == "synthetic_trap"
    ]
    assert all(row["on_mean"] is None and row["on_minus_off"] is None for row in absent)


def test_report_files_standalone_html_and_no_fabricated_fallback_misfire(tmp_path):
    _, behavior = synthetic_run(tmp_path)
    for row in behavior:
        if row["outcome"] == "lure":
            row.update(outcome="correct", answer="A", score_text="A")
    lines(tmp_path / "behavior.jsonl", behavior)
    output = tmp_path / "report"
    summary = report.write_report(tmp_path, output, expected_layers=(0, 1), make_png=False)
    assert not summary["representative"]["actual_misfire"]
    assert "descriptive" in summary["representative"]["selection"]
    assert {path.name for path in output.iterdir()} == {"summary.json", "report.md", "report.html"}
    altered = copy.deepcopy(summary)
    altered["activation_maxima"][0]["decoded_piece"] = "</script><img src=x onerror=bad>"
    markup = report.html_report(altered)
    assert "</script><img" not in markup
    assert "<script src=" not in markup
    assert "token" in markup and "<svg" not in markup  # SVG is constructed by inline JavaScript.


def test_remote_artifact_basename_and_tree_fallback(tmp_path):
    path = tmp_path / "states" / "key" / "tokens.json"
    dump(path, [])
    assert (
        report.resolve_artifact(tmp_path, "/content/out/states/key/tokens.json", run_key="key")
        == path
    )
    assert report.resolve_artifact(tmp_path, "/content/not-present.bin") is None


def test_inline_javascript_parses_and_preserves_escaped_token_text(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("Optional Node syntax check is unavailable")
    synthetic_run(tmp_path)
    summary = report.build_summary(tmp_path, expected_layers=(0, 1))
    token_text = "</script><img src=x onerror=bad>"
    summary["activation_maxima"][0]["decoded_piece"] = token_text
    markup = report.html_report(summary)
    script = re.search(r"<script>(.*)</script>", markup, re.DOTALL)[1]
    parsed = subprocess.run([node, "--check"], input=script, text=True, capture_output=True)
    assert parsed.returncode == 0, parsed.stderr
    declaration = script.split("const el=", 1)[0]
    result = subprocess.run(
        [node],
        input=declaration + ";process.stdout.write(D.activation_maxima[0].decoded_piece)",
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == token_text
