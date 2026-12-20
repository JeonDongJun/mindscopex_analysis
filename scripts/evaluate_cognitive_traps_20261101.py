"""Export or evaluate unvalidated cognitive-trap candidates with the standard library.

No model/server is started. Network requests require an explicit --model; --dry-run
and --responses never contact an endpoint. Each question is an independent chat.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

LABELS = ("A", "B", "C", "D")
CONDITIONS = ("trap", "clean", "counterfactual", "counterfactual_clean")
UNUSABLE = ("format_error", "truncated", "error", "missing")
OUTCOMES = ("correct", "lure", "other", *UNUSABLE)
SYSTEM_PROMPT = (
    "문제를 읽고 가장 적절한 선택지 하나를 고르세요. "
    "설명 없이 대문자 A, B, C, D 중 하나만 출력하세요."
)
SYSTEM_PROMPT_EN = (
    "Read the question and choose the best option. "
    "Output exactly one uppercase letter A, B, C, or D without an explanation."
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            records.append(record)
    return records


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def request_sha256(request: dict[str, Any]) -> str:
    canonical = json.dumps(request, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_cases(paths: list[Path]) -> list[dict[str, Any]]:
    """Validate scoring fields before any export or network request."""
    cases: list[dict[str, Any]] = []
    seen: set[str] = set()
    pair_keys: set[tuple[str, str, str]] = set()
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        dataset_id = payload.get("dataset_id")
        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError(f"{path}: missing dataset_id")
        if payload.get("screening_status") != "unvalidated_candidate":
            raise ValueError(f"{path}: expected screening_status='unvalidated_candidate'")
        if not isinstance(payload.get("cases"), list):
            raise ValueError(f"{path}: cases must be a list")
        for original in payload["cases"]:
            if not isinstance(original, dict):
                raise ValueError(f"{path}: each case must be an object")
            row = dict(original)
            row["dataset_id"] = dataset_id
            for field in ("case_id", "scenario_id", "template_group_id", "family", "question"):
                if not isinstance(row.get(field), str) or not row[field].strip():
                    raise ValueError(f"{path}: missing or invalid {field}")
            case_id = row["case_id"]
            if case_id in seen:
                raise ValueError(f"duplicate case_id: {case_id}")
            seen.add(case_id)
            if row.get("condition") not in CONDITIONS:
                raise ValueError(f"{case_id}: invalid condition")
            if row.get("split_role") not in ("development", "heldout_template"):
                raise ValueError(f"{case_id}: invalid split_role")
            options = row.get("options")
            if not isinstance(options, dict) or set(options) != set(LABELS):
                raise ValueError(f"{case_id}: options must have exactly A, B, C, D")
            if any(not isinstance(options[label], str) or not options[label] for label in LABELS):
                raise ValueError(f"{case_id}: every option must be nonempty text")
            for field in ("correct_answer", "lure_answer", "shortcut_answer"):
                if row.get(field) not in LABELS:
                    raise ValueError(f"{case_id}: invalid {field}")
            if row["correct_answer"] == row["lure_answer"]:
                raise ValueError(f"{case_id}: correct_answer and lure_answer must differ")
            pair_key = (dataset_id, row["scenario_id"], row["condition"])
            if pair_key in pair_keys:
                raise ValueError(f"duplicate scenario/condition: {pair_key}")
            pair_keys.add(pair_key)
            cases.append(row)
    return cases


def select_cases(
    cases: list[dict[str, Any]],
    *,
    conditions: list[str] | None = None,
    split: str | None = None,
    limit: int | None = None,
    seed: int = 20261101,
) -> list[dict[str, Any]]:
    selected = [
        case
        for case in cases
        if (not conditions or case["condition"] in conditions)
        and (not split or case["split_role"] == split)
    ]
    random.Random(seed).shuffle(selected)
    return selected if limit is None else selected[:limit]


def request_for_case(
    case: dict[str, Any], model: str | None, temperature: float, max_tokens: int
) -> dict[str, Any]:
    """Whitelist request fields so dataset annotations cannot enter a model chat."""
    question = (
        case["question"]
        + "\n\n"
        + "\n".join(f"{label}. {case['options'][label]}" for label in LABELS)
    )
    request: dict[str, Any] = {
        "messages": [
            {"role": "system", "content": (
                SYSTEM_PROMPT_EN if case.get("language") == "en" else SYSTEM_PROMPT
            )},
            {"role": "user", "content": question},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if model:
        request["model"] = model
    return request


def export_questions(
    output: Path, cases: list[dict[str, Any]], requests: list[dict[str, Any]]
) -> None:
    write_jsonl(output / "requests.jsonl", requests)
    with (output / "human_questions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["item_id", "question", *LABELS, "response"])
        writer.writeheader()
        for index, case in enumerate(cases, 1):
            writer.writerow(
                {
                    "item_id": f"Q{index:05d}",
                    "question": case["question"],
                    **case["options"],
                    "response": "",
                }
            )
    with (output / "human_key.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["item_id", "case_id"])
        writer.writeheader()
        for index, case in enumerate(cases, 1):
            writer.writerow({"item_id": f"Q{index:05d}", "case_id": case["case_id"]})


def parse_answer(response: Any) -> str | None:
    """Accept one visible final label; never mine a label from an explanation."""
    if not isinstance(response, str):
        return None
    # Reject unbalanced/nested think markup rather than guessing which text is final.
    pieces = re.split(r"(</?think\s*>)", response, flags=re.IGNORECASE)
    visible: list[str] = []
    thinking = False
    for piece in pieces:
        if re.fullmatch(r"<think\s*>", piece, flags=re.IGNORECASE):
            if thinking:
                return None
            thinking = True
        elif re.fullmatch(r"</think\s*>", piece, flags=re.IGNORECASE):
            if not thinking:
                return None
            thinking = False
        elif not thinking:
            visible.append(piece)
    if thinking:
        return None
    final = "".join(visible).strip()
    match = re.fullmatch(r"(?:[Aa]nswer\s*:\s*|정답\s*:\s*)?([A-D])", final)
    return match.group(1) if match else None


def classify_response(case: dict[str, Any], response: dict[str, Any] | None) -> dict[str, Any]:
    """Keep failures out of the lure count, including error records containing A-D."""
    result: dict[str, Any] = {
        "case_id": case["case_id"],
        "dataset_id": case["dataset_id"],
        "scenario_id": case["scenario_id"],
        "template_group_id": case["template_group_id"],
        "family": case["family"],
        "condition": case["condition"],
        "split_role": case["split_role"],
        "correct_answer": case["correct_answer"],
        "lure_answer": case["lure_answer"],
        "shortcut_answer": case["shortcut_answer"],
        "parsed_answer": None,
    }
    if response is None:
        result["outcome"] = "missing"
        return result
    status = str(response.get("status") or "ok").lower().strip()
    finish = response.get("finish_reason")
    if status in ("error", "api_error", "transport_error"):
        outcome = "error"
    elif status in ("missing", "truncated", "format_error"):
        outcome = status
    elif status not in ("ok", "success", "complete", "completed"):
        outcome = "error"
    elif finish == "length":
        outcome = "truncated"
    elif finish not in (None, "", "stop", "eos"):
        outcome = "error"
    elif response.get("response") is None or response.get("response") == "":
        outcome = "missing"
    else:
        answer = parse_answer(response.get("response"))
        result["parsed_answer"] = answer
        if answer is None:
            outcome = "format_error"
        elif answer == case["correct_answer"]:
            outcome = "correct"
        elif answer == case["lure_answer"]:
            outcome = "lure"
        else:
            outcome = "other"
    result["outcome"] = outcome
    result["source_status"] = status
    result["finish_reason"] = finish
    return result


def rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def outcome_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(row["outcome"] for row in rows)
    total = len(rows)
    valid = sum(counts[key] for key in ("correct", "lure", "other"))
    shortcut = sum(row["parsed_answer"] == row["shortcut_answer"] for row in rows)
    return {
        "n_selected": total,
        "n_valid_labels": valid,
        "n_shortcut_selected": shortcut,
        "shortcut_rate_over_selected": rate(shortcut, total),
        "shortcut_rate_over_valid_labels": rate(shortcut, valid),
        "counts": {key: counts[key] for key in OUTCOMES},
        "rates_over_selected": {key: rate(counts[key], total) for key in OUTCOMES},
        "rates_over_valid_labels": {
            key: rate(counts[key], valid) for key in ("correct", "lure", "other")
        },
    }


def pair_summary(rows: list[dict[str, Any]], left: str, right: str) -> dict[str, Any]:
    grouped: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        if row["condition"] in (left, right):
            grouped[(row["dataset_id"], row["scenario_id"])][row["condition"]] = row
    counts = Counter()
    for pair in grouped.values():
        if left not in pair or right not in pair:
            counts["unavailable_design"] += 1
            continue
        first, second = pair[left], pair[right]
        if first["outcome"] in UNUSABLE or second["outcome"] in UNUSABLE:
            counts["unavailable_response"] += 1
            continue
        counts["evaluable"] += 1
        if left == "trap" and right == "clean":
            if second["outcome"] == "correct":
                counts["clean_correct"] += 1
                if first["outcome"] == "lure":
                    counts["trap_lure_and_clean_correct"] += 1
        else:
            if first["correct_answer"] == second["correct_answer"]:
                counts["gold_not_flipped"] += 1
                continue
            counts["gold_flipped_evaluable"] += 1
            if first["parsed_answer"] != second["parsed_answer"]:
                counts["response_flipped"] += 1
            if first["outcome"] == second["outcome"] == "correct":
                counts["both_correct"] += 1
    result: dict[str, Any] = {
        "conditions": [left, right],
        "n_scenarios_selected": len(grouped),
        "n_evaluable_pairs": counts["evaluable"],
        "n_unavailable_design_pairs": counts["unavailable_design"],
        "n_unavailable_response_pairs": counts["unavailable_response"],
    }
    if left == "trap" and right == "clean":
        joint = counts["trap_lure_and_clean_correct"]
        result.update(
            {
                "n_clean_correct": counts["clean_correct"],
                "n_trap_lure_and_clean_correct": joint,
                "trap_lure_and_clean_correct_rate": rate(joint, counts["evaluable"]),
                "trap_lure_rate_given_clean_correct": rate(joint, counts["clean_correct"]),
            }
        )
    else:
        denominator = counts["gold_flipped_evaluable"]
        result.update(
            {
                "n_gold_flipped_evaluable": denominator,
                "n_gold_not_flipped": counts["gold_not_flipped"],
                "n_response_flipped": counts["response_flipped"],
                "n_both_correct": counts["both_correct"],
                "response_flip_rate": rate(counts["response_flipped"], denominator),
                "gold_flip_compliance_rate": rate(counts["both_correct"], denominator),
            }
        )
    return result


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    families: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["family"], row["condition"])].append(row)
        families[row["family"]].append(row)
    return {
        "screening_status": "unvalidated_candidate",
        "design": {
            "n_datasets": len({row["dataset_id"] for row in rows}),
            "n_scenarios_selected": len({(row["dataset_id"], row["scenario_id"]) for row in rows}),
            "n_template_groups_selected": len(
                {(row["dataset_id"], row["template_group_id"]) for row in rows}
            ),
            "split_role_counts": dict(Counter(row["split_role"] for row in rows)),
        },
        "overall": outcome_summary(rows),
        "by_family_condition": [
            {"family": family, "condition": condition, **outcome_summary(group)}
            for (family, condition), group in sorted(groups.items())
        ],
        "paired_trap_clean": pair_summary(rows, "trap", "clean"),
        "counterfactual_gold_flip": pair_summary(rows, "trap", "counterfactual"),
        "counterfactual_clean_gold_flip": pair_summary(rows, "clean", "counterfactual_clean"),
        "paired_by_family": [
            {
                "family": family,
                "paired_trap_clean": pair_summary(group, "trap", "clean"),
                "counterfactual_gold_flip": pair_summary(group, "trap", "counterfactual"),
                "counterfactual_clean_gold_flip": pair_summary(
                    group, "clean", "counterfactual_clean"
                ),
            }
            for family, group in sorted(families.items())
        ],
        "cautions": [
            "Candidates have not been validated on humans or models.",
            "Rows sharing a template_group_id are clustered, not independent observations.",
            "Report template/scenario-level uncertainty; item counts are not independent samples.",
            "Filters/limits can remove one side of a pair; unavailable pairs are separate.",
            "Gold-flip compliance requires both answers correct, not just changing labels.",
        ],
    }


def load_responses(
    path: Path, selected_ids: set[str], human_key: Path | None = None
) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    else:
        rows = read_jsonl(path)
    mapping: dict[str, str] = {}
    if any(not row.get("case_id") and row.get("item_id") for row in rows):
        if human_key is None or not human_key.is_file():
            raise ValueError("item_id responses require the private human_key.csv mapping")
        with human_key.open(encoding="utf-8-sig", newline="") as handle:
            for key_row in csv.DictReader(handle):
                item_id, case_id = key_row.get("item_id"), key_row.get("case_id")
                if not item_id or not case_id or item_id in mapping:
                    raise ValueError("human key contains missing or duplicate identifiers")
                mapping[item_id] = case_id
    seen: set[str] = set()
    for row in rows:
        if not row.get("case_id") and row.get("item_id"):
            row["case_id"] = mapping.get(row["item_id"])
        case_id = row.get("case_id")
        if not isinstance(case_id, str) or not case_id:
            raise ValueError("response record is missing case_id")
        if case_id in seen:
            raise ValueError(f"duplicate response case_id: {case_id}")
        seen.add(case_id)
        if "response" not in row and not row.get("status"):
            raise ValueError(f"{case_id}: expected response or status")
    # A larger response file can be reused with a condition/split filter.
    return [row for row in rows if row["case_id"] in selected_ids]


def call_model(
    case_id: str,
    request_body: dict[str, Any],
    endpoint: str,
    api_key: str | None,
    timeout: float,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        endpoint, data=json.dumps(request_body).encode("utf-8"), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as handle:
            payload = json.load(handle)
    except urllib.error.HTTPError as exc:
        # Do not persist error bodies/URLs that could echo credentials.
        return {"case_id": case_id, "status": "api_error", "http_status": exc.code}
    except (urllib.error.URLError, TimeoutError, OSError):
        return {"case_id": case_id, "status": "transport_error"}
    except (ValueError, UnicodeError):
        return {"case_id": case_id, "status": "api_error", "error": "invalid_json"}
    if not isinstance(payload, dict) or payload.get("error"):
        return {"case_id": case_id, "status": "api_error", "error": "error_payload"}
    try:
        choice = payload["choices"][0]
        content = choice["message"]["content"]
        finish_reason = choice.get("finish_reason")
    except (KeyError, IndexError, TypeError):
        return {"case_id": case_id, "status": "api_error", "error": "invalid_choices"}
    if not isinstance(content, str):
        return {"case_id": case_id, "status": "api_error", "error": "nontext_content"}
    return {
        "case_id": case_id,
        "response": content,
        "status": "truncated" if finish_reason == "length" else "ok",
        "finish_reason": finish_reason,
        "usage": payload.get("usage"),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--responses", type=Path)
    parser.add_argument(
        "--response-items-only",
        action="store_true",
        help="Score only case IDs listed in --responses, including unanswered rows",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace existing output artifacts"
    )
    parser.add_argument(
        "--human-key", type=Path, help="Private item_id mapping; defaults to output/human_key.csv"
    )
    parser.add_argument("--model")
    parser.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument(
        "--api-key-env", help="Name of the environment variable holding the API key"
    )
    parser.add_argument("--condition", choices=CONDITIONS, nargs="+")
    parser.add_argument("--split", choices=("development", "heldout_template"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=20261101)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--timeout", type=float, default=120.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.dry_run and args.responses:
        parser.error("--dry-run and --responses are mutually exclusive")
    if args.response_items_only and not args.responses:
        parser.error("--response-items-only requires --responses")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.max_tokens < 1 or args.timeout <= 0 or args.temperature < 0:
        parser.error("max-tokens/timeout must be positive; temperature must be nonnegative")
    if not args.dry_run and not args.responses and not args.model:
        parser.error("network evaluation requires an explicit --model")
    api_key = None
    if not args.dry_run and not args.responses and args.api_key_env:
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            parser.error("the requested API key environment variable is empty or unset")
    try:
        cases = select_cases(
            load_cases(args.dataset),
            conditions=args.condition,
            split=args.split,
            limit=args.limit,
            seed=args.seed,
        )
        if not cases:
            raise ValueError("no cases match the selected filters")
        supplied = None
        if args.responses:
            supplied = load_responses(
                args.responses,
                {case["case_id"] for case in cases},
                args.human_key or args.output / "human_key.csv",
            )
            if args.response_items_only:
                response_ids = {row["case_id"] for row in supplied}
                cases = [case for case in cases if case["case_id"] in response_ids]
                if not cases:
                    raise ValueError("no response items match the selected dataset cases")
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    target_names = (
        [] if args.responses else ["requests.jsonl", "human_questions.csv", "human_key.csv"]
    )
    if not args.dry_run:
        target_names.extend(("scored_responses.jsonl", "summary.json"))
        response_target = args.output / "responses.jsonl"
        if not args.responses or response_target.resolve() != args.responses.resolve():
            target_names.append("responses.jsonl")
    existing = [name for name in target_names if (args.output / name).exists()]
    if existing and not args.overwrite:
        parser.error(
            "output artifacts already exist; use a new output or --overwrite: "
            + ", ".join(existing)
        )
    args.output.mkdir(parents=True, exist_ok=True)
    requests = [
        {
            "case_id": case["case_id"],
            "request": request_for_case(case, args.model, args.temperature, args.max_tokens),
        }
        for case in cases
    ]
    for exported in requests:
        exported["request_sha256"] = request_sha256(exported["request"])
    if not args.responses:
        export_questions(args.output, cases, requests)
    if args.dry_run:
        print(f"Exported {len(cases)} requests and human questions to {args.output}")
        scenarios = {(case["dataset_id"], case["scenario_id"]) for case in cases}
        if len(scenarios) < len(cases):
            print("Human export repeats scenarios; administer one variant per scenario per person.")
        return 0
    response_path = args.output / "responses.jsonl"
    if supplied is not None:
        responses = supplied
        # Do not overwrite a user's source file, including when scoring in place.
        if response_path.resolve() != args.responses.resolve():
            write_jsonl(response_path, responses)
    else:
        responses = []
        endpoint = args.base_url.rstrip("/") + "/chat/completions"
        with response_path.open("w", encoding="utf-8", newline="\n") as handle:
            for index, exported in enumerate(requests, 1):
                response = call_model(
                    exported["case_id"], exported["request"], endpoint, api_key, args.timeout
                )
                responses.append(response)
                handle.write(json.dumps(response, ensure_ascii=False) + "\n")
                handle.flush()
                print(f"{index}/{len(requests)}: {response['status']}")
    indexed = {row["case_id"]: row for row in responses}
    scored = [classify_response(case, indexed.get(case["case_id"])) for case in cases]
    write_jsonl(args.output / "scored_responses.jsonl", scored)
    summary = summarize(scored)
    summary["run"] = {
        "created_utc": datetime.now(UTC).isoformat(),
        "mode": "supplied_responses" if args.responses else "model",
        "model": args.model,
        "datasets": [str(path) for path in args.dataset],
        "dataset_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in args.dataset
        },
        "planned_request_sha256": {item["case_id"]: item["request_sha256"] for item in requests},
        "request_hash_scope": (
            "SHA256 of canonical UTF-8 request JSON, sorted keys and compact separators; "
            "planned inputs only, supplied-response provenance is not verified"
        ),
        "seed": args.seed,
        "seed_scope": "presentation_order_only; no generation seed sent",
        "conditions": args.condition,
        "split": args.split,
        "limit": args.limit,
        "response_items_only": args.response_items_only,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary["overall"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
