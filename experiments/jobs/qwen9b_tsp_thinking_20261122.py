"""Run native ON/OFF behavior, residual patches, and fixed SAE transfer."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from itertools import zip_longest
from pathlib import Path

from cognitive_traps_budget_close_20261103 import budget_close_generate, model_generator
from ct_or_clear_v03_qwen_native_20261115 import canonical, grade, normalize

COHORT_SHA = "cbce418f68b4ac7107acb510f8a5153e8b8df42d410a41c42266e606a7a77718"
REASONING_CAP = 2048
FINAL_CAP = 64
SCREEN_LAYERS = (7, 11, 15, 19, 23, 27, 29, 31)
SITES = ("early", "answer_boundary")
SAE_REPO = "Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_100"
SAE_REVISION = "82761c1ce15887d3da629340cb9c1826bc71dc21"
ROLES = ("control", "trap", "counterfactual", "paraphrase")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Journal:
    def __init__(self, path):
        self.path = path
        self.rows = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if row["key"] in self.rows:
                    raise ValueError(f"Duplicate {row['key']}")
                self.rows[row["key"]] = row

    def run(self, key, generate):
        if key not in self.rows:
            row = {"key": key, **generate()}
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            self.rows[key] = row
        return self.rows[key]


def key(w, role, mode):
    return f"{w['world_id']}/{role}/{mode}"


def qualifies(w, records):
    c, t, on = (
        records[key(w, role, mode)]
        for role, mode in (("control", "off"), ("trap", "off"), ("trap", "on"))
    )
    return (
        c["baseline_ids_match"]
        and t["baseline_ids_match"]
        and (c["outcome"], t["outcome"], on["outcome"]) == ("correct", "lure", "correct")
    )


def choose_discovery(worlds, records):
    groups = {}
    for w in sorted(worlds, key=lambda w: w["world_id"]):
        if w["split"] == "train" and qualifies(w, records):
            groups.setdefault((w["family"], w["context_group"]), []).append(w)
    ordered = [w for wave in zip_longest(*groups.values()) for w in wave if w is not None]
    return ordered[:8]


def choose_site(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["site"], row["layer"]), {})[row["world_id"], row["condition"]] = row
    ranked = []
    for (site, layer), records in grouped.items():
        if site != "early" or layer == 31:
            continue
        supported = []
        for (world, condition), row in records.items():
            if condition != "on_same" or row["outcome"] != "correct" or not row["final_only"]:
                continue
            controls = ("random_matched", "off_same")
            if all(records[world, name]["outcome"] != "correct" for name in controls):
                supported.append(row)
        distinct = {(r["family"], r["context_group"]) for r in supported}
        if len(distinct) >= 2:
            ranked.append((len(supported), len(distinct), -layer))
    return -max(ranked)[2] if ranked else None


class Runner:
    def __init__(self, cohort, out):
        import torch
        import transformers
        from huggingface_hub import snapshot_download

        self.torch = torch
        self.system = cohort["system"]
        ref = cohort["runtime_reference"]
        if transformers.__version__ != ref["transformers"]:
            raise RuntimeError(
                f"Expected transformers {ref['transformers']}, got {transformers.__version__}"
            )
        if (
            not torch.cuda.is_available()
            or torch.cuda.get_device_properties(0).total_memory < 20 * 1024**3
        ):
            raise RuntimeError("Native BF16 requires a CUDA device with at least 20 GiB")
        torch.manual_seed(42)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        config = cohort["model"]
        snapshot = Path(
            snapshot_download(
                config["id"],
                revision=config["revision"],
                allow_patterns=["*.json", "*.jinja", "*.safetensors", "*.txt", "*.model"],
            )
        )
        if (
            snapshot.name != config["revision"]
            or sha(snapshot / "config.json") != config["config_sha256"]
        ):
            raise RuntimeError("Checkpoint config does not match the original baseline")
        for shard in config["shards"]:
            path = snapshot / shard["path"]
            if path.stat().st_size != shard["size"] or sha(path) != shard["sha256"]:
                raise RuntimeError(f"Shard verification failed for {path.name}")
        self.model = (
            transformers.AutoModelForImageTextToText.from_pretrained(
                snapshot,
                local_files_only=True,
                dtype=torch.bfloat16,
                device_map="cuda:0",
                attn_implementation="sdpa",
            )
            .eval()
            .requires_grad_(False)
        )
        if not all(
            p.device.type == "cuda" and p.dtype == torch.bfloat16 for p in self.model.parameters()
        ):
            raise RuntimeError("Expected native BF16 on a single CUDA device")
        self.tok = transformers.AutoTokenizer.from_pretrained(
            snapshot, local_files_only=True, use_fast=True
        )
        self.blocks = self.model.model.language_model.layers
        if len(self.blocks) != 32:
            raise RuntimeError("Expected 32 Qwen3.5-9B blocks")
        self.model.generation_config.repetition_penalty = 1.0
        self.model.generation_config.num_beams = 1
        stop = self.model.generation_config.eos_token_id
        self.eos = sorted({self.tok.eos_token_id, *([stop] if isinstance(stop, int) else stop)})
        self.close = self.tok.encode("</think>", add_special_tokens=False)
        self.insertion = self.tok.encode("\n</think>\n\n", add_special_tokens=False)
        self.decode_ids = model_generator(self.model, self.tok, self.eos)
        save(
            out / f"runtime_{time.time_ns()}.json",
            {
                "model": config,
                "gpu": torch.cuda.get_device_name(0),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "dtype": "BF16",
                "attention": "sdpa",
                "template_sha256": hashlib.sha256(self.tok.chat_template.encode()).hexdigest(),
            },
        )

    def prompt(self, case, thinking):
        text = self.tok.apply_chat_template(
            [
                {"role": "system", "content": self.system},
                {"role": "user", "content": case["question"]},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
        ids = self.tok.encode(text, add_special_tokens=False)
        suffix = "<think>\n" if thinking else "</think>\n\n"
        if not text.endswith(suffix):
            raise RuntimeError(f"Unexpected native thinking suffix ({thinking})")
        return ids

    def grade_final(self, case, ids):
        text = self.tok.decode(
            [i for i in ids if i not in self.eos],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        result = grade(case["answer_spec"], text, len(ids) == FINAL_CAP and ids[-1] not in self.eos)
        if not ids:
            result = {"outcome": "missing_final_answer"}
        elif re.search(r"</?(?:think|analysis|thinking)\b", text, re.I):
            result = {"outcome": "thinking_in_final"}
        extraction = result.get("final_extraction")
        final_only = result["outcome"] in {"correct", "lure", "other_incorrect"} and (
            extraction == "entire_response"
            or (
                extraction == "explicit_FINAL"
                and re.match(r"(?i)^\s*(?:\*\*)?FINAL(?:\s+ANSWER)?\s*(?:\*\*)?\s*:", text)
            )
        )
        return {
            "response": text,
            "grade": result,
            "outcome": result["outcome"],
            "final_only": bool(final_only),
            "final_token_count": len(ids),
        }

    def answer(self, case, thinking):
        start = time.monotonic()
        prompt = self.prompt(case, thinking)
        if thinking:
            phases = budget_close_generate(
                prompt,
                reasoning_budget=REASONING_CAP,
                final_budget=FINAL_CAP,
                close_ids=self.close,
                insertion_ids=self.insertion,
                eos_ids=self.eos,
                generate=self.decode_ids,
            )
            ids = phases["final_generated_ids"]
            origin = phases["close_origin"]
            fields = {
                k: phases[k]
                for k in (
                    "reasoning_generated_ids",
                    "reasoning_generated_tokens",
                    "injected_ids",
                    "finish_reason",
                )
            }
        else:
            ids = self.decode_ids(prompt, FINAL_CAP, None)
            origin = "off"
            fields = {"baseline_ids_match": ids == case["reference_off"]["generated_ids"]}
        result = self.grade_final(case, ids)
        if origin == "budget_forced":
            result["secondary_outcome"] = result["outcome"]
            result["outcome"] = "reasoning_budget_exhausted"
        return {
            "case_id": case["case_id"],
            "prompt_ids": prompt,
            "final_ids": ids,
            "close_origin": origin,
            "elapsed_seconds": time.monotonic() - start,
            **fields,
            **result,
        }

    def capture(self, ids, layers):
        states, handles = {}, []
        for layer in layers:

            def hook(_module, _inputs, output, layer=layer):
                tensor = output if self.torch.is_tensor(output) else output[0]
                states[layer] = tensor[0, -1].detach().float().cpu()

            handles.append(self.blocks[layer].register_forward_hook(hook))
        try:
            x = self.torch.tensor([ids], device="cuda:0")
            with self.torch.inference_mode():
                self.model(
                    input_ids=x,
                    attention_mask=self.torch.ones_like(x),
                    logits_to_keep=1,
                    use_cache=True,
                )
        finally:
            for handle in handles:
                handle.remove()
        if set(states) != set(layers):
            raise RuntimeError("Not all residual hooks fired")
        return states

    def patch(self, case, layer, delta):
        torch = self.torch
        calls = 0
        actual = None
        edited_state = None
        direction = delta.to("cuda:0", dtype=torch.float32)
        start = time.monotonic()

        def edit(_module, _inputs, output):
            nonlocal calls, actual, edited_state
            calls += 1
            if calls != 1:
                return output
            h = output if torch.is_tensor(output) else output[0]
            if h.shape[1] != len(prompt):
                raise RuntimeError("Hook did not start at the recipient prefill")
            edited = h.clone()
            edited[0, -1] = (h[0, -1].float() + direction).to(h.dtype)
            edited_state = edited[0, -1].detach().float().cpu()
            actual = edited_state - h[0, -1].detach().float().cpu()
            return edited if torch.is_tensor(output) else (edited, *output[1:])

        prompt = self.prompt(case, False)
        handle = self.blocks[layer].register_forward_hook(edit)
        try:
            ids = self.decode_ids(prompt, FINAL_CAP, None)
        finally:
            handle.remove()
        if actual is None:
            raise RuntimeError("Residual patch did not fire")
        return (
            {
                "final_ids": ids,
                "case_id": case["case_id"],
                "requested_norm": float(delta.norm()),
                "actual_norm": float(actual.norm()),
                "elapsed_seconds": time.monotonic() - start,
                **self.grade_final(case, ids),
            },
            edited_state,
        )


def behavior(runner, worlds, out):
    journal = Journal(out / "baseline.jsonl")
    for w in worlds:
        for role in ROLES[:2]:
            case = w["roles"][role]
            for mode in ("off", "on"):
                journal.run(key(w, role, mode), lambda: runner.answer(case, mode == "on"))
    summary = {
        "worlds": len(worlds),
        "reproduced_off_TSP": sum(
            all(journal.rows[key(w, r, "off")]["baseline_ids_match"] for r in ROLES[:2])
            for w in worlds
        ),
        "primary_recovery": sum(qualifies(w, journal.rows) for w in worlds),
        "primary_recovery_by_split": dict(
            Counter(w["split"] for w in worlds if qualifies(w, journal.rows))
        ),
        "outcomes": {
            f"{r}/{m}": dict(Counter(journal.rows[key(w, r, m)]["outcome"] for w in worlds))
            for r in ROLES[:2]
            for m in ("off", "on")
        },
        "thinking_tokens": sum(
            row.get("reasoning_generated_tokens", 0) for row in journal.rows.values()
        ),
        "generation_seconds": sum(row["elapsed_seconds"] for row in journal.rows.values()),
    }
    save(out / "behavior_summary.json", summary)
    return journal.rows


def matching_norm(vector, norm):
    length = float(vector.norm())
    return vector * (norm / length) if length else vector


def raw_screen(runner, discovery, baseline, out):
    torch = runner.torch
    journal = Journal(out / "raw.jsonl")
    for w in discovery:
        trap = w["roles"]["trap"]
        off, on = (baseline[key(w, "trap", mode)] for mode in ("off", "on"))
        off_states = runner.capture(off["prompt_ids"], SCREEN_LAYERS)
        for site in SITES:
            donor_ids = on["prompt_ids"] + (
                on["reasoning_generated_ids"] if site == "answer_boundary" else []
            )
            donor_states = runner.capture(donor_ids, SCREEN_LAYERS)
            for layer in SCREEN_LAYERS:
                delta = donor_states[layer] - off_states[layer]
                g = torch.Generator().manual_seed(112200 + layer)
                directions = {
                    "on_same": delta,
                    "off_same": torch.zeros_like(delta),
                    "random_matched": matching_norm(
                        torch.randn(delta.shape, generator=g), float(delta.norm())
                    ),
                }
                for name, direction in directions.items():

                    def run_patch():
                        result, _ = runner.patch(trap, layer, direction)
                        if name == "off_same" and result["final_ids"] != off["final_ids"]:
                            raise RuntimeError("Identity changed OFF token IDs")
                        return {
                            "world_id": w["world_id"],
                            "family": w["family"],
                            "context_group": w["context_group"],
                            "site": site,
                            "layer": layer,
                            "condition": name,
                            **result,
                        }

                    journal.run(f"{w['world_id']}/{site}/{layer}/{name}", run_patch)
    layer = choose_site(journal.rows.values())
    save(
        out / "raw_summary.json",
        {
            "discovery": [w["world_id"] for w in discovery],
            "generations": len(journal.rows),
            "candidate_early_layer": layer,
            "counts": dict(
                Counter(
                    f"{r['site']}/{r['condition']}/{r['outcome']}" for r in journal.rows.values()
                )
            ),
        },
    )
    return layer


def sae_pass(runner, layer, discovery, worlds, baseline, out):
    from huggingface_hub import hf_hub_download

    from mindscopex_analysis.qwen_scope import QwenScopeSAE
    from mindscopex_analysis.qwen_scope_official import encode_qwen_scope_official_topk

    torch = runner.torch
    path = hf_hub_download(SAE_REPO, filename=f"layer{layer}.sae.pt", revision=SAE_REVISION)
    state = torch.load(path, map_location="cpu", weights_only=True)
    sae = QwenScopeSAE(
        SAE_REPO, layer, state["W_enc"], state["W_dec"], state["b_enc"], state["b_dec"], top_k=100
    ).to(dtype=torch.float32)
    ordered = [(w, role, mode) for w in discovery for role in ROLES[:2] for mode in ("off", "on")]
    residual = torch.stack(
        [
            runner.capture(baseline[key(w, role, mode)]["prompt_ids"], [layer])[layer]
            for w, role, mode in ordered
        ]
    )
    values, ids = encode_qwen_scope_official_topk(residual, sae)
    z = torch.zeros((len(residual), sae.d_sae), dtype=values.dtype).scatter_(1, ids, values)
    h = residual.reshape(len(discovery), 4, -1)
    z = z.reshape(len(discovery), 4, -1)
    # Remove the average mode effect also present in each situation's control text.
    contrast = z[:, 3] - z[:, 2] - (z[:, 1] - z[:, 0])
    mean = contrast.mean(0)
    active = torch.count_nonzero(contrast, dim=0) >= 2
    feature_ids = torch.argsort(mean.abs().masked_fill(~active, -1), descending=True, stable=True)
    feature_ids = feature_ids[(active & (mean != 0))[feature_ids]][:8]
    if not len(feature_ids):
        save(out / "sae_summary.json", {"status": "no_shared_feature_difference", "layer": layer})
        return
    decoder = sae.W_dec
    if decoder.shape == (sae.d_sae, sae.d_model):
        decoder = decoder.T
    if decoder.shape != (sae.d_model, sae.d_sae):
        raise RuntimeError("Unexpected SAE decoder shape")
    remainders = h - (z @ decoder.T + sae.b_dec)
    variance = float((residual - residual.mean(0)).square().sum())
    reconstruction_fvu = float(remainders.square().sum()) / variance if variance else None
    selected = decoder[:, feature_ids].float() @ mean[feature_ids]
    norm = float(selected.norm())
    if not math.isfinite(norm) or not norm:
        raise RuntimeError("Invalid feature steering norm")
    dense = h[:, 3] - h[:, 2] - (h[:, 1] - h[:, 0])
    c_minus_t = (h[:, 0] - h[:, 2]).mean(0)
    vectors = {
        "sae_fixed": selected,
        "reverse_sae": -selected,
        "identity": torch.zeros_like(selected),
        "dense_mode_matched": matching_norm(dense.mean(0), norm),
        "dense_C_minus_T_matched": matching_norm(c_minus_t, norm),
    }
    for seed in (17, 29, 43):
        random_ids = torch.randperm(sae.d_sae, generator=torch.Generator().manual_seed(seed))
        random_ids = random_ids[~torch.isin(random_ids, feature_ids)][: len(feature_ids)]
        vectors[f"random_sae_{seed}"] = matching_norm(
            decoder[:, random_ids].float() @ mean[feature_ids], norm
        )
    # Recovery and fixed vectors are frozen before any assessment generation.
    policy = {
        "layer": layer,
        "site": "off_prompt_end_once",
        "ids": feature_ids.tolist(),
        "coefficients": mean[feature_ids].tolist(),
        "sae_sha256": sha(path),
        "discovery": [w["world_id"] for w in discovery],
        "norm": norm,
        "conditions": list(vectors),
        "reconstruction_fvu_discovery_pre_run": reconstruction_fvu,
    }
    policy_path = out / "sae_policy.json"
    if policy_path.exists() and read(policy_path) != policy:
        raise RuntimeError("Previously frozen SAE policy differs")
    save(policy_path, policy)
    same_case = Journal(out / "sae_same_case.jsonl")
    for i, w in enumerate(discovery):
        dz = z[i, 3] - z[i, 2]
        directions = {
            "on_all_features": decoder @ dz,
            "on_selected_features": decoder[:, feature_ids] @ dz[feature_ids],
            "on_reconstruction_error": remainders[i, 3] - remainders[i, 2],
        }
        for name, direction in directions.items():
            same_case.run(
                f"{w['world_id']}/{name}",
                lambda: {
                    "world_id": w["world_id"],
                    "condition": name,
                    **runner.patch(w["roles"]["trap"], layer, direction)[0],
                },
            )
    discovery_answers = {gold_key(w["roles"]["trap"]) for w in discovery}
    discovery_contexts = {w["context_group"] for w in discovery}
    journal = Journal(out / "sae_transfer.jsonl")
    for w in worlds:
        if w["split"] == "train":
            continue
        for role in ROLES:
            case = w["roles"][role]
            for name, vector in vectors.items():

                def run_patch():
                    result, edited_state = runner.patch(case, layer, vector)
                    if (
                        name == "identity"
                        and result["final_ids"] != case["reference_off"]["generated_ids"]
                    ):
                        raise RuntimeError(
                            f"Identity changed original OFF token IDs: {case['case_id']}"
                        )
                    z_after, ids_after = (
                        encode_qwen_scope_official_topk(edited_state, sae)
                        if name == "sae_fixed"
                        else (None, None)
                    )
                    return {
                        "world_id": w["world_id"],
                        "split": w["split"],
                        "role": role,
                        "condition": name,
                        "old_outcome": case["reference_off"]["grade"]["outcome"],
                        "native_on_recovery": qualifies(w, baseline),
                        "new_gold": gold_key(case) not in discovery_answers,
                        "new_context": w["context_group"] not in discovery_contexts,
                        "post_edit_selected_coefficients": (
                            {
                                str(i): float(z_after[ids_after == i].sum())
                                for i in feature_ids.tolist()
                            }
                            if z_after is not None
                            else None
                        ),
                        **result,
                    }

                journal.run(f"{w['world_id']}/{role}/{name}", run_patch)
    save(
        out / "sae_summary.json",
        {
            "status": "complete",
            "generations": len(journal.rows),
            "same_case_generations": len(same_case.rows),
            "final_only_correct": dict(
                Counter(
                    f"{r['split']}/{r['condition']}/{r['role']}"
                    for r in journal.rows.values()
                    if r["outcome"] == "correct" and r["final_only"]
                )
            ),
            "transitions": dict(
                Counter(
                    f"{r['split']}/{r['condition']}/{r['role']}/{r['old_outcome']}/{r['outcome']}"
                    for r in journal.rows.values()
                )
            ),
        },
    )


def gold_key(case):
    spec = case["answer_spec"]
    return spec["kind"], normalize(canonical(spec, "gold"), spec["kind"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--through", choices=("behavior", "raw", "sae"), default="sae")
    args = p.parse_args()
    if sha(args.cohort) != COHORT_SHA:
        raise RuntimeError("Unexpected frozen cohort bytes")
    cohort = read(args.cohort)
    worlds = cohort["worlds"]
    args.out.mkdir(parents=True, exist_ok=True)
    config = {
        "cohort_sha256": COHORT_SHA,
        "worker_sha256": sha(Path(__file__)),
        "reasoning_cap": REASONING_CAP,
        "final_cap": FINAL_CAP,
        "layers": list(SCREEN_LAYERS),
        "sites": list(SITES),
        "sae_revision": SAE_REVISION,
    }
    job = args.out / "job.json"
    if job.exists() and read(job) != config:
        raise RuntimeError("Run directory belongs to a different experiment")
    save(job, config)
    runner = Runner(cohort, args.out)
    baseline = behavior(runner, worlds, args.out)
    if args.through == "behavior":
        return
    discovery = choose_discovery(worlds, baseline)
    groups = {(w["family"], w["context_group"]) for w in discovery}
    if len(groups) < 2:
        save(args.out / "raw_summary.json", {"status": "insufficient_recovered_training_contexts"})
        return
    layer = raw_screen(runner, discovery, baseline, args.out)
    if args.through == "sae" and layer is not None:
        sae_pass(runner, layer, discovery, worlds, baseline, args.out)
    elif args.through == "sae":
        save(args.out / "sae_summary.json", {"status": "no_early_residual_site_passed"})


if __name__ == "__main__":
    main()
