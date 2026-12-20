"""Stream every pinned official SAE; save exact sparse anchors and token panels."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import shutil
import time
from pathlib import Path


def file_sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def stable_positive_topk(rectified, k):
    """Exact value TopK: positive ties use feature ID; zero fillers become ID=-1."""
    import torch

    if not 0 < k < rectified.shape[1]:
        raise ValueError("TopK must be below dictionary width")
    values, indices = torch.topk(rectified, k + 1, dim=-1, sorted=True)
    boundary = values[:, k - 1]
    ties = (boundary > 0) & (boundary == values[:, k])
    selected = indices[:, :k].clone()
    for row in ties.nonzero().flatten().tolist():
        threshold = boundary[row]
        above = (rectified[row] > threshold).nonzero().flatten()
        equal = (rectified[row] == threshold).nonzero().flatten()
        selected[row] = torch.cat((above, equal[: k - len(above)]))
    by_id = torch.argsort(selected, dim=-1, stable=True)
    selected = selected.gather(-1, by_id)
    chosen = rectified.gather(-1, selected)
    by_value = torch.argsort(chosen, dim=-1, descending=True, stable=True)
    selected = selected.gather(-1, by_value)
    chosen = chosen.gather(-1, by_value)
    selected = selected.where(chosen > 0, torch.full_like(selected, -1))
    return chosen, selected


def encode(hidden_u16, weights, k, batch_size, check_reference=False):
    import numpy as np
    import torch

    indices, values, errors, energies, cosines, contributions = [], [], [], [], [], []
    hidden_sum = None
    for start in range(0, len(hidden_u16), batch_size):
        raw = np.array(hidden_u16[start : start + batch_size], copy=True)
        hidden = torch.from_numpy(raw).view(torch.bfloat16).to("cuda:0", dtype=torch.float32)
        with torch.inference_mode(), torch.autocast(device_type="cuda", enabled=False):
            rectified = torch.relu(hidden @ weights["W_enc"].T + weights["b_enc"])
            coefficient, feature = stable_positive_topk(rectified, k)
            if check_reference and start == 0:
                reference = torch.argsort(rectified[:8], descending=True, stable=True)[:, :k]
                reference_value = rectified[:8].gather(-1, reference)
                reference = reference.where(reference_value > 0, torch.full_like(reference, -1))
                if not torch.equal(reference, feature[:8]) or not torch.equal(
                    reference_value, coefficient[:8]
                ):
                    raise ValueError(
                        "Fast TopK differs from stable full official-formula reference"
                    )
            decoder = weights["W_dec"].T[feature.clamp_min(0)]
            reconstruction = (coefficient[..., None] * decoder).sum(1) + weights["b_dec"]
            error = (hidden - reconstruction).square().sum(-1)
            energy = hidden.square().sum(-1)
            cosine = torch.nn.functional.cosine_similarity(hidden, reconstruction, dim=-1)
            weighted = coefficient * decoder.norm(dim=-1) / energy.sqrt().clamp_min(1e-12)[:, None]
        if not all(bool(torch.isfinite(x).all()) for x in (hidden, coefficient, error, cosine)):
            raise ValueError("Nonfinite residual/SAE result")
        indices.append(feature.cpu().numpy().astype("int32"))
        values.append(coefficient.cpu().numpy())
        errors.append(error.cpu().numpy())
        energies.append(energy.cpu().numpy())
        cosines.append(cosine.cpu().numpy())
        contributions.append(weighted.cpu().numpy())
        current_sum = hidden.double().sum(0).cpu().numpy()
        hidden_sum = current_sum if hidden_sum is None else hidden_sum + current_sum
        del hidden, rectified, coefficient, feature, decoder, reconstruction
    return {
        "indices": np.concatenate(indices),
        "values": np.concatenate(values),
        "contribution_norm_over_hidden": np.concatenate(contributions),
        "reconstruction_error_sq": np.concatenate(errors),
        "hidden_energy_sq": np.concatenate(energies),
        "cosine": np.concatenate(cosines),
    }


def download_checkpoint(root, repository, entry):
    from huggingface_hub import hf_hub_download

    identity = f"{repository['model_key']}_k{repository['top_k']}_L{entry['layer']:02d}"
    directory = root / "sae_downloads" / identity
    directory.mkdir(parents=True)
    path = Path(
        hf_hub_download(
            repository["repo_id"],
            entry["filename"],
            revision=repository["revision"],
            local_dir=directory,
        )
    )
    if path.stat().st_size != entry["bytes"] or file_sha(path) != entry["sha256"]:
        raise ValueError("Official SAE checkpoint bytes differ")
    return identity, directory, path


def panel_tokens(root, key, metadata):
    from transformers import AutoTokenizer

    proof = json.loads((root / f"snapshot_{key}.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(proof["snapshot_path"], local_files_only=True)
    rows = {
        r["case_id"]: r
        for r in map(json.loads, (root / "runs" / key / "behavior.jsonl").read_text().splitlines())
    }
    output = []
    for case in metadata["cases"]:
        if not case["token_panel"]:
            continue
        row = rows[case["case_id"]]
        prompt = row["prompt"]
        ids = prompt["input_ids"] + row["generated_ids"]
        tokens = []
        for index, token in enumerate(ids):
            a, b = prompt["offsets"][index] if index < len(prompt["input_ids"]) else (0, 0)
            if index >= len(prompt["input_ids"]):
                region = "generated"
            elif b > case["query_char_span"][0] and a < case["query_char_span"][1] and b > a:
                region = "query"
            elif b > case["user_char_span"][0] and a < case["user_char_span"][1] and b > a:
                region = "facts"
            else:
                region = "scaffold"
            text = prompt["text"][a:b] if b > a else tokenizer.convert_ids_to_tokens(token)
            tokens.append(
                {
                    "position": index,
                    "id": token,
                    "text": text,
                    "region": region,
                    "prompt_char_offset": [a, b],
                }
            )
        output.append(
            {
                "case_id": case["case_id"],
                "family": case["family"],
                "condition": case["condition"],
                "panel_offset": case["panel_offset"],
                "tokens": tokens,
            }
        )
    target = root / "runs" / key / "panel_tokens.json"
    atomic_json(target, {"model_key": key, "cases": output})
    return target


def process_checkpoint(root, repository, entry, loaded, metadata, state, plan):
    import numpy as np
    import torch

    identity, _directory, path = loaded
    saved = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
    width, hidden = repository["d_sae"], repository["d_model"]
    shapes = {
        "W_enc": (width, hidden),
        "W_dec": (hidden, width),
        "b_enc": (width,),
        "b_dec": (hidden,),
    }
    weights = {}
    for name, shape in shapes.items():
        tensor = saved[name]
        if tensor.dtype != torch.float32 or tuple(tensor.shape) != shape:
            raise ValueError("Official FP32 SAE tensor orientation/dimensions differ")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError("Nonfinite SAE parameter")
        weights[name] = tensor.to("cuda:0")
    if any(
        any(part in name.lower() for part in ("norm", "scale", "mean"))
        for name in set(saved) - set(shapes)
    ):
        raise ValueError("Unrecognized normalization metadata")
    k = repository["top_k"]
    anchor = encode(state["anchors"].reshape(-1, hidden), weights, k, plan["batch_size"], True)
    panel = encode(state["panel"], weights, k, plan["batch_size"], True)
    target = root / "sae" / repository["model_key"] / f"k{k}" / f"layer{entry['layer']:02d}"
    target.mkdir(parents=True)
    for name in ("indices", "values", "contribution_norm_over_hidden"):
        anchor[name] = anchor[name].reshape(1440, 3, k)
    for name in ("reconstruction_error_sq", "hidden_energy_sq", "cosine"):
        anchor[name] = anchor[name].reshape(1440, 3)
    np.savez_compressed(target / "anchors.npz", **anchor)
    np.savez_compressed(target / "panel.npz", **panel)
    discovery = np.array([r["analysis_split"] == "feature_discovery" for r in metadata["cases"]])
    h = torch.from_numpy(np.array(state["anchors"][discovery, 0], copy=True)).view(torch.bfloat16)
    h = h.float().double()
    centered = float(h.square().sum() - h.sum(0).square().sum() / len(h))
    error = float(anchor["reconstruction_error_sq"][discovery, 0].astype("float64").sum())
    fvu = error / centered if centered > 0 else None
    cosine = float(anchor["cosine"][discovery, 0].mean())
    receipt = {
        "checkpoint_id": identity,
        "model_key": repository["model_key"],
        "repo_id": repository["repo_id"],
        "revision": repository["revision"],
        "layer": entry["layer"],
        "top_k": k,
        "d_model": hidden,
        "d_sae": width,
        "checkpoint_sha256": entry["sha256"],
        "checkpoint_bytes": entry["bytes"],
        "sae_training_target_repo": repository["sae_training_target_repo"],
        "target_repo_matches": repository["target_repo_matches"],
        "training_weight_revision_published": False,
        "n_cases": 1440,
        "anchors_per_case": 3,
        "n_panel_tokens": len(state["panel"]),
        "encoder": "FP32 TopK(ReLU(h @ W_enc.T+b_enc)); no decoder-bias centering",
        "tie_rule": "ascending_feature_ID_for_positive_ties; zero_fillers_ID=-1",
        "reference_full_stable_sort_checked": True,
        "discovery_prompt_end_centered_FVU": fvu,
        "discovery_prompt_end_mean_cosine": cosine,
        "fit_qualified": fvu is not None and fvu <= 1 and cosine >= 0.5,
        "fit_is_diagnostic_not_training_weight_revision_proof": True,
    }
    atomic_json(target / "receipt.json", receipt)
    artifacts = {
        p.relative_to(root).as_posix(): {"sha256": file_sha(p), "bytes": p.stat().st_size}
        for p in (target / "anchors.npz", target / "panel.npz", target / "receipt.json")
    }
    del weights, saved
    torch.cuda.empty_cache()
    return {
        "checkpoint_id": identity,
        "model_key": repository["model_key"],
        "layer": entry["layer"],
        "k": k,
        "artifacts": artifacts,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root.resolve()
    plan = json.loads((root / "phase2/plan.json").read_text())
    if file_sha(__file__) != plan["worker_sha256"]:
        raise ValueError("Frozen SAE worker changed")
    catalog_path = root / "phase2/official_sae_catalog_all_models.json"
    if file_sha(catalog_path) != plan["catalog_sha256"]:
        raise ValueError("Frozen official catalog changed")
    catalog = json.loads(catalog_path.read_text())
    import numpy as np
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(4)
    jobs = []
    metadata = {}
    initial_artifacts = {}
    for key in plan["model_order"]:
        metadata[key] = json.loads((root / "runs" / key / "capture_metadata.json").read_text())
        token_path = panel_tokens(root, key, metadata[key])
        initial_artifacts[token_path.relative_to(root).as_posix()] = {
            "sha256": file_sha(token_path),
            "bytes": token_path.stat().st_size,
        }
        repositories = [r for r in catalog["repositories"] if r["model_key"] == key]
        for layer in range(plan["models"][key]["num_hidden_layers"]):
            for repository in sorted(repositories, key=lambda r: r["top_k"]):
                entry = next(e for e in repository["entries"] if e["layer"] == layer)
                jobs.append((repository, entry))
    if len(jobs) != 320:
        raise ValueError("Every official variant at every layer required")
    completed = []
    previous_key = None
    state = None
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(download_checkpoint, root, *jobs[0])
        for index, (repository, entry) in enumerate(jobs):
            loaded = future.result()
            if index + 1 < len(jobs):
                future = pool.submit(download_checkpoint, root, *jobs[index + 1])
            key = repository["model_key"]
            if previous_key != (key, entry["layer"]):
                record = next(r for r in metadata[key]["layers"] if r["layer"] == entry["layer"])
                path = root / "runs" / key / record["path"]
                if file_sha(path) != record["sha256"]:
                    raise ValueError("Frozen raw residual layer changed")
                with np.load(path) as archive:
                    state = {name: archive[name] for name in ("anchors", "panel")}
                previous_key = key, entry["layer"]
            atomic_json(
                root / "sae_progress.json",
                {
                    "status": "encoding",
                    "checkpoint_id": loaded[0],
                    "completed": len(completed),
                    "expected": 320,
                    "updated_unix": time.time(),
                },
            )
            result = process_checkpoint(root, repository, entry, loaded, metadata[key], state, plan)
            if index == 0:
                result["artifacts"].update(initial_artifacts)
            completed.append(result)
            atomic_json(
                root / "sae_completed.json",
                {
                    "checkpoints": completed,
                    "initial_artifacts": initial_artifacts,
                    "expected_checkpoints": 320,
                },
            )
            download_dir = loaded[1].resolve()
            if not download_dir.is_relative_to((root / "sae_downloads").resolve()):
                raise ValueError("Refuse cleanup outside owned SAE downloads")
            shutil.rmtree(download_dir)
    atomic_json(
        root / "sae_stage_completion.json",
        {
            "status": "complete",
            "checkpoints": 320,
            "models": plan["model_order"],
            "sae_completed_sha256": file_sha(root / "sae_completed.json"),
        },
    )
    atomic_json(
        root / "sae_progress.json", {"status": "complete", "completed": 320, "expected": 320}
    )


if __name__ == "__main__":
    main()
