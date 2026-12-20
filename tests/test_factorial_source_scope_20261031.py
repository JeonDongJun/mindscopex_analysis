"""Only v3 drops every unrelated legacy asset; older archive scopes stay intact."""

import shutil
import zipfile
from pathlib import Path

import pytest

from experiments.runners import launch_colab
from experiments.runners.collect_artifacts import (
    FACTORIAL_SAE_MANIFESTS,
    factorial_required_assets,
    make_source_archive,
)

JOB = "lure_mechanism_factorial_v3_20261031"


def source_tree(tmp_path):
    paths = [
        "experiments/assets/jlens_followup_20261010/cohort.json",
        "experiments/assets/jlens_followup_20261010/bank.pt",
        "experiments/assets/jlens_followup_20261010/bank.json",
        "experiments/assets/model_manifest.json",
        "experiments/assets/jlens_followup_20261010/fixed_policy.json",
    ]
    for name in paths + [
        "experiments/assets/unrelated_old_large.pt",
        "experiments/assets/jlens_followup_20261010/other.json",
        "experiments/jobs/worker.py",
        "src/package/helper.py",
    ]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"CPU fixture")
    return paths


def test_factorial_allowlist_excludes_old_assets_but_keeps_code_and_model_manifest(tmp_path):
    required = source_tree(tmp_path)
    output = tmp_path / "results/source.zip"
    make_source_archive(
        tmp_path,
        output,
        scoped_asset_directory="experiments/assets",
        required_scoped_assets=required,
        asset_scope_job=JOB,
    )
    with zipfile.ZipFile(output) as zipped:
        assert zipped.testzip() is None
        assert set(zipped.namelist()) == set(required) | {
            "experiments/jobs/worker.py",
            "src/package/helper.py",
        }


@pytest.mark.parametrize("job", [None, "lure_mechanism_search_v2_20261024", "other"])
def test_other_jobs_cannot_expand_the_old_scope_permission(tmp_path, job):
    required = source_tree(tmp_path)
    with pytest.raises(ValueError):
        make_source_archive(
            tmp_path,
            tmp_path / "results/source.zip",
            scoped_asset_directory="experiments/assets",
            required_scoped_assets=required,
            asset_scope_job=job,
        )


def test_old_followup_scope_keeps_its_previous_outside_asset_behavior(tmp_path):
    required = source_tree(tmp_path)
    output = tmp_path / "results/source.zip"
    make_source_archive(
        tmp_path,
        output,
        scoped_asset_directory="experiments/assets/jlens_followup_20261010",
        required_scoped_assets=required[:3],
    )
    with zipfile.ZipFile(output) as zipped:
        assert "experiments/assets/unrelated_old_large.pt" in zipped.namelist()
        assert "experiments/assets/jlens_followup_20261010/other.json" not in zipped.namelist()


@pytest.mark.parametrize(
    "bad", ["../outside.json", "experiments/other.json", "experiments/assets/missing.json"]
)
def test_required_paths_still_must_exist_inside_exact_assets(tmp_path, bad):
    source_tree(tmp_path)
    with pytest.raises(ValueError):
        make_source_archive(
            tmp_path,
            tmp_path / "results/source.zip",
            scoped_asset_directory="experiments/assets",
            required_scoped_assets=[bad],
            asset_scope_job=JOB,
        )


def test_actual_launcher_v3_branch_uses_all_and_only_required_asset_keys(tmp_path, monkeypatch):
    paths = source_tree(tmp_path)
    implicit = "experiments/assets/multisize_sae_manifest_20261008.json"
    shutil.copyfile(Path(__file__).resolve().parents[1] / implicit, tmp_path / implicit)
    config = tmp_path / "job.toml"
    names = (
        "dataset_path",
        "bank_path",
        "bank_manifest_path",
        "model_manifest_path",
        "fixed_policy_path",
    )
    config.write_text(
        '[run]\nname="CPU_thinpack_fixture"\njob="'
        + JOB
        + '"\n[model]\nid="Qwen/Qwen3.5-2B"\n[probe]\n'
        + "\n".join(f'{key}="{path}"' for key, path in zip(names, paths))
        + '\n[remote]\nsource="archive"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(launch_colab, "timestamp", lambda: "CPU")
    monkeypatch.setattr(launch_colab, "git_value", lambda *args: "")
    output = launch_colab.launch_one(
        config,
        root=tmp_path,
        session="CPU_no_remote",
        keep_session=True,
        default_gpu=None,
        default_tpu=None,
        exec_timeout=1,
        allocation_attempts=1,
        allocation_retry_delay=0,
        dry_run=True,
    )
    with zipfile.ZipFile(output / "source.zip") as zipped:
        assets = {
            name for name in zipped.namelist() if Path(name).is_relative_to("experiments/assets")
        }
        assert assets == set(paths) | {implicit}
        assert zipped.testzip() is None


@pytest.mark.parametrize(
    "size,layers",
    [
        ("2B", [17, 20, 23]),
        ("9B", [23, 27, 31]),
        ("27B", [47, 55, 63]),
        ("35B-A3B", [29, 34, 39]),
    ],
)
def test_packed_implicit_manifest_runs_actual_positive_SAE_loader_boundary(
    tmp_path, monkeypatch, size, layers
):
    """Real manifest resolver/worker loader, substituting only HF/CUDA boundaries."""
    import hashlib

    import huggingface_hub
    import torch

    from experiments.jobs import lure_mechanism_factorial_v3_20261031 as worker

    root = Path(__file__).resolve().parents[1]
    model = "Qwen/Qwen3.5-" + size
    relative, expected = FACTORIAL_SAE_MANIFESTS.get(model, FACTORIAL_SAE_MANIFESTS["default"])
    target = tmp_path / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / relative, target)
    assert hashlib.sha256(target.read_bytes()).hexdigest() == expected
    monkeypatch.setattr(worker.science, "ROOT", tmp_path)
    actual_entry = worker.science.sae_checkpoint_entry
    downloaded, transferred, checked = [], [], []
    checkpoint = tmp_path / "CPU_only_fake_checkpoint.pt"
    checkpoint.write_bytes(b"CPU_only_boundary_fixture_not_real_SAE_weights")

    class FakeTensor:
        def to(self, device):
            transferred.append(device)
            assert device == "cuda"
            return torch.eye(2)

    def entry(model_id, layer):
        original = actual_entry(model_id, layer)
        assert original["file_bytes"] > 0 and len(original["lfs_sha256"]) == 64
        checked.append(layer)
        return {
            **original,
            "file_bytes": checkpoint.stat().st_size,
            "lfs_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        }

    def download(repo, filename, *, revision):
        downloaded.append((repo, filename, revision))
        return str(checkpoint)

    monkeypatch.setattr(worker.science, "sae_checkpoint_entry", entry)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(
        torch,
        "load",
        lambda *args, **kwargs: {
            name: FakeTensor() for name in ("W_enc", "W_dec", "b_enc", "b_dec")
        },
    )
    job = worker.MechanismSearch.__new__(worker.MechanismSearch)
    job.model_id = model
    for layer in layers:
        sae, receipt = job.load_sae(layer)
        assert sae.layer == receipt["layer"] == layer
    assert checked == layers and len(downloaded) == 3 and transferred == ["cuda"] * 12


def test_missing_implicit_manifest_fails_locally_before_packaging_or_GPU(tmp_path):
    paths = source_tree(tmp_path)
    config = {
        "run": {"job": JOB},
        "model": {"id": "Qwen/Qwen3.5-2B"},
        "probe": dict(
            zip(
                (
                    "dataset_path",
                    "bank_path",
                    "bank_manifest_path",
                    "model_manifest_path",
                    "fixed_policy_path",
                ),
                paths,
            )
        ),
    }
    with pytest.raises(ValueError, match="Frozen_implicit_SAE_manifest_required"):
        factorial_required_assets(config, tmp_path)
