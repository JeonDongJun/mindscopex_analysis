import copy
import json
import shutil
from pathlib import Path

import pytest

from scripts import render_targeted_j_guided_dose_landing_20261007 as renderer


@pytest.fixture(scope="module")
def actual():
    return renderer.verify_inputs()


@pytest.fixture
def copied_evidence(tmp_path):
    root = renderer.ROOT
    run = root / renderer.RUN
    # Keep the existing long frozen export basename below Windows MAX_PATH.
    fixture_root = tmp_path.parent / renderer.digest(tmp_path.name.encode())[:8]
    fixture_root.mkdir()
    target = fixture_root / renderer.RUN
    shutil.copytree(run / "artifacts", target / "artifacts")
    for name in ("artifacts.zip", "source.zip", "analysis.json", "collection_receipt.json",
                 "config.toml"):
        shutil.copy2(run / name, target / name)
    output = fixture_root / "results/analysis/presentation/x"
    output.mkdir(parents=True)
    for name in renderer.SPEC["export_sha256"]:
        (output / name).write_bytes((root / renderer.OUTPUT / name).read_bytes())
    proof = json.loads((target / "analysis.json").read_bytes())
    for name in proof["sealed_receipt"]["source_code_sha256"]:
        path = fixture_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / name, path)
    return fixture_root, target, output


def verify_fixture(root, output):
    return renderer.verify_inputs(root=root, output=output.relative_to(root))


def test_actual_pinned_export_and_every_FULL_member_verified_without_torch(actual):
    data, proof = actual
    assert data["counts"]["actual_native_generations"] == 44
    assert proof["all_FULL_members_verified"] > 10
    assert proof["current_frozen_scientific_files_verified"] > 20
    assert proof["SAE_reload_calls"] == proof["model_generation_calls"] == 0


def test_readonly_verification_and_render_do_not_mutate_any_evidence(copied_evidence):
    root, _, output = copied_evidence
    before = {p.relative_to(root): renderer.digest(p.read_bytes())
              for p in root.rglob("*") if p.is_file()}
    data, proof = verify_fixture(root, output)
    document, readme = renderer.landing(data, proof)
    assert "选择" not in document
    assert "선택 강도 없음" in document and "전이 작업 0개" in document
    assert "44개 조건" in document and "8개 조건은 별도 참조" in document
    assert "한 발견용(DISC)" in document
    assert "전체 성능 개선" in readme
    assert list(output.glob("report.html")) == []
    after = {p.relative_to(root): renderer.digest(p.read_bytes())
             for p in root.rglob("*") if p.is_file()}
    assert before == after


@pytest.mark.parametrize("file", ["export", "analysis", "source_zip", "artifact_member"])
def test_modified_evidence_refused(copied_evidence, file):
    root, run, output = copied_evidence
    paths = {
        "export": output / (renderer.PREFIX + "_conditions.tsv"),
        "analysis": run / "analysis.json",
        "source_zip": run / "source.zip",
        "artifact_member": run / "artifacts/summary.json",
    }
    path = paths[file]
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        verify_fixture(root, output)


def test_current_scientific_code_drift_refused(copied_evidence):
    root, run, output = copied_evidence
    proof = json.loads((run / "analysis.json").read_bytes())
    name = next(iter(proof["sealed_receipt"]["source_code_sha256"]))
    path = root / name
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Current_frozen"):
        verify_fixture(root, output)


def test_float_archive_bytes_is_not_an_integer_receipt(copied_evidence):
    root, run, output = copied_evidence
    path = run / "collection_receipt.json"
    receipt = json.loads(path.read_bytes())
    receipt["archive_bytes"] = float(receipt["archive_bytes"])
    path.write_text(json.dumps(receipt), encoding="utf8")
    with pytest.raises(ValueError, match="Exact_FULL_archive"):
        verify_fixture(root, output)


@pytest.mark.parametrize("mutation", [
    "extra_question", "calls_float", "reference_call", "reference_alpha", "selected",
    "fit_CF", "wrong_actual_answer", "duplicate_strength", "missing_pair",
])
def test_counts_and_actual_answers_never_become_a_success(actual, mutation):
    source, _ = actual
    data = copy.deepcopy(source)
    analysis = {"n_generated_conditions": 44, "n_reference_conditions": 8}
    if mutation == "extra_question":
        data["counts"]["unique_inputs"] = 44
    elif mutation == "calls_float":
        data["condition_rows"][0]["generation_calls"] = 1.0
    elif mutation == "reference_call":
        data["reference_rows"][0]["generation_calls_in_this_dose_experiment"] = 1
    elif mutation == "reference_alpha":
        data["reference_rows"][0]["alpha"] = 1.5
    elif mutation == "selected":
        data["fixed_grid_selection"]["selected_alpha"] = 2.0
    elif mutation == "fit_CF":
        data["fixed_grid_selection"]["CF_math_heldout_used"] = True
    elif mutation == "wrong_actual_answer":
        row = next(r for r in data["condition_rows"] if r["arm"].startswith("helpful15_"))
        row["observed_answer"] = "7"
    elif mutation == "duplicate_strength":
        row = next(r for r in data["condition_rows"] if r["alpha"] == .25
                   and r["arm"].startswith("helpful15_"))
        row["alpha"] = .5
    else:
        data["examples"].pop()
    with pytest.raises(ValueError):
        renderer.verify_presentation_rows(data, analysis)


def test_questions_are_verbatim_and_escaped(actual):
    data, proof = copy.deepcopy(actual)
    data["examples"][0]["question_verbatim"] = "<script>example</script>"
    document, _ = renderer.landing(data, proof)
    assert "&lt;script&gt;example&lt;/script&gt;" in document
    assert "<script>example</script>" not in document


def test_scoped_output_outside_presentation_refused(tmp_path):
    with pytest.raises(ValueError, match="Presentation_output"):
        renderer.verify_inputs(root=tmp_path, output="outside")


def test_module_has_only_standard_library_imports():
    import ast

    tree = ast.parse(Path(renderer.__file__).read_text(encoding="utf8"))
    names = {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    names |= {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)
              for a in n.names}
    assert names <= {"__future__", "argparse", "hashlib", "html", "json", "zipfile", "pathlib"}
