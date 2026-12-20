"""Render the self-contained Python bootstrap sent to a Colab VM."""

from __future__ import annotations

import json
from typing import Any

QWEN35_TRANSFORMERS_REVISION = "b70d02fc724d04c916832ca4ead03ff05e8fb1ee"
JLENS_REVISION = "581d398613e5602a5af361e1c34d3a92ea82ba8e"


def render_bootstrap(payload: dict[str, Any]) -> str:
    serialized = json.dumps(payload, ensure_ascii=False, indent=2)
    return f'''\
from __future__ import annotations

import json
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

PAYLOAD = json.loads(r"""{serialized}""")
QWEN35_TRANSFORMERS_REVISION = "{QWEN35_TRANSFORMERS_REVISION}"
JLENS_REVISION = "{JLENS_REVISION}"


def run(cmd, *, cwd=None):
    print("+ " + " ".join(str(part) for part in cmd), flush=True)
    subprocess.check_call([str(part) for part in cmd], cwd=str(cwd) if cwd else None)


def run_capturing(cmd, log_path):
    """Run a command, teeing stdout+stderr live to our stdout and to log_path."""
    print("+ " + " ".join(str(part) for part in cmd), flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            [str(part) for part in cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
        proc.wait()
    return proc.returncode


def prepare_source():
    repo_dir = Path(PAYLOAD["remote_repo_dir"])
    source = PAYLOAD.get("source", "archive")
    if source == "archive":
        archive = Path(PAYLOAD["remote_source_archive"])
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
        repo_dir.mkdir(parents=True, exist_ok=True)
        shutil.unpack_archive(str(archive), str(repo_dir))
        return repo_dir

    if source == "git":
        repo_url = PAYLOAD["repo_url"]
        repo_ref = PAYLOAD.get("repo_ref", "main")
        if (repo_dir / ".git").exists():
            run(["git", "-C", repo_dir, "fetch", "--all", "--tags"])
        else:
            if repo_dir.exists():
                shutil.rmtree(repo_dir)
            run(["git", "clone", repo_url, repo_dir])
        run(["git", "-C", repo_dir, "checkout", repo_ref])
        return repo_dir

    raise ValueError(f"Unknown source mode: {{source!r}}")


def ensure_dependencies(repo_dir):
    probe = subprocess.run(
        [sys.executable, "-c", "from transformers import AutoModelForMultimodalLM"],
        capture_output=True,
    )
    if probe.returncode != 0:
        run([
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "transformers @ "
            f"git+https://github.com/huggingface/transformers.git@{{QWEN35_TRANSFORMERS_REVISION}}",
            "torchvision",
            "pillow",
        ])
    run([sys.executable, "-m", "pip", "install", "-q", "-e", "."], cwd=repo_dir)
    if PAYLOAD.get("job") in (
        "jacobian_lens_crt", "jlens_taxonomy_transfer", "jlens_direct_steering",
        "jlens_dataset_sweep", "jlens_token_map",
    ):
        # Keep the model-compatible Transformers revision installed above.
        # jlens itself is pinned to Anthropic's public reference release.
        run([
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--no-deps",
            "git+https://github.com/anthropics/jacobian-lens.git@" + JLENS_REVISION,
        ])


def main():
    repo_dir = prepare_source()
    os.environ["MINDSCOPEX_ROOT"] = str(repo_dir.resolve())
    os.chdir(repo_dir)
    ensure_dependencies(repo_dir)
    job_path = repo_dir / PAYLOAD["job_path"]
    output_root = Path(PAYLOAD["remote_output_root"])
    run_dir = output_root / PAYLOAD["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    job_log = run_dir / "job.log"
    returncode = run_capturing(
        [
            sys.executable,
            job_path,
            "--config",
            PAYLOAD["remote_config_path"],
            "--output-root",
            output_root,
        ],
        job_log,
    )

    def artifact_sha256(path):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1048576), b""):
                digest.update(block)
        return digest.hexdigest()

    # Record exact paths, lengths and digests before archiving. This contains
    # artifact metadata only, never environment variables or credentials.
    artifact_manifest = {{
        "schema_version": 1, "run_name": PAYLOAD["run_name"], "job": PAYLOAD["job"],
        "job_returncode": returncode, "remote_run_dir": str(run_dir.resolve()),
        "files": [
            {{"name": path.relative_to(run_dir).as_posix(), "size": path.stat().st_size,
              "sha256": artifact_sha256(path)}}
            for path in sorted(run_dir.rglob("*"))
            if path.is_file() and not path.is_symlink() and path.name != "artifact_manifest.json"
        ],
    }}
    manifest_path = run_dir / "artifact_manifest.json"
    manifest_path.write_text(json.dumps(artifact_manifest, indent=2), encoding="utf-8")
    print(
        f"REMOTE_ARTIFACT_MANIFEST={{manifest_path}} files={{len(artifact_manifest['files'])}}",
        flush=True,
    )

    # Always archive whatever exists (incl. job.log) so partial artifacts and the
    # captured stdout/stderr survive even when the job crashed or OOM-ed.
    archive_base = output_root / PAYLOAD["run_name"]
    if archive_base.with_suffix(".zip").exists():
        archive_base.with_suffix(".zip").unlink()
    archive_path = Path(shutil.make_archive(str(archive_base), "zip", str(run_dir)))
    fallback_path = Path("/content") / f"{{PAYLOAD['run_name']}}_artifacts.zip"
    shutil.copy2(archive_path, fallback_path)
    archive_digest = artifact_sha256(archive_path)
    if artifact_sha256(fallback_path) != archive_digest:
        raise RuntimeError("artifact fallback copy checksum mismatch")
    print(
        f"REMOTE_ARTIFACT_ZIP={{archive_path}} "
        f"size={{archive_path.stat().st_size}} sha256={{archive_digest}}",
        flush=True,
    )
    print(
        f"REMOTE_ARTIFACT_FALLBACK={{fallback_path}} "
        f"size={{fallback_path.stat().st_size}} sha256={{archive_digest}}",
        flush=True,
    )
    if returncode != 0:
        print(f"JOB_FAILED returncode={{returncode}}", flush=True)
        sys.exit(returncode)


main()
'''
