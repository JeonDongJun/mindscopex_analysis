"""Run the frozen TSP50 pilot on one owned Colab L4 session from WSL."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SESSION = "tsp50-thinking-20261122"
REMOTE = "/content/tsp50-thinking-20261122"
CLI = Path.home() / ".local/bin/colab"
DEFAULT_OUT = ROOT / "results/qwen9b_tsp_thinking_20261122"
BUNDLE = ROOT / "_workspace/qwen9b_tsp_thinking_20261122"
WORKER = "experiments/jobs/qwen9b_tsp_thinking_20261122.py"
COHORT = "experiments/assets/qwen9b_tsp_thinking_20261122/cohort.json"
FILES = (
    WORKER,
    COHORT,
    "experiments/jobs/cognitive_traps_budget_close_20261103.py",
    "experiments/jobs/ct_or_clear_v03_qwen_native_20261115.py",
    *(
        f"src/mindscopex_analysis/{name}.py"
        for name in ("__init__", "activations", "models", "qwen_scope", "qwen_scope_official")
    ),
)


def colab(*args, timeout=90, check=True):
    command = [str(CLI)]
    if os.environ.get("TSP50_COLAB_CLI_08") == "1":
        uvx = CLI.with_name("uvx")
        command = [str(uvx), "--offline", "--from", "google-colab-cli==0.8.0", "colab"]
    completed = subprocess.run(
        [*command, *args],
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if check and completed.returncode:
        raise RuntimeError(f"Colab {args[0]} failed (exit {completed.returncode})")
    return completed


def kernel(out, name, source):
    script = out / f"{name}.py"
    script.write_text(source, encoding="utf-8")
    result = colab(
        "exec", "--file", str(script), "--session", SESSION, "--timeout", "90", timeout=130
    )
    return result.stdout


def prepare_bundle():
    BUNDLE.mkdir(parents=True, exist_ok=True)
    archive = BUNDLE / "source.zip"
    manifest = {}
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipped:
        for name in FILES:
            content = (ROOT / name).read_bytes()
            entry = zipfile.ZipInfo(name)
            zipped.writestr(entry, content, compress_type=zipfile.ZIP_DEFLATED)
            manifest[name] = {"sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}
    receipt = {
        "destination": "owner's Google Colab L4 runtime",
        "files": manifest,
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
    }
    (BUNDLE / "upload_manifest.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    return receipt


def verified_bundle():
    archive = BUNDLE / "source.zip"
    receipt = json.loads((BUNDLE / "upload_manifest.json").read_text(encoding="utf-8"))
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    if sha != receipt["archive_sha256"] or set(receipt["files"]) != set(FILES):
        raise RuntimeError("Archive or file list changed after preparation")
    with zipfile.ZipFile(archive) as zipped:
        if sorted(zipped.namelist()) != sorted(FILES):
            raise RuntimeError("Unexpected entries in the prepared archive")
        for name in FILES:
            digest = receipt["files"][name]["sha256"]
            if any(
                hashlib.sha256(b).hexdigest() != digest
                for b in (zipped.read(name), (ROOT / name).read_bytes())
            ):
                raise RuntimeError(f"Prepared artifact differs from its source: {name}")
    return archive, sha


def launch(out, timeout, through, archive, sha):
    kernel(out, "remote_mkdir", f"from pathlib import Path\nPath({REMOTE!r}).mkdir(exist_ok=False)")
    colab("upload", str(archive), f"{REMOTE}/source.zip", "--session", SESSION)
    environment = {
        "PYTHONPATH": f"{REMOTE}/src",
        "HF_HOME": f"{REMOTE}/hf",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }
    launcher_body = """code = 0
for command in commands:
    code = subprocess.call(command)
    if code:
        break
Path('exit_code.txt').write_text(str(code))
"""
    code = f"""
import hashlib, os, subprocess, sys, zipfile
from pathlib import Path
root = Path({REMOTE!r})
archive = root / 'source.zip'
assert hashlib.sha256(archive.read_bytes()).hexdigest() == {sha!r}
with zipfile.ZipFile(archive) as z:
    assert set(z.namelist()) == {set(FILES)!r}
    z.extractall(root)
env = {{**os.environ, **{environment!r}}}
deps = ('transformers==5.21.0', 'accelerate==1.15.0', 'huggingface_hub==1.33.0')
install = [
    sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', '--quiet', *deps,
]
worker = [
    sys.executable, '-u', {WORKER!r}, '--cohort', {COHORT!r}, '--out', 'run',
    '--through', {through!r},
]
commands = [install, worker]
launcher = root / 'start_worker.py'
launcher.write_text(
    "import subprocess" + chr(10) + "from pathlib import Path" + chr(10)
    + "commands = " + repr(commands) + chr(10) + {launcher_body!r}
)
with (root / 'worker.log').open('wb') as log:
    proc = subprocess.Popen(
        ['timeout', '--kill-after=30s', {str(timeout) + "s"!r}, sys.executable, str(launcher)],
        cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
    )
(root / 'pid.txt').write_text(str(proc.pid))
print('TSP50_WORKER_STARTED')
"""
    if "TSP50_WORKER_STARTED" not in kernel(out, "remote_launch", code):
        raise RuntimeError("Remote worker did not report a startup marker")
    (out / "started.json").write_text(
        json.dumps(
            {
                "session": SESSION,
                "source_sha256": sha,
                "through": through,
                "bounded_seconds": timeout,
            }
        )
    )
    print("TSP50 worker started", flush=True)


def fetch_progress(out, *, snapshot):
    code = f"""
import json, zipfile
from pathlib import Path
root = Path({REMOTE!r})
run = root / 'run'
def count(name):
    path = run / name
    return len(path.read_bytes().splitlines()) if path.exists() else 0
receipt = {{name: count(name) for name in
    ('baseline.jsonl', 'raw.jsonl', 'sae_transfer.jsonl', 'sae_same_case.jsonl')}}
receipt.update({{p.name: count(p.name) for p in run.glob('*.jsonl')}})
exit_file = root / 'exit_code.txt'
receipt['exit'] = int(exit_file.read_text()) if exit_file.exists() else None
if {snapshot!r} or receipt['exit'] is not None:
    with zipfile.ZipFile(root / 'snapshot.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for p in [root / 'worker.log', *run.glob('*')]:
            if p.is_file() and p.suffix in ('.log', '.json', '.jsonl'):
                z.write(p, p.relative_to(root))
print('TSP50_STATUS=' + json.dumps(receipt))
"""
    status = next(
        line.split("=", 1)[1]
        for line in kernel(out, "remote_snapshot", code).splitlines()
        if line.startswith("TSP50_STATUS=")
    )
    receipt = json.loads(status)
    if snapshot or receipt["exit"] is not None:
        temp = out / "snapshot_next.zip"
        colab("download", f"{REMOTE}/snapshot.zip", str(temp), "--session", SESSION)
        with zipfile.ZipFile(temp) as archive:
            if archive.testzip() is not None:
                raise RuntimeError("Checkpoint archive failed CRC verification")
        temp.replace(out / "snapshot.zip")
    return receipt


def monitor(out, deadline):
    last = None
    last_snapshot = 0.0
    failures = 0
    while time.monotonic() < deadline:
        try:
            now = time.monotonic()
            snapshot = now - last_snapshot >= 300
            receipt = fetch_progress(out, snapshot=snapshot)
            failures = 0
            if snapshot:
                last_snapshot = now
            if receipt != last:
                print(json.dumps(receipt), flush=True)
                (out / "status.json").write_text(json.dumps(receipt), encoding="utf-8")
                last = receipt
            if receipt["exit"] is not None:
                return receipt["exit"]
        except (RuntimeError, StopIteration, subprocess.TimeoutExpired, OSError) as error:
            failures += 1
            print(f"Progress probe {failures}: {error}", flush=True)
            if failures >= 5:
                raise
        time.sleep(min(45, max(0, deadline - time.monotonic())))
    fetch_progress(out, snapshot=True)
    raise TimeoutError("Colab wall time limit reached")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--through", choices=("behavior", "raw", "sae"), default="sae")
    p.add_argument("--minutes", type=int, default=240)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args()
    if args.prepare_only:
        print(json.dumps(prepare_bundle(), indent=2))
        return 0
    if not 15 <= args.minutes <= 240:
        raise SystemExit("Expected a 15–240 minute limit")
    archive, sha = verified_bundle()
    if args.dry_run:
        print(json.dumps({"session": SESSION, "archive_sha256": sha, "seconds": args.minutes * 60}))
        return 0
    if not CLI.is_file():
        raise SystemExit("Expected installed Colab CLI in WSL")
    args.out.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + args.minutes * 60
    owned = False
    try:
        colab("new", "--gpu", "L4", "--session", SESSION, timeout=150)
        owned = True
        print("Colab L4 allocated", flush=True)
        launch(args.out, max(60, int(deadline - time.monotonic() - 45)), args.through, archive, sha)
        return monitor(args.out, deadline)
    finally:
        if owned:
            result = colab("stop", "--session", SESSION, check=False)
            (args.out / "cleanup.json").write_text(
                json.dumps({"session": SESSION, "stop_returncode": result.returncode}),
                encoding="utf-8",
            )


if __name__ == "__main__":
    raise SystemExit(main())
