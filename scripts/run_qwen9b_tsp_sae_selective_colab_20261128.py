"""Run the selective SAE patch comparison on an owned Colab L4."""

import base64
import json
import os

import run_qwen9b_tsp_thinking_colab_20261122 as controller


def launch_once(out, timeout, through, archive, sha):
    """Bootstrap the bundle and start its worker in a single Colab kernel request."""
    header = "import subprocess\nfrom pathlib import Path\n"
    body = """for command in commands:
    code = subprocess.call(command)
    if code:
        break
Path("exit_code.txt").write_text(str(code))
"""
    setup = f"""
import base64, hashlib, os, subprocess, sys, zipfile
from pathlib import Path
root = Path({controller.REMOTE!r})
root.mkdir(exist_ok=False)
blob = base64.b64decode({base64.b64encode(archive.read_bytes()).decode()!r}, validate=True)
assert hashlib.sha256(blob).hexdigest() == {sha!r}
(root / 'source.zip').write_bytes(blob)
with zipfile.ZipFile(root / 'source.zip') as source:
    assert set(source.namelist()) == {set(controller.FILES)!r}
    source.extractall(root)
commands = [
    [sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', '--quiet',
     'transformers==5.21.0', 'accelerate==1.15.0', 'huggingface_hub==1.33.0'],
    [sys.executable, '-u', {controller.WORKER!r}, '--cohort', {controller.COHORT!r},
     '--out', 'run', '--through', {through!r}],
]
launcher = root / 'start_worker.py'
launcher.write_text({header!r} + 'commands = ' + repr(commands) + chr(10) + {body!r})
env = {{**os.environ, 'PYTHONPATH': str(root / 'src'), 'HF_HOME': str(root / 'hf'),
       'HF_HUB_DISABLE_TELEMETRY': '1'}}
with (root / 'worker.log').open('wb') as log:
    proc = subprocess.Popen(
        ['timeout', '--kill-after=30s', {str(timeout) + "s"!r}, sys.executable, str(launcher)],
        cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
    )
(root / 'pid.txt').write_text(str(proc.pid))
print('TSP50_WORKER_STARTED')
"""
    if "TSP50_WORKER_STARTED" not in controller.kernel(out, "remote_launch", setup):
        raise RuntimeError("Remote worker did not report a startup marker")
    (out / "started.json").write_text(
        json.dumps(
            {
                "session": controller.SESSION,
                "source_sha256": sha,
                "bounded_seconds": timeout,
            }
        ),
        encoding="utf-8",
    )
    print("TSP50 worker started", flush=True)


if __name__ == "__main__":
    os.environ["TSP50_COLAB_CLI_08"] = "1"
    controller.SESSION = "tsp-sae-l23-20261128-retry"
    controller.REMOTE = "/content/" + controller.SESSION
    controller.DEFAULT_OUT = controller.ROOT / "results/qwen9b_tsp_sae_selective_20261128/retry"
    controller.BUNDLE = controller.ROOT / "_workspace/qwen9b_tsp_sae_selective_20261128"
    controller.WORKER = "experiments/jobs/qwen9b_tsp_sae_selective_20261128.py"
    controller.COHORT = "experiments/assets/qwen9b_tsp_sae_selective_20261128/cohort.json"
    controller.FILES = (
        controller.WORKER,
        controller.COHORT,
        "experiments/jobs/qwen9b_tsp_workrate_cached_anchor_20261122.py",
        "experiments/jobs/qwen9b_tsp_workrate_anchor_20261122.py",
        "experiments/jobs/qwen9b_tsp_answer_only_20261122.py",
        "experiments/jobs/qwen9b_answer_only_grammar.py",
        "experiments/jobs/qwen9b_tsp_thinking_20261122.py",
        "experiments/jobs/cognitive_traps_budget_close_20261103.py",
        "experiments/jobs/ct_or_clear_v03_qwen_native_20261115.py",
        *(
            f"src/mindscopex_analysis/{name}.py"
            for name in ("__init__", "activations", "models", "qwen_scope", "qwen_scope_official")
        ),
    )
    controller.launch = launch_once
    raise SystemExit(controller.main())
