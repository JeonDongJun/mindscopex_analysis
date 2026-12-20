"""Run one bounded Unified 9B pilot on the owner's separate Colab L4 session."""
import argparse
import hashlib
import json
import os
import time
from zipfile import ZipFile

import run_qwen9b_tsp_thinking_colab_20261122 as cli

cli.SESSION = 'ctor-unified9-pilot-1128'
cli.REMOTE = '/content/' + cli.SESSION
WORK = cli.ROOT / '_workspace/ct_or_unified_9b_pilot_20261128'
OUT = cli.ROOT / 'results/ct_or_unified_9b_pilot_20261128'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    os.environ['TSP50_COLAB_CLI_08'] = '1'
    receipt = json.loads((WORK / 'manifest.json').read_bytes())
    bundle = WORK / 'source.zip'
    assert hashlib.sha256(bundle.read_bytes()).hexdigest() == receipt['archive_sha256']
    assert receipt['models'] == ['9b'] and receipt['world_views'] == 8
    if args.prepare_only:
        print(json.dumps(receipt))
        return 0

    OUT.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + 1800
    owned = False
    try:
        cli.colab('new', '--gpu', 'L4', '--session', cli.SESSION, timeout=150)
        owned = True
        print('Pilot L4 allocated', flush=True)
        cli.kernel(OUT, 'remote_mkdir', f"from pathlib import Path\nPath({cli.REMOTE!r}).mkdir(exist_ok=False)")
        cli.colab('upload', str(bundle), f'{cli.REMOTE}/source.zip', '--session', cli.SESSION)
        seconds = max(60, int(deadline - time.monotonic()) - 95)
        remote = f'''
import hashlib, json, os, subprocess, sys, zipfile
from pathlib import Path
root = Path({cli.REMOTE!r})
source = root / 'source.zip'
assert hashlib.sha256(source.read_bytes()).hexdigest() == {receipt['archive_sha256']!r}
with zipfile.ZipFile(source) as z:
    manifest = json.loads(z.read('manifest.json'))
    assert set(z.namelist()) == set(manifest) | {{'manifest.json'}}
    for name, wanted in manifest.items():
        assert Path(name).name == name and hashlib.sha256(z.read(name)).hexdigest() == wanted
    z.extractall(root)
commands = [
    [sys.executable,'-m','pip','install','--quiet','transformers==5.21.0','accelerate==1.15.0','huggingface_hub==1.33.0'],
    [sys.executable,'-u','ct_or_unified_campaign.py','--model','9b','--out','run','--seconds',{str(seconds-45)!r}],
]
wrapper = root / 'worker_start.py'
wrapper.write_text('import subprocess\\nfrom pathlib import Path\\ncommands = ' + repr(commands) + '\\n' + "for command in commands:\\n    code = subprocess.call(command)\\n    if code:\\n        break\\nPath('exit_code.txt').write_text(str(code))\\n")
env = {{**os.environ,'HF_HOME':str(root/'hf'),'HF_HUB_DISABLE_XET':'1','HF_HUB_DISABLE_TELEMETRY':'1','TOKENIZERS_PARALLELISM':'false'}}
with (root/'worker.log').open('xb') as log:
    proc = subprocess.Popen(['timeout','--kill-after=15s',{str(seconds)+'s'!r},sys.executable,str(wrapper)],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/'pid.txt').write_text(str(proc.pid))
print('UNIFIED_PILOT_STARTED')
'''
        if 'UNIFIED_PILOT_STARTED' not in cli.kernel(OUT, 'remote_launch', remote):
            raise RuntimeError('Colab did not confirm worker startup')
        (OUT / 'started.json').write_text(json.dumps({'session': cli.SESSION, **receipt}, indent=2), encoding='utf-8')
        print('Unified pilot started', flush=True)
        result = cli.monitor(OUT, deadline)
        zip_path = OUT / 'snapshot.zip'
        with ZipFile(zip_path) as z:
            names = set(z.namelist())
            for name in ('status.json', 'failure.json', 'off.jsonl', 'on.jsonl', 'patch.jsonl', 'selection.json', 'runtime.json'):
                key = 'run/' + name
                if key in names:
                    (OUT / name).write_bytes(z.read(key))
        return result
    finally:
        if owned:
            result = cli.colab('stop', '--session', cli.SESSION, check=False)
            (OUT / 'cleanup.json').write_text(json.dumps({'session': cli.SESSION, 'stop_returncode': result.returncode}), encoding='utf-8')


if __name__ == '__main__':
    raise SystemExit(main())
