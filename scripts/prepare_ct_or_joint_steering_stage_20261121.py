"""Write exact experiment launchers, keeping final data local until the freeze."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / '_workspace/ct_or_joint_steering_20261121'
PRIOR = ROOT / '_workspace/ct_or_clear_9b_aligned_sae_20261119/bundle'
OUT = ROOT / 'results/ct_or_joint_steering_20261121'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('stage', choices=('sae_develop', 'final'))
    args = cli.parse_args()
    audit = read(OUT / 'develop_audit.json')
    clean = (OUT / 'run/freeze.json').read_bytes()
    assert sha(clean) == audit['freeze_sha256']
    final_is_current_stage = args.stage == 'final'
    files = {}
    if not final_is_current_stage:
        assert audit['calibration_pass']
        files['sae_followup.py'] = (WORK / 'sae_followup.py').read_bytes()
        for name in ('sae_tools.py', 'official_encoder.py', 'SAE_catalog.json'):
            files[name] = (PRIOR / name).read_bytes()
        commands = [('sae_followup.py', ['develop'], 'sae_develop')]
    else:
        data = (WORK / 'data/final.json').read_bytes()
        release = {'final_sha256': sha(data), 'freeze_sha256': sha(clean),
                   'criteria_sha256': sha((OUT / 'final_acceptance.json').read_bytes())}
        files['final_checkpoint_worker.py'] = (WORK / 'final_checkpoint_worker.py').read_bytes()
        commands = [('final_checkpoint_worker.py', ['dense', 'final'], 'final')]
        selected_sae_file = OUT / 'run/sae_freeze.json'
        if audit['calibration_pass'] and selected_sae_file.exists():
            content = selected_sae_file.read_bytes()
            config = json.loads(content)
            assert config['dense_freeze_sha256'] == sha(clean) and not config['final_inputs_accessed']
            if config['selected']['calibration_pass']:
                release['sae_freeze_sha256'] = sha(content)
                commands.append(('final_checkpoint_worker.py', ['sae', 'final'], 'sae_final'))
        files['data/final.json'] = data
        files['final_release.json'] = json.dumps(release, indent=2).encode()
        (OUT / 'final_release.json').write_bytes(files['final_release.json'])
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, 'w', zipfile.ZIP_DEFLATED) as packet:
        for name, data in files.items():
            packet.writestr(name, data)
    payload = base64.b64encode(memory.getvalue()).decode()
    launcher = f'''from pathlib import Path
import base64, hashlib, io, subprocess, sys, zipfile
root = Path('/content/ct_or_joint_steering_20261121')
assert hashlib.sha256((root / 'run/freeze.json').read_bytes()).hexdigest() == {sha(clean)!r}
blob = base64.b64decode({payload!r})
assert hashlib.sha256(blob).hexdigest() == {sha(memory.getvalue())!r}
with zipfile.ZipFile(io.BytesIO(blob)) as packet:
    assert packet.testzip() is None
    assert set(packet.namelist()) == {set(files)!r}
    for name in packet.namelist():
        content = packet.read(name)
        path = root / name
        if path.exists():
            assert path.read_bytes() == content
        else:
            path.write_bytes(content)
for script, args, name in {commands!r}:
    with (root / ('private_' + name + '.log')).open('a') as log:
        process = subprocess.run([sys.executable, '-u', str(root / script), *args], stdout=log,
                                 stderr=subprocess.STDOUT, timeout=7200)
    print({{'stage': name, 'exit_code': process.returncode}}, flush=True)
    if process.returncode:
        raise RuntimeError(name + ' did not complete')
'''
    target = WORK / f'remote_{args.stage}.py'
    target.write_text(launcher, encoding='utf8')
    print(json.dumps({'stage': args.stage, 'launcher_sha256': sha(target.read_bytes()), 'commands': commands,
                      'final_inputs_included': final_is_current_stage, 'packet_sha256': sha(memory.getvalue())}))


if __name__ == '__main__':
    main()
