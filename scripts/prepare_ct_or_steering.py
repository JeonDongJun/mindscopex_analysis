"""Stage a work-rate development run, then release final inputs after vector selection."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / '_workspace/ct_or_joint_steering_20261121'
FILES = ('baseline_plan.json', 'joint_worker.py', 'sae_followup.py', 'sae_tools.py',
         'aligned_native.py', 'native_base.py', 'official_encoder.py', 'SAE_catalog.json',
         'data/train.json', 'data/calibration.json')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    with path.open('x', encoding='utf8') as f:
        json.dump(data, f, indent=2)


def stage(out):
    if not all((STUDY / f).is_file() for f in (*FILES, 'data/final.json')):
        raise FileNotFoundError('Run scripts/build_ct_or_joint_steering_20261121.py first')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'data').mkdir()
    for name in FILES:
        shutil.copyfile(STUDY / name, out / name)
    save(out / 'source_hashes.json', {name: digest(out / name) for name in FILES})
    save(out / 'holdout_digest.json', {'sha256': digest(STUDY / 'data/final.json')})


def release(out):
    frozen = out / 'run/freeze.json'
    sparse = out / 'run/sae_freeze.json'
    final = STUDY / 'data/final.json'
    if read(out / 'source_hashes.json') != {f: digest(out / f) for f in FILES}:
        raise ValueError('Development files changed')
    if digest(final) != read(out / 'holdout_digest.json')['sha256']:
        raise ValueError('Holdout changed after development started')
    choice = read(sparse)
    if (read(frozen)['main_policy'] != 'joint' or not choice['selected']['calibration_pass']
            or choice['dense_freeze_sha256'] != digest(frozen)
            or choice['final_inputs_accessed'] is not False):
        raise ValueError('No matching dense and SAE calibration decisions')
    target = out / 'data/final.json'
    if target.exists() or (out / 'final_release.json').exists():
        raise FileExistsError('Final inputs already released')
    save(out / 'final_release.json', {
        'freeze_sha256': digest(frozen), 'sae_freeze_sha256': digest(sparse),
        'final_sha256': digest(final),
    })
    shutil.copyfile(final, target)


def download(out):
    from huggingface_hub import snapshot_download
    cfg = read(out / 'baseline_plan.json')['models']['9b']
    snapshot_download(cfg['id'], revision=cfg['revision'], cache_dir=out / 'private_model',
                      allow_patterns=['*.json', '*.safetensors', '*.jinja', '*.txt', '*.model'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['stage', 'download', 'release'])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    {'stage': stage, 'release': release, 'download': download}[args.phase](args.out)
