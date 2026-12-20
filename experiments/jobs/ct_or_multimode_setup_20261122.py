"""Prepare pinned Qwen model files on the owner’s Colab runtime."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import torch

MODELS = {
    '2b': ('Qwen/Qwen3.5-2B', '15852e8c16360a2fea060d615a32b45270f8a8fc'),
    '27b': ('Qwen/Qwen3.5-27B', 'fc05daec18b0a78c049392ed2e771dde82bdf654'),
    '35b': ('Qwen/Qwen3.5-35B-A3B', None),
}
ROOT = Path('/content/ct_or_multimode_20261122')


def prepare(key):
    from huggingface_hub import HfApi, snapshot_download

    repo, revision = MODELS[key]
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    assert revision is None or info.sha == revision
    weights = [{'file': s.rfilename, 'bytes': s.size, 'sha256': s.lfs.sha256}
               for s in info.siblings if s.rfilename.endswith('.safetensors') and s.lfs]
    assert weights
    weight_bytes = sum(s['bytes'] for s in weights)
    gpu = torch.cuda.get_device_properties(0)
    if weight_bytes + (2 << 30) > gpu.total_memory:
        raise RuntimeError(f'{gpu.name} has {gpu.total_memory} bytes for {weight_bytes} bytes of checkpoint weights')
    receipt = dict(model=repo, model_key=key, revision=info.sha, weights=weights,
                   gpu_name=gpu.name, gpu_bytes=gpu.total_memory, checkpoint_bytes=weight_bytes,
                   stage='downloading', disk_free_bytes=shutil.disk_usage(ROOT).free)
    path = ROOT / (key + '_preparation.json')
    path.write_text(json.dumps(receipt), encoding='utf-8')
    snapshot = Path(snapshot_download(repo, revision=info.sha, cache_dir=ROOT / 'model_cache',
                                     allow_patterns=['*.json', '*.jinja', '*.safetensors', '*.txt', '*.model']))
    receipt.update(stage='prepared', snapshot_path=str(snapshot))
    path.write_text(json.dumps(receipt), encoding='utf-8')
    print(json.dumps({'prepared': key, 'revision': info.sha, 'gpu': gpu.name}), flush=True)


if __name__ == '__main__':
    ROOT.mkdir(exist_ok=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==5.21.0',
                    'accelerate==1.15.0', 'huggingface_hub==1.33.0', 'numpy==2.4.6'], check=True)
    for key in sys.argv[1:]:
        prepare(key)
