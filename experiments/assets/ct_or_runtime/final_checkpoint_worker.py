"""Save each completed final condition without changing the intervention code."""
import os
from pathlib import Path
import sys
import zipfile

import joint_worker as worker


def main():
    mode = sys.argv.pop(1)
    assert mode in ('dense', 'sae')
    evaluate = worker.evaluate

    def checkpoint(native, panel, phase, name, layer=None, vector=None, capture=False):
        rows = evaluate(native, panel, phase, name, layer, vector, capture)
        if phase not in ('final', 'sae_final'):
            return rows
        target = worker.ROOT / f'checkpoint_{phase}_{name}.zip'
        tmp = target.with_suffix('.tmp')
        collected = {worker.OUT / phase / f'{name}.jsonl', worker.OUT / 'freeze.json'}
        for row in rows.values():
            for actual in row['actual_edits']:
                collected.add(worker.ROOT / actual['state_file'])
        if phase == 'final' and vector is not None:
            collected.add(worker.OUT / 'vectors' / f'final_{name}.npy')
        if phase == 'sae_final':
            collected.add(worker.OUT / 'sae_freeze.json')
        with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED) as z:
            for path in sorted(collected):
                z.write(path, path.relative_to(worker.ROOT).as_posix())
        os.replace(tmp, target)
        index = worker.ROOT / 'checkpoint_index.json'
        values = worker.read(index) if index.exists() else {}
        values[target.name] = {'sha256': worker.digest(target), 'bytes': target.stat().st_size,
                               'condition': name, 'phase': phase, 'responses': len(rows)}
        worker.dump(index, values)
        return rows

    worker.evaluate = checkpoint
    if mode == 'dense':
        worker.main()
    else:
        from sae_followup import main as sae_main
        sae_main()


if __name__ == '__main__':
    main()
