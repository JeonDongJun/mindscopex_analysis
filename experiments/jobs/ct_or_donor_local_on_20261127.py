"""Reuse the audited local 2B trajectory for same-question ON state patching."""
import argparse
from pathlib import Path

from ct_or_multimode_20261122 import Journal, Model, archive, digest, dump, read
from ct_or_multimode_answer_patching_20261122 import patch_first_answer


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--native', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    assert read(a.native / 'status.json')['stage'] == 'complete'
    plan = read(a.protocol)
    plan['layer_fractions'] = [20 / 23]
    off, on = (Journal(a.native / f'{role}.jsonl') for role in ('off', 'on'))
    (a.out / 'states').mkdir(parents=True, exist_ok=True)
    patch = Journal(a.out / 'patch.jsonl')
    donors = [w for w in plan['worlds'] if (row := on.rows.get(w['world_id'] + '/trap'))
              and (row['outcome'] == 'correct' or row.get('secondary_outcome') == 'correct')]
    selection = {'protocol_sha256': digest(a.protocol), 'native_sha256': digest(a.native / 'snapshot.zip'),
                 'donors': [w['world_id'] for w in donors], 'unreproduced_capture': []}

    def status(stage):
        dump(a.out / 'selection.json', selection)
        dump(a.out / 'status.json', {'stage': stage, 'off': len(off.rows), 'on': len(on.rows), 'patch': len(patch.rows)})
        archive(a.out)

    status('loading')
    try:
        if donors:
            runner = Model(plan, read(a.native / 'preparation.json'), a.out)
            assert runner.layers == [20]
            for w in donors:
                patch_first_answer(runner, w, off, on, patch, selection, a.out)
                status('patch')
    except Exception as error:
        dump(a.out / 'failure.json', {'type': type(error).__name__, 'message': str(error)})
        status('error')
        raise
    status('complete')


if __name__ == '__main__':
    main()
