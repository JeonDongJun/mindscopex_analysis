"""Swap presentation order while retaining each original sentence and answer."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

from ct_or_multimode_20261122 import Journal, Model, archive, digest, dump, read


def reorder(question, frame):
    if frame == 'double_negative':
        query, first, selector, quote, last = question.split('\n\n')
        return '\n\n'.join((query, last, selector, quote, first))
    if frame != 'source_focus':
        raise ValueError(frame)
    query, body = question.split('\n\n')
    left, right = body.rsplit(' In particular, ', 1)
    return f'{query}\n\nIn particular, {right} {left}'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--native', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    assert read(a.native / 'status.json')['stage'] == 'complete'
    plan = read(a.protocol)
    plan['layer_fractions'] = [20 / 23]
    plan['worlds'] = deepcopy(plan['worlds'])
    native = Journal(a.native / 'off.jsonl').rows
    a.out.mkdir(parents=True, exist_ok=True)
    raw = Journal(a.out / 'order.jsonl')
    for w in plan['worlds']:
        for role in ('trap', 'counterfactual'):
            q = w['cases'][role]
            q['question'] = reorder(q['question'], w['frame'])
    dump(a.out / 'reordered_questions.json', plan['worlds'])
    model = Model(plan, read(a.native / 'preparation.json'), a.out)
    counts = defaultdict(Counter)

    def progress(stage):
        dump(a.out / 'status.json', {'stage': stage, 'reordered': len(raw.rows)})
        dump(a.out / 'summary.json', {'source_protocol_sha256': digest(a.protocol),
             'source_snapshot_sha256': digest(a.native / 'snapshot.zip'),
             'pairwise_outcomes': {'/'.join(k): dict(v) for k, v in counts.items()},
             'scope': 'exploratory follow-up after original frame effects; OFF only'})
        archive(a.out)

    for i, w in enumerate(plan['worlds'], start=1):
        for role in ('trap', 'counterfactual'):
            q = w['cases'][role]
            row = raw.run(q['case_id'], lambda: model.answer(q, 'off'))
            counts[w['frame'], role][native[q['case_id']]['outcome'] + '/' + row['outcome']] += 1
        if i % 12 == 0:
            progress('off')
    progress('complete')


if __name__ == '__main__':
    main()
