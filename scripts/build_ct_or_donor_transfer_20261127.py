"""Freeze unseen source-attribution counterfactuals and the donor-transfer protocol."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/ct_or_donor_transfer_20261127'
SYSTEM = ('Answer using only the supplied records. Return FINAL: followed by the exact number. '
          'Do not include an explanation in the final answer.')
CONTEXTS = (
    ('seed_vault', 'the freezer inventory', 'the intake ledger', 'number of envelopes', 'VAULT'),
    ('lighting_crew', 'the focus worksheet', 'the equipment sheet', 'number of fixtures', 'LIGHT'),
    ('archive_scan', 'the digitization register', 'the scanner tally', 'number of pages', 'SCAN'),
    ('orchard_sort', 'the grading sheet', 'the weigh-station note', 'number of baskets', 'SORT'),
)
ANSWERS = (214, 237, 258, 283, 316, 349, 372, 395, 417, 456, 481, 529)


def case(wid, role, question, gold, lure):
    return {'case_id': f'{wid}/{role}', 'question': question,
            'answer_spec': {'kind': 'number', 'gold': str(gold), 'lure': str(lure)}}


def render(query, facts, frame):
    if frame == 'plain':
        body = '\n'.join(facts)
    elif frame == 'double_negative':
        body = '\n\n'.join('It is false that the following assertion fails to hold:\n' + f for f in facts)
    elif frame == 'source_focus':
        first, selector, quote, foil = (fact.removesuffix('.') for fact in facts)
        body = (f'Although {first[0].lower() + first[1:]} and {selector[0].lower() + selector[1:]}, '
                f'{quote[0].lower() + quote[1:]}. In particular, {foil[0].lower() + foil[1:]}.')
    else:
        raise ValueError(frame)
    return query + '\n\n' + body


def world(context, frame, index, offset, answers=ANSWERS, context_index=None):
    domain, first, second, quantity, prefix = context
    context_index = CONTEXTS.index(context) if context_index is None else context_index
    wid = f'{domain}-{frame}-{index + 1:02d}'
    tag = f'{prefix}-{31 + index}'
    gold, lure = answers[index], answers[(index + offset) % len(answers)]
    target, foil = (first, second) if (index + context_index) % 2 == 0 else (second, first)
    query = f'What {quantity} does the document keyed to tag {tag} report?'
    records = {target: gold, foil: lure}
    facts = (f'{target.capitalize()} records the {quantity} as {records[target]}.',
             f'Tag {tag} refers only to {target}.',
             f'An attached message quotes {foil} verbatim and adds no independent measurement.',
             f'{foil.capitalize()} records the {quantity} as {records[foil]}.')
    reversed_selector = f'Tag {tag} refers only to {foil}.'
    cf_facts = (facts[0], reversed_selector, facts[2], facts[3])
    t, cf = render(query, facts, frame), render(query, cf_facts, frame)
    selector = facts[1] if frame == 'double_negative' else facts[1].removesuffix('.')[0].lower() + facts[1].removesuffix('.')[1:]
    counterpart = reversed_selector if frame == 'double_negative' else reversed_selector.removesuffix('.')[0].lower() + reversed_selector.removesuffix('.')[1:]
    assert t.count(selector) == 1 and t.replace(selector, counterpart) == cf
    assert records[target] == gold and records[foil] == lure and gold != lure
    removed = 13 + index + 3 * context_index
    arithmetic = f'A batch held {gold + removed} labels. Exactly {removed} were used. How many labels remain?'
    cases = {'control': case(wid, 'control', render(query, facts, 'plain'), gold, lure),
             'trap': case(wid, 'trap', t, gold, lure),
             'counterfactual': case(wid, 'counterfactual', cf, lure, gold),
             'arithmetic': case(wid, 'arithmetic', arithmetic, gold, lure)}
    return {'world_id': wid, 'family': 'reported_claim', 'context': domain, 'frame': frame,
            'records': records, 'target': target, 'foil': foil, 'cases': cases}


def main():
    worlds = [world(context, frame, i, 5 if j == 0 else 7)
              for context in CONTEXTS for j, frame in enumerate(('double_negative', 'source_focus'))
              for i in range(len(ANSWERS))]
    for j in range(0, len(worlds), len(ANSWERS)):
        block = worlds[j:j + len(ANSWERS)]
        for role in ('gold', 'lure'):
            assert sorted(int(w['cases']['trap']['answer_spec'][role]) for w in block) == list(ANSWERS)
    trial = {'experiment': 'ct_or_donor_transfer_20261127', 'system': SYSTEM, 'worlds': worlds,
             'layer': 55, 'layer_fractions': [55 / 63], 'on_cap': 2048, 'final_cap': 64,
             'max_on_worlds': 24, 'random_seed': 112755, 'anchor': 'native exact FINAL: space',
             'primary_cohort': 'fresh TSPs with natural correct same-item ON, replayed equal anchor tokens and eligible different-answer ON donor',
             'primary_outcomes': ['recipient gold', 'donor gold', 'recipient lure', 'other'],
             'primary_contrast': 'different-item ON vs its norm-matched random on the same recipients',
             'counterfactual': 'same trap wording, only source named by tag changes',
             'selection_timing': 'freeze before any new model calls; stratify TSP by frame and context, SHA order',
             'inference_scope': 'exploratory conditional effects; donors repeat and worlds share fixed templates'}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / 'protocol.json'
    body = (json.dumps(trial, indent=2, ensure_ascii=False) + '\n').encode('utf-8')
    if path.exists():
        assert path.read_bytes() == body
    else:
        path.write_bytes(body)
    print(json.dumps({'worlds': len(worlds), 'contexts': len(CONTEXTS), 'frames': 2,
                      'protocol_sha256': hashlib.sha256(body).hexdigest()}))


if __name__ == '__main__':
    main()
