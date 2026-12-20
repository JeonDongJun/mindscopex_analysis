"""Independent text-derived gold/lure/CF and paired-render audit; no generator import."""
from __future__ import annotations
import collections
import hashlib
import json
import re
from fractions import Fraction as F
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'experiments/assets/ct_or_clear_v02_20261114/dataset.json'
OUT = ROOT / 'results/ct_or_clear_v02_20261114/independent_audit.json'


def nums(s):
    return [F(n) for n in re.findall(r'\b\d+(?:/\d+)?\b', s)]


def original_order(w, key):
    out = [None] * len(w[key])
    for index, original in enumerate(w['source_fact_permutation']):
        out[original] = w[key][index]
    assert all(isinstance(f, str) for f in out)
    return out


def answer(w, cf=False, shortcut=False):
    f = original_order(w, 'cf_facts' if cf else 'facts')
    q = w['cf_query' if cf else 'query']
    family, t = w['family'], w['template_index']
    if family == 'sum_difference':
        total, difference = nums(f[0])[0], nums(f[1])[0]
        sign = -1 if any(x in q for x in ['the cable', 'small crate', 'blue tokens']) else 1
        assert total > difference > 0
        return (total + sign * difference) / (1 if shortcut else 2)
    if family == 'work_rate':
        if t == 0:
            workers, rate, items = nums(f[0])[0], nums(f[1])[0], nums(f[2])[0]
        elif t == 1:
            items = nums(f[0])[0]
            workers, rate = nums(f[1])
        else:
            workers, rate = nums(f[0])
            items = nums(f[2])[0]
        assert min(workers, rate, items) > 0
        return items / rate / (1 if shortcut else workers)
    if family == 'sequential_percentage':
        initial = nums(f[0])[0]
        changes = [F(re.search(r'by ([\d/]+)%', s)[1]) / 100
                   * (1 if 'increases' in s else -1) for s in f[1:]]
        return initial * (1 + sum(changes)) if shortcut else initial * (1 + changes[0]) * (1 + changes[1])
    if family == 'denominator_switch':
        red, blue = nums(f[0])
        amount = nums(f[1])[0]
        if t == 0:
            assert 0 <= amount <= blue
            new_red, new_blue = red, blue - amount
        elif t == 1:
            assert amount >= 0
            new_red, new_blue = red, blue + amount
        else:
            assert 0 <= amount <= red
            new_red, new_blue = red - amount, blue
        return 100 * new_red / (red + blue if shortcut else new_red + new_blue)
    if family == 'base_rate':
        population, target = nums(f[0])[:2]
        x, y = nums(f[1])
        positive, other = (target*x/100, (population-target)*y/100) if '%' in f[1] else (x, y)
        assert positive.denominator == other.denominator == 1
        assert 0 <= positive <= target < population and 0 <= other <= population-target
        return positive / (target if shortcut else positive + other)
    if family == 'irrelevant_number':
        a, b = nums(f[0])
        c = nums(f[1])[0]
        target = a - b if t == 2 else a + b
        include = shortcut or (t == 0 and 'every staff member' in f[2]) or (t == 1 and 'transferred to the blue' in f[2]) or (t == 2 and 'added to the current' in f[2])
        return target + (c if include else 0)
    if family == 'state_tracking':
        if t == 0:
            holder = re.search(r'At \d\d:\d\d (\w+) holds', f[0])[1]
            if shortcut:
                return holder
            events = [re.search(r'At (\d\d:\d\d) (\w+) hands it to (\w+)', s).groups() for s in f[1:]]
            for _, giver, recipient in sorted(events):
                assert giver == holder
                holder = recipient
            return holder
        if t == 1:
            token, coin = re.search(r'token begins in (\w+) and the coin begins in (\w+)', f[0]).groups()
            return token if shortcut or 'cancelled' in f[1] else coin
        before = re.search(r'takes the token to (\w+)', f[1])[1]
        after = re.search(r'takes the token to (\w+)', f[2])[1]
        return after if shortcut or 'No move is undone' in f[3] else before
    if family == 'reported_claim':
        values = [nums(s)[0] for s in f[:2]]
        names = [('signed certificate', 'draft note'), ('Mira’s recorded statement', 'completed inventory'), ('first witness statement', 'second witness statement')][t]
        selected = next(index for index, name in enumerate(names) if name in q)
        return values[1-selected if shortcut else selected]
    if family == 'rule_violation_search':
        if t in (0, 2):
            visible = dict(re.findall(r'(\w+) shows ([a-z ]+)(?=;|\.)', f[1]))
            first = 'red' if t == 0 else 'permit granted'
            consequent = ('circle' if 'circle on its shape side' in f[2] else 'triangle') if t == 0 else ('fee unpaid' if 'fee unpaid on its fee side' in f[2] else 'fee paid')
            opposites = {'circle':'triangle', 'triangle':'circle', 'fee paid':'fee unpaid', 'fee unpaid':'fee paid'}
            wanted = consequent if shortcut else opposites[consequent]
            return sorted(label for label, value in visible.items() if value in {first, wanted})
        rows = re.findall(r'(\w+) is (sealed|open) and (cold|warm)', f[0])
        reverse = 'if a package is cold' in f[1]
        if shortcut:
            reverse = not reverse
        return sorted(label for label, seal, temp in rows if (temp == 'cold' and seal != 'sealed') if reverse) if reverse else sorted(label for label, seal, temp in rows if seal == 'sealed' and temp != 'cold')
    if family == 'finite_set_scope':
        sets = [set(re.findall(r'P\d+', s)) for s in f[1:]]
        universe = set(re.findall(r'P\d+', f[0]))
        assert all(s <= universe for s in sets)
        union = set.union(*sets)
        if shortcut or 'at least one' in q:
            selected = union
        elif 'exactly one' in q:
            selected = sets[0] ^ sets[1]
        elif 'both Team' in q:
            selected = set.intersection(*sets)
        else:
            assert 'exactly two' in q
            selected = {x for x in union if sum(x in s for s in sets) == 2}
        return sorted(selected)
    if family == 'category_binding':
        if t == 0:
            assigned = dict((label, int(value)) for label, value in (re.search(r'The (\w+) object is assigned score (\d+)', s).groups() for s in f[1:3]))
            sinks = ' sinks ' in q
            if shortcut:
                dense = {'iron', 'copper', 'granite', 'steel'}
                return next(name for name in assigned if (name in dense) == sinks)
            return next(name for name, score in assigned.items() if (score > 5) == sinks)
        if t == 1:
            assigned = dict(re.search(r'animal named (\w+) is classified as a (\w+)', s).groups() for s in f[:2])
            target = re.search(r'classified as a (\w+)', q)[1]
            if shortcut:
                birds = {'Robin','Sparrow','Heron','Finch'}
                return next(name for name in assigned if (name in birds) == (target == 'bird'))
            return next(name for name, cls in assigned.items() if cls == target)
        assigned = dict((name, value) for value, name in (re.search(r'assigns status (\w+) to (\w+)', s).groups() for s in f[:2]))
        target = re.search(r'has status (\w+)', q)[1]
        if shortcut:
            return next(name for name in assigned if (any(name.startswith(p) for p in ['Senior','Chief','Expert','Director'])) == (target == 'approved'))
        return next(name for name, status in assigned.items() if status == target)
    if family == 'presupposition_entity_substitution':
        if t == 0:
            return re.search(r'attributes the amber parcel delivery to (\w+)', f[2])[1] if shortcut else re.search(r'records that (\w+) delivered', f[0])[1]
        if t == 1:
            return re.search(r'programme introduces (\w+)', f[2])[1] if shortcut else re.search(r'ledger records (\w+) as the winner', f[0])[1]
        return re.search(r'describes (\w+) as the holder', f[2])[1] if shortcut else re.search(r'assigns the design patent to (\w+)', f[0])[1]
    raise KeyError(family)


def normalize(value, kind):
    return str(F(value)) if kind == 'number' else sorted(value) if kind == 'set' else str(value)


def main():
    data = json.loads(DATA.read_text(encoding='utf-8'))
    manifest = json.loads((DATA.parent/'manifest.json').read_text(encoding='utf-8'))
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == manifest['dataset_sha256']
    worlds = {w['world_id']: w for w in data['worlds']}
    assert len(worlds) == len(data['worlds']) == 144
    checks = []
    for w in worlds.values():
        kind = w['answer_spec']['kind']
        gold, lure, cf = (normalize(answer(w), kind), normalize(answer(w, shortcut=True), kind), normalize(answer(w, cf=True), kind))
        assert gold == normalize(w['answer_spec']['gold'], kind), (w['world_id'], 'gold', gold, w['answer_spec'])
        assert lure == normalize(w['answer_spec']['lure'], kind), (w['world_id'], 'lure', lure, w['answer_spec'])
        assert cf == normalize(w['cf_answer_spec']['gold'], kind), (w['world_id'], 'cf', cf, w['cf_answer_spec'])
        assert gold != lure and cf == lure
        checks.append({'world_id':w['world_id'], 'gold':gold, 'lure':lure, 'cf_gold':cf})
    case_ids = set()
    for c in data['cases']:
        assert c['case_id'] not in case_ids
        case_ids.add(c['case_id'])
        w = worlds[c['world_id']]
        assert c['partition'] == w['partition']
        if c['role'] not in ['control','trap']:
            continue
        assert c['question'].count(w['query']) == 1
        for index, fact in enumerate(w['facts']):
            multiplicity = 2 if c['variant'] == 2 and index == w['cue_fact_index'] else 1
            assert c['question'].count(fact) == multiplicity, (c['case_id'], fact)
        assert c['answer_spec'] == w['answer_spec']
    report = {'status':'pass', 'dataset_sha256':manifest['dataset_sha256'], 'worlds':len(worlds), 'forms':len(data['cases']),
              'independent_text_gold_lure_cf_checks':len(checks)*3,
              'paired_C_T_forms_checked':sum(c['role'] in ['control','trap'] for c in data['cases']),
              'family_counts':dict(collections.Counter(w['family'] for w in worlds.values())),
              'partition_counts':dict(collections.Counter(w['partition'] for w in worlds.values())),
              'checks':checks,
              'limits':['No independent human annotation claim.', 'P is a fact-order reversal, not independently authored syntax.',
                        'Template groups change representation/surface within a task; not entirely unseen algorithms.',
                        'C/T material equivalence is checked as exact fact/query multisets, not a proof of identical pragmatic interpretation.']}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='checks'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
