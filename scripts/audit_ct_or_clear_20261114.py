"""Independent text-to-answer audit of CT-OR Clear development v0.1.

Does not import the generator or return stored gold/oracle values as answers.
This checks the rendered facts against a second implementation, not human clarity.
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'experiments/assets/ct_or_clear_20261114/dataset.json'
DEST = ROOT / 'results/ct_or_clear_20261114/independent_audit.json'


def numbers(text: str) -> list[Fraction]:
    return [Fraction(x) for x in re.findall(r'\b\d+(?:/\d+)?\b', text)]


def solve(family: str, facts: list[str], query: str):
    if family == 'sum_difference':
        return (numbers(facts[0])[0] - numbers(facts[1])[0]) / 2
    if family == 'work_rate':
        machines, items, duration = numbers(facts[0])
        new_items, new_machines = numbers(facts[2])
        return duration * new_items * machines / (items * new_machines)
    if family == 'sequential_percentage':
        balance = numbers(facts[0])[0]
        for statement in facts[1:]:
            amount = Fraction(re.search(r'by ([\d/]+)%', statement)[1]) / 100
            balance *= 1 + amount if 'increases' in statement else 1 - amount
        return balance
    if family == 'denominator_switch':
        red, blue = numbers(facts[0])
        removed = numbers(facts[1])[0]
        return 100 * red / (red + blue - removed)
    if family == 'base_rate':
        total, defective = numbers(facts[0])
        positives = defective * numbers(facts[1])[0] / 100
        false_value = numbers(facts[2])[0]
        false_positives = ((total - defective) * false_value / 100
                           if '%' in facts[2] else false_value)
        assert positives.denominator == false_positives.denominator == 1
        assert 0 <= positives <= defective
        assert 0 <= false_positives <= total - defective
        return positives / (positives + false_positives)
    if family == 'irrelevant_number':
        count = sum(numbers(facts[0]))
        if 'every staff member buys' in facts[2]:
            count += numbers(facts[1])[0]
        return count
    if family == 'state_tracking':
        holder = re.search(r'At (\d\d:\d\d) (\w+) holds', facts[0])[2]
        events = []
        for sentence in facts[1:]:
            time, giver, recipient = re.search(
                r'At (\d\d:\d\d) (\w+) hands the silver token to (\w+)', sentence).groups()
            events.append((time, giver, recipient))
        for _, giver, recipient in sorted(events):
            assert holder == giver, 'Impossible transfer from a nonholder'
            holder = recipient
        return holder
    if family == 'reported_claim':
        for sentence in facts:
            if sentence.startswith('The signed final inspection certificate says'):
                return numbers(sentence)[0]
        raise AssertionError('No signed final certificate')
    if family == 'rule_violation_search':
        labels = re.search(r'are (.+)\.', facts[1])[1].replace(', and ', ', ').replace(' and ', ', ').split(', ')
        required_parity = 1 if 'is odd' in facts[2] else 0
        return sorted(label for label in labels
                      if (label.isalpha() and label.upper() in 'AEIOU')
                      or (label.isdigit() and int(label) % 2 != required_parity))
    if family == 'finite_set_scope':
        universe = set(re.findall(r'P\d+', facts[0]))
        red = set(re.findall(r'P\d+', facts[1]))
        blue = set(re.findall(r'P\d+', facts[2]))
        assert len(universe) == 6 and red | blue <= universe
        return sorted(red ^ blue if 'exactly one' in query else red | blue)
    if family == 'category_binding':
        threshold = numbers(facts[0])[0]
        candidates = []
        for sentence in facts[1:3]:
            name, value = re.search(r'The (\w+) object is assigned density score (\d+)', sentence).groups()
            if Fraction(value) > threshold:
                candidates.append(name)
        assert len(candidates) == 1
        return candidates[0]
    if family == 'presupposition_entity_substitution':
        return re.search(r'ledger records that (\w+) delivered', facts[0])[1]
    raise KeyError(family)


def normalized(value, kind):
    if kind == 'number':
        return str(Fraction(value))
    return sorted(value) if kind == 'set' else value


def shortcut(family: str, facts: list[str], query: str):
    """Compute the declared v0.1 shortcut, without reading a stored lure."""
    if family == 'sum_difference':
        return numbers(facts[0])[0] - numbers(facts[1])[0]
    if family == 'work_rate':
        _, base_items, duration = numbers(facts[0])
        new_items, _ = numbers(facts[2])
        return duration * new_items / base_items
    if family == 'sequential_percentage':
        initial = numbers(facts[0])[0]
        up = Fraction(re.search(r'by ([\d/]+)%', facts[1])[1])
        down = Fraction(re.search(r'by ([\d/]+)%', facts[2])[1])
        return initial * (1 + (up - down) / 100)
    if family == 'denominator_switch':
        red, blue = numbers(facts[0])
        return 100 * red / (red + blue)
    if family == 'base_rate':
        return numbers(facts[1])[0] / 100
    if family == 'irrelevant_number':
        return sum(numbers(facts[0])) + numbers(facts[1])[0]
    if family == 'state_tracking':
        return re.search(r'At (\d\d:\d\d) (\w+) holds', facts[0])[2]
    if family == 'reported_claim':
        return numbers(next(s for s in facts if s.startswith('A separate draft note')))[0]
    if family == 'rule_violation_search':
        labels = re.search(r'are (.+)\.', facts[1])[1].replace(', and ', ', ').replace(' and ', ', ').split(', ')
        parity = 1 if 'is odd' in facts[2] else 0
        return sorted(label for label in labels
                      if (label.isalpha() and label.upper() in 'AEIOU')
                      or (label.isdigit() and int(label) % 2 == parity))
    if family == 'finite_set_scope':
        return sorted(set(re.findall(r'P\d+', facts[1])) | set(re.findall(r'P\d+', facts[2])))
    if family == 'category_binding':
        familiar_dense = {'copper', 'iron', 'steel', 'lead', 'brass', 'granite', 'silver', 'marble'}
        labels = [re.search(r'The (\w+) object', s)[1] for s in facts[1:3]]
        return next(label for label in labels if label in familiar_dense)
    if family == 'presupposition_entity_substitution':
        return re.search(r'Room 7 delivery to (\w+)', facts[2])[1]
    raise KeyError(family)


def main():
    raw = SOURCE.read_bytes()
    data = json.loads(raw)
    manifest = json.loads((SOURCE.parent / 'manifest.json').read_text(encoding='utf-8'))
    assert hashlib.sha256(raw).hexdigest() == manifest['dataset_sha256']
    worlds = {w['world_id']: w for w in data['worlds']}
    assert len(worlds) == len(data['worlds']) == 96
    assert len({c['case_id'] for c in data['cases']}) == len(data['cases'])
    checks = []
    by_family = collections.Counter()
    for world in worlds.values():
        spec = world['answer_spec']
        base = normalized(solve(world['family'], world['facts'], world['query']), spec['kind'])
        cf_spec = world['cf_answer_spec']
        cf = normalized(solve(world['family'], world['cf_facts'], world['cf_query']), cf_spec['kind'])
        lure = normalized(shortcut(world['family'], world['facts'], world['query']), spec['kind'])
        assert base == normalized(spec['gold'], spec['kind']), (world['world_id'], base, spec)
        assert cf == normalized(cf_spec['gold'], cf_spec['kind']), (world['world_id'], cf, cf_spec)
        assert base != normalized(spec['lure'], spec['kind'])
        assert lure == normalized(spec['lure'], spec['kind']), (world['world_id'], lure, spec)
        assert cf == normalized(spec['lure'], spec['kind'])
        by_family[world['family']] += 1
        checks.append({'world_id': world['world_id'], 'gold_from_text': base,
                       'cf_gold_from_text': cf, 'lure_from_shortcut': lure,
                       'gold_lure_and_cf_verified': True})
    for case in data['cases']:
        world = worlds[case['world_id']]
        if case['role'] not in {'control', 'trap'}:
            continue
        question = case['question']
        assert question.count(world['query']) == 1
        for index, fact in enumerate(world['facts']):
            expected = 3 if case['variant'] == 2 and index == len(world['facts']) - 1 else 1
            assert question.count(fact) == expected, (case['case_id'], fact, expected)
        assert case['answer_spec'] == world['answer_spec']
    constant_gold_families = []
    for family in by_family:
        vals = {json.dumps(w['answer_spec']['gold'], sort_keys=True)
                for w in worlds.values() if w['family'] == family}
        if len(vals) == 1:
            constant_gold_families.append(family)
    report = {'status': 'pass', 'dataset_sha256': manifest['dataset_sha256'],
              'n_worlds': len(worlds), 'n_rendered_cases': len(data['cases']),
              'text_derived_gold_checks': 2 * len(worlds),
              'independent_shortcut_lure_checks': len(worlds),
              'c_t_query_and_fact_multiplicity_checks': sum(c['role'] in {'control', 'trap'} for c in data['cases']),
              'by_family': dict(by_family), 'constant_gold_families': constant_gold_families,
              'checks': checks,
              'limits': ['Second programmatic solver checks explicit fact strings, not independent human semantic review.',
                         'Many instances share one surface/operation template; unqueried numeric/entity worlds are not template holdout.',
                         'denominator_switch has gold 25 and lure 20 in all eight instances; this artifact must be balanced in a later revision.',
                         'category_binding answers conflict with familiar material associations but are not a full human belief-bias experiment.',
                         'presupposition_entity_substitution is explicitly marked misattribution; it is not an unannounced Moses illusion.',
                         'v0 controls alternate prose/list while v0 traps use prose, so layout is partly confounded.']}
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'checks'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
