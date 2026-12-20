"""Prepare a local-only, post-policy-freeze transfer panel. No inference."""
import collections
import copy
import hashlib
import json
from pathlib import Path

from prepare_ct_or_clear_v041_9b_20261115 import anchors

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/ct_or_clear_v041_9b_causal_20261115'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parent = ROOT / 'experiments/assets/ct_or_clear_v041_20261115/dataset.json'
    current = ROOT / 'experiments/assets/ct_or_clear_v042_20261115/dataset.json'
    source = ROOT / 'experiments/assets/ct_or_clear_v03_20261115/dataset.json'
    assert sha(parent) == '67a7d9fd52cb5658036cf29228d8cff1d46dfcae41057a95f191691ea82201b2'
    assert sha(current) == '8b22e9abf062678cdb77ce14caf61d92b8a8123f75449e53073757e773bed2ff'
    assert sha(source) == '07e241427bd467cae8f2c0047643cfc51cf427e1e57757ca9de07ab0fbf05f93'
    old, new, original = load(parent), load(current), load(source)
    old_worlds = {w['world_id']: w for w in old['worlds']}
    new_worlds = {w['world_id']: w for w in new['worlds']}
    assert all(new_worlds[wid] == w for wid, w in old_worlds.items())
    extra = {wid: w for wid, w in new_worlds.items() if wid not in old_worlds}
    assert len(extra) == 58
    groups = {w['source_world']['template_group_id'] for w in old_worlds.values()}
    split = load(OUT / 'root_frozen_split.json')
    group_split = {w['template_group_id']: w['partition'] for w in split['worlds']}
    diagnostic_rows = [c for c in original['cases'] if c['role'] in ('counterfactual', 'paraphrase')]
    assert len(diagnostic_rows) == 1440 and all(c['variant'] is None for c in diagnostic_rows)
    diagnostics = {(c['world_id'], c['role']): c for c in diagnostic_rows}
    assert len(diagnostics) == 1440
    cases = []
    for raw in new['cases']:
        if raw['world_id'] not in extra:
            continue
        c = copy.deepcopy(raw)
        w = extra[c['world_id']]
        sw = w['source_world']
        pair = w[c['role']]
        assert c['question'] == pair['question'] and c['answer_spec'] == pair['answer_spec']
        c.update(variant=0, analysis_split='additional_transfer',
                 template_group_id=sw['template_group_id'], context_family_id=sw['context_family_id'])
        c['semantic_anchors'] = anchors(c['question'], sw['query'], sw['facts'], sw['fact_roles'],
                                      pair.get('fact_spans') if c['role'] == 'trap' else None,
                                      sw['cue_fact_index'])
        cases.append(c)
    for wid, w in extra.items():
        sw = w['source_world']
        for role in ('counterfactual', 'paraphrase'):
            c = copy.deepcopy(diagnostics[(wid, role)])
            c['source_case_id'] = c['case_id']
            c['source_variant'] = c['variant']
            c['case_id'] = wid + '__v042_transfer_original_' + role
            c.update(variant=0, analysis_split='additional_transfer',
                     template_group_id=sw['template_group_id'], context_family_id=sw['context_family_id'],
                     diagnostic_scope='Unique original source CF/P, source_variant=None; not revised-syntax control.')
            facts = sw['cf_facts'] if role == 'counterfactual' else sw['facts']
            query = sw['cf_query'] if role == 'counterfactual' else sw['query']
            c['semantic_anchors'] = anchors(c['question'], query, facts, sw['fact_roles'], None, sw['cue_fact_index'])
            cases.append(c)
    assert len(cases) == len({c['case_id'] for c in cases}) == 232
    assert collections.Counter(c['role'] for c in cases) == {r: 58 for r in ('control', 'trap', 'counterfactual', 'paraphrase')}
    world_info = []
    for wid, w in extra.items():
        sw = w['source_world']
        group = sw['template_group_id']
        world_info.append({'world_id': wid, 'family': w['family'], 'template_group_id': group,
                           'group_in_main161': group in groups,
                           'main_group_split': group_split.get(group),
                           'source_previously_exposed': True})
    panel = {'name': 'CT-OR Clear v0.4.2 additional58 frozen-policy transfer, local locked',
             'source_version': '0.4.2-dev', 'source_sha256': sha(current),
             'main161_source_sha256': sha(parent), 'diagnostic_source_sha256': sha(source),
             'evaluation_gate': {'root_release': False, 'audit_release': False,
                                 'frozen_policy_sha256': None,
                                 'no_feature_selection_or_dose_tuning_on_this_panel': True},
             'interpretation': 'Previously exposed source720 worlds; extra worlds relative to main161. This is not fresh-world generalization. Apply frozen main policy, identity for unsupported families.',
             'world_metadata': world_info,
             'worlds': [copy.deepcopy(w['source_world']) for w in extra.values()], 'cases': cases}
    destination = OUT / 'locked_additional_transfer_dataset.json'
    assert not destination.exists(), 'Refuse to overwrite a frozen transfer panel'
    destination.write_text(json.dumps(panel, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    receipt = {'dataset_file': str(destination.relative_to(ROOT)), 'dataset_sha256': sha(destination),
               'worlds': 58, 'cases': 232, 'family_counts': dict(collections.Counter(w['family'] for w in extra.values())),
               'extra_template_groups': len({w['template_group_id'] for w in world_info}),
               'template_groups_absent_from_main161': sorted({w['template_group_id'] for w in world_info if not w['group_in_main161']}),
               'source_previously_exposed': True, 'inference_generated': 0,
               'release_requires_frozen_policy_and_independent_root_audit_GO': True}
    receipt_path = OUT / 'additional_transfer_lock_receipt.json'
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
