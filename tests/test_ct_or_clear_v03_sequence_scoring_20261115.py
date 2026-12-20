"""Offline contracts for the actual Qwen Native scorer/editor; no torch/model/GPU.

The NumPy tensor shim only supplies arithmetic used by the production functions.
The independent autoregressive probability table is the scoring oracle. Run:
python -m unittest discover -s tests -p test_ct_or_clear_v03_sequence_scoring_20261115.py -v
"""
from __future__ import annotations
import contextlib
import ast
import importlib.util
import collections
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
import zipfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / 'experiments/jobs/ct_or_clear_v03_qwen_native_20261115.py'
spec = importlib.util.spec_from_file_location('clear_v03_native_under_test', WORKER)
NATIVE = importlib.util.module_from_spec(spec)
spec.loader.exec_module(NATIVE)


class Array(np.ndarray):
    def float(self):
        return self.astype(np.float64).view(Array)

    def clone(self):
        return self.copy().view(Array)

    def to(self, dtype=None, **_):
        return self.astype(dtype or self.dtype).view(Array)

    def gather(self, dim, index):
        return np.take_along_axis(self, np.asarray(index), axis=dim).view(Array)


def arr(value, dtype=None):
    return np.asarray(value, dtype=dtype).view(Array)


def log_softmax(value, axis=-1):
    value = np.asarray(value, dtype=float)
    shifted = value - value.max(axis=axis, keepdims=True)
    return (shifted - np.log(np.exp(shifted).sum(axis=axis, keepdims=True))).view(Array)


class FakeTorch:
    Tensor = Array
    float32 = np.float64
    tensor = staticmethod(lambda value, **_: arr(value))
    as_tensor = staticmethod(lambda value, dtype=None, **_: arr(value, dtype))
    ones_like = staticmethod(lambda value: np.ones_like(value).view(Array))
    log_softmax = staticmethod(log_softmax)
    inference_mode = staticmethod(contextlib.nullcontext)


class HookBlock:
    def __init__(self):
        self.hooks = []

    def register_forward_hook(self, hook):
        self.hooks.append(hook)
        return SimpleNamespace(remove=lambda: self.hooks.remove(hook))

    def apply(self, h):
        for hook in tuple(self.hooks):
            h = hook(self, (), h)
        return h


class Tokenizer:
    eos_token_id = 0

    def __init__(self, answers):
        self.answers = answers

    def encode(self, text, **_):
        return list(self.answers[text])


class AutoregressiveFixture:
    """A causal next-token distribution with a deliberately shared FINAL prefix."""
    def __init__(self, prompt, answers, blocks, poison_prompt=False):
        self.prompt, self.answers, self.blocks = prompt, answers, blocks
        self.poison_prompt = poison_prompt
        self.vocab = 24
        self.nexts = {}
        for rank, answer in enumerate(answers):
            for i, token in enumerate(answer):
                # Identical prefixes use identical logits, even across answers.
                self.nexts.setdefault(tuple(answer[:i]), {})[token] = 3.0 - rank

    def distribution(self, prefix):
        logits = np.full(self.vocab, -2.0)
        for token, weight in self.nexts.get(tuple(prefix), {}).items():
            logits[token] = weight
        return logits

    def __call__(self, input_ids, **_):
        ids = np.asarray(input_ids)[0].tolist()
        logits = np.zeros((1, len(ids), self.vocab))
        for i in range(len(ids)):
            if i < len(self.prompt) - 1:
                logits[0, i, :] = (np.arange(self.vocab) * 100 if self.poison_prompt else 0)
            else:
                prefix = ids[len(self.prompt):i + 1]
                logits[0, i, :] = self.distribution(prefix)
        h = arr(logits)
        for block in self.blocks:
            h = block.apply(h)
        return SimpleNamespace(logits=h)

    def oracle_score(self, answer):
        # This oracle never indexes the worker's full input/logit tensor.
        total = 0.0
        for i, token in enumerate(answer):
            total += float(log_softmax(self.distribution(answer[:i]))[token])
        return total


def fixture(gold_tokens, lure_tokens, *, poison_prompt=False, kind='number'):
    prompt = {'input_ids': [20, 21, 22, 23], 'positions': [1, 3]}
    if kind == 'set':
        answer_spec = {'kind': 'set', 'gold': ['A1', 'D1'], 'lure': ['A1', 'C1']}
    else:
        answer_spec = {'kind': 'number', 'gold': '1/3', 'lure': '1/2'}
    gold, lure = [10, 11] + gold_tokens + [0], [10, 11] + lure_tokens + [0]
    native = object.__new__(NATIVE.Native)
    native.torch, native.blocks = FakeTorch, [HookBlock()]
    native.prompt = lambda _: prompt
    native.tok = Tokenizer({'FINAL: ' + NATIVE.canonical(answer_spec, 'gold'): gold[:-1],
                            'FINAL: ' + NATIVE.canonical(answer_spec, 'lure'): lure[:-1]})
    native.model = AutoregressiveFixture(prompt['input_ids'], [gold, lure], native.blocks, poison_prompt)
    return native, {'answer_spec': answer_spec}, prompt, gold, lure


class WholeAnswerScoring(unittest.TestCase):
    def check_pair(self, gold, lure, kind='number'):
        n, c, _, g, l = fixture(gold, lure, kind=kind)
        result = n.score(c)
        self.assertAlmostEqual(result['scores']['gold'], n.model.oracle_score(g), places=11)
        self.assertAlmostEqual(result['scores']['lure'], n.model.oracle_score(l), places=11)
        self.assertAlmostEqual(result['margin'], n.model.oracle_score(g) - n.model.oracle_score(l), places=11)
        self.assertNotAlmostEqual(result['margin'], 0.0)
        # The old first-token-only diagnostic would return exactly zero here.
        self.assertEqual(g[0], l[0])
        self.assertEqual(n.model.distribution([])[g[0]], n.model.distribution([])[l[0]])

    def test_shared_first_token_integer(self):
        self.check_pair([1, 2], [1, 3])

    def test_shared_first_token_fraction(self):
        self.check_pair([1, 4, 3], [1, 4, 2])

    def test_shared_first_token_set(self):
        self.check_pair([1, 7, 8, 3], [1, 7, 8, 2], kind='set')

    def test_only_response_positions_scored(self):
        n, c, _, _, _ = fixture([1, 4, 3], [1, 4, 2])
        poisoned, pc, _, _, _ = fixture([1, 4, 3], [1, 4, 2], poison_prompt=True)
        self.assertEqual(n.score(c), poisoned.score(pc))

    def test_length_not_normalized_and_eot_included(self):
        n, c, _, g, l = fixture([1], [1, 4, 2])
        result = n.score(c)
        self.assertEqual(result['lengths'], {'gold': len(g), 'lure': len(l)})
        self.assertAlmostEqual(result['scores']['gold'], n.model.oracle_score(g))
        self.assertAlmostEqual(result['scores']['lure'], n.model.oracle_score(l))
        self.assertNotAlmostEqual(result['margin'], n.model.oracle_score(g) / len(g) - n.model.oracle_score(l) / len(l))

    def test_final_layer_prefill_shared_prefix_cancels(self):
        n, c, _, _, _ = fixture([1, 4, 3], [1, 4, 2])
        before = n.score(c)
        delta = np.zeros(n.model.vocab); delta[10] = 8.0
        after = n.score(c, layer=0, delta=delta, mode='prefill')
        self.assertNotAlmostEqual(before['scores']['gold'], after['scores']['gold'])
        self.assertAlmostEqual(before['margin'], after['margin'], places=11)
        self.assertEqual(n.blocks[0].hooks, [])

    def test_continuation_intervention_can_change_later_answer(self):
        n, c, _, _, _ = fixture([1, 4, 3], [1, 4, 2])
        before = n.score(c)
        delta = np.zeros(n.model.vocab); delta[3], delta[2] = 2.0, -2.0
        after = n.score(c, layer=0, delta=delta, mode='continuation')
        self.assertGreater(after['margin'], before['margin'])
        self.assertEqual(n.blocks[0].hooks, [])


class EditorContract(unittest.TestCase):
    def test_full_teacherforce_edits_original_anchor_only(self):
        n, _, p, _, _ = fixture([1], [2]); diag = {}
        handle = n.editor(p, 0, [1, 2], diag=diag)
        try:
            before = arr(np.zeros((1, len(p['input_ids']) + 6, 2)))
            result = n.blocks[0].apply(before)
            changed = np.flatnonzero(np.any(result[0] != before[0], axis=-1)).tolist()
            self.assertEqual(changed, [p['positions'][1]])
            self.assertEqual(diag['edited_positions'], 1)
        finally:
            handle.remove()

    def test_prefill_once_then_never_decode_or_second_prefill(self):
        n, _, p, _, _ = fixture([1], [2]); diag = {}
        handle = n.editor(p, 0, [1, 2], diag=diag)
        try:
            full = arr(np.zeros((1, len(p['input_ids']), 2)))
            first = n.blocks[0].apply(full)
            self.assertGreater(float(np.abs(first).sum()), 0)
            self.assertTrue(np.array_equal(n.blocks[0].apply(arr(np.zeros((1, 1, 2)))), np.zeros((1, 1, 2))))
            # A second full prefill may be ignored or rejected; it must not edit.
            try:
                repeated = n.blocks[0].apply(full)
            except AssertionError:
                pass
            else:
                self.assertTrue(np.array_equal(repeated, full))
            self.assertEqual(diag['edited_positions'], 1)
        finally:
            handle.remove()

    def test_earlier_final_layer_token_has_no_later_effect(self):
        n, _, p, _, _ = fixture([1], [2]); diag = {}
        handle = n.editor(p, 0, [1, 2], anchor=0, diag=diag)
        try:
            full = arr(np.zeros((1, len(p['input_ids']) + 4, 2)))
            changed = n.blocks[0].apply(full)
            # Final-layer tokenwise readout sees only the corresponding position.
            readout = np.array([[1.0, 2.0], [3.0, 4.0]])
            self.assertTrue(np.array_equal(changed[0, -1] @ readout, full[0, -1] @ readout))
            self.assertFalse(np.array_equal(changed[0, p['positions'][0]] @ readout, full[0, p['positions'][0]] @ readout))
        finally:
            handle.remove()


class FrozenDataProtocol(unittest.TestCase):
    def test_discovery_bundle_and_context_split(self):
        study = ROOT / 'results/ct_or_clear_v03_qwen_sae_20261115'
        workspace = ROOT / '_workspace/ct_or_clear_v03_qwen_sae_20261115'
        strict = (study / 'strict/baseline_plan.json').exists()
        if not strict and not (study / 'baseline_plan.json').exists():
            self.skipTest('Requires archived v0.3 discovery run and its frozen worker')
        plan = json.loads((study / ('strict/baseline_plan.json' if strict else 'baseline_plan.json')).read_text('utf-8'))
        bundle = workspace / ('strict_bundle' if strict else 'bundle')
        data = json.loads((bundle / 'dataset.json').read_text('utf-8'))
        self.assertEqual(hashlib.sha256((bundle / 'dataset.json').read_bytes()).hexdigest(), plan['dataset_sha256'])
        self.assertEqual(hashlib.sha256(WORKER.read_bytes()).hexdigest(), plan['worker_sha256'])
        self.assertEqual((bundle / 'worker.py').read_bytes(), WORKER.read_bytes())
        self.assertEqual(len(data['worlds']), 480)
        self.assertTrue(all(c['partition'] == 'new_discovery' for c in data['cases']))
        self.assertEqual(collections.Counter(plan['world_splits'].values()), {'train': 360, 'validation': 120})
        for family, groups in plan['context_splits'].items():
            self.assertEqual((len(groups['train']), len(groups['validation'])), (3, 1))
            self.assertFalse(set(groups['train']) & set(groups['validation']))
            for w in data['worlds']:
                if w['family'] == family:
                    expected = 'train' if w['context_family_id'] in groups['train'] else 'validation'
                    self.assertEqual(plan['world_splits'][w['world_id']], expected)

    def test_strict_main_and_preserved_pilot_are_separate(self):
        study = ROOT / 'results/ct_or_clear_v03_qwen_sae_20261115'
        strict_file = study / 'strict/baseline_plan.json'
        if not strict_file.exists():
            self.skipTest('Strict-stage amendment not yet frozen')
        plan = json.loads(strict_file.read_text('utf-8'))
        amendment = json.loads((study / 'causal_design_amendment2_strict.json').read_text('utf-8'))
        self.assertEqual(hashlib.sha256(strict_file.read_bytes()).hexdigest(), amendment['strict_baseline_plan_sha256'])
        self.assertEqual(plan['system'], 'Answer using the supplied records and rules. Return only FINAL: followed by the requested number, name, or comma-separated labels. Do not include an explanation.')
        pilot = study / 'pilot_snapshot.zip'
        self.assertEqual(hashlib.sha256(pilot.read_bytes()).hexdigest(), plan['pilot_snapshot_sha256'])
        with zipfile.ZipFile(pilot) as archive:
            names = archive.namelist()
            states = [n for n in names if '/states/' in n and n.endswith('.npz')]
            rows = [json.loads(line) for n in names if n.endswith('/baseline.jsonl')
                    for line in archive.read(n).decode().splitlines() if line]
        self.assertEqual(len(rows), 32)
        self.assertEqual(len(states), 32)
        self.assertEqual(len({r['case_id'] for r in rows}), 32)

    def test_grader_parity_for_bank_and_final_formats(self):
        from scripts import run_ct_or_clear_v03_frontier_20261115 as F
        F.bind()
        data = json.loads(F.DATA.read_text('utf-8'))
        for c in data['cases']:
            answer_spec = c['answer_spec']
            for role, expected in [('gold', 'correct'), ('lure', 'lure')]:
                value = NATIVE.canonical(answer_spec, role)
                for response in ('FINAL: ' + value, '**FINAL:** **' + value + '**'):
                    self.assertEqual(NATIVE.grade(answer_spec, response)['outcome'], expected)
                    self.assertEqual(NATIVE.grade(answer_spec, response)['outcome'], F.E.grade(answer_spec, response, 'stop')['outcome'])
                # Unmarked prose can be unresolved/incorrect for entity/set
                # normalizers; parity does not claim a semantic prose parser.
                response = 'Answer follows.\n' + value
                self.assertEqual(NATIVE.grade(answer_spec, response)['outcome'], F.E.grade(answer_spec, response, 'stop')['outcome'])


class CausalVectorDataflow(unittest.TestCase):
    def test_actual_train_contrast_expressions_ignore_withheld_codes(self):
        path = ROOT / 'experiments/jobs/ct_or_clear_v03_qwen_causal_20261115.py'
        if not path.exists():
            self.skipTest('Causal worker not yet written')
        tree = ast.parse(path.read_text('utf-8'))
        assignments = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)]

        def expression(name, value_type=None):
            nodes = [n for n in assignments if any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
            if value_type is not None:
                nodes = [n for n in nodes if isinstance(n.value, value_type)]
            self.assertEqual(len(nodes), 1, name)
            return compile(ast.Expression(nodes[0].value), str(path), 'eval')

        train_node = [n for n in assignments if any(isinstance(t, ast.Subscript)
                      and isinstance(t.value, ast.Name) and t.value.id == 'train_tsp' for t in n.targets)]
        self.assertEqual(len(train_node), 1)
        train_expr = compile(ast.Expression(train_node[0].value), str(path), 'eval')
        splits = {'t0': 'train', 't1': 'train', 'v': 'validation', 'h': 'holdout',
                  'n0': 'train', 'nv': 'validation', 'nh': 'holdout'}
        worlds = [{'world_id': wid, 'family': 'family', 'gold': 'private'} for wid in splits]
        tsp = worlds[:4]
        lookup = {wid: {r: wid + '_' + r for r in ['control', 'trap']} for wid in splits}

        class TrainOnlyCodes(dict):
            def __getitem__(self, key):
                if key.split('_')[0] not in {'t0', 't1', 'n0'}:
                    raise AssertionError('Vector construction accessed withheld code: ' + key)
                return super().__getitem__(key)

        codes = TrainOnlyCodes({
            't0_control': np.array([4., 3.]), 't0_trap': np.array([1., 2.]),
            't1_control': np.array([5., 4.]), 't1_trap': np.array([2., 1.]),
            'n0_control': np.array([2., 2.]), 'n0_trap': np.array([1., 1.]),
        })
        pairs = {wid: {role: {'valid': True, 'grade': {'outcome': 'correct'
                         if role == 'control' or wid.startswith('n') else 'lure'}}
                       for role in ['control', 'trap']} for wid in splits}
        env = {'np': np, 'plan': {'world_splits': splits}, 'family': 'family',
               'worlds': worlds, 'tsp': tsp, 'split': 'train', 'pairs': pairs,
               'correct': lambda row: row['valid'] and row['grade']['outcome'] == 'correct',
               'case_lookup': lookup, 'zs': codes, 'decoder_norm': np.array([2., 3.])}
        env['train'] = eval(train_expr, env)
        env['controls'] = eval(expression('pool', ast.ListComp), env)
        self.assertEqual([w['world_id'] for w in env['train']], ['t0', 't1'])
        self.assertEqual([w['world_id'] for w in env['controls']], ['n0'])
        env['mu'] = eval(expression('mu'), env)
        env['nonmu'] = eval(expression('nonmu'), env)
        np.testing.assert_allclose(env['mu'], [3., 2.])
        np.testing.assert_allclose(env['nonmu'], [1., 1.])
        np.testing.assert_allclose(eval(expression('assoc'), env), [4., 3.])
        # Alter all labels and leave withheld code access guarded. Train means
        # remain activation-derived; ranking uses a distinct non-TSP contrast.
        for world in worlds:
            world['gold'] = 'changed secret'
        np.testing.assert_array_equal(eval(expression('mu'), env), [3., 2.])


def assert_vector_ignores_nontrain(builder):
    """Adapter contract for the forthcoming vector builder, not a claimed pass.

    builder(records) must return the train-only mean C-minus-T vector. This
    adversarial fixture changes nontrain activations/gold and a train gold label.
    It is available for an actual causal-worker adapter when that function exists.
    """
    rows = [
        {'split': 'train', 'control': np.array([3., 4.]), 'trap': np.array([1., 1.]), 'gold': 'A'},
        {'split': 'train', 'control': np.array([5., 2.]), 'trap': np.array([1., 1.]), 'gold': 'B'},
        {'split': 'validation', 'control': np.array([900., 900.]), 'trap': np.array([-900., -900.]), 'gold': 'secret'},
        {'split': 'holdout', 'control': np.array([999., 999.]), 'trap': np.array([-999., -999.]), 'gold': 'secret'},
    ]
    before = np.asarray(builder(rows))
    changed = [dict(r) for r in rows]
    for row in changed:
        row['gold'] = 'unrelated'
        if row['split'] != 'train':
            row['control'], row['trap'] = row['trap'], row['control']
    after = np.asarray(builder(changed))
    np.testing.assert_allclose(before, [3., 2.])
    np.testing.assert_array_equal(before, after)


if __name__ == '__main__':
    unittest.main()
