"""Bounded end-to-end holdout protocol tests with fake Native, no torch/GPU/API."""
from pathlib import Path
from types import ModuleType, SimpleNamespace
import hashlib, importlib.util, json, sys, tempfile, unittest
from unittest.mock import patch
import numpy as np  # Load extension modules before patch.dict restores sys.modules.

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'experiments/jobs/ct_or_clear_v03_qwen_holdout_20261115.py'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def append(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(value)+'\n')


class FakeNative:
    loads = []
    calls = []

    def __init__(self, key, plan, status):
        self.key, self.plan, self.blocks, self.prompts = key, plan, [], {}
        self.loads.append(key)

    def generate(self, case, capture=False, **edit):
        self.calls.append((self.key, case['case_id'], edit))
        assert not edit, 'Null policy must never execute an intervention'
        lure = case['role'] == 'trap' and case['world_id'] == 'holdout000'
        result = dict(case)
        result.update(model=self.key, response='B' if lure else 'A',
                      generated_ids=[2 if lure else 1],
                      grade={'outcome': 'lure' if lure else 'correct'},
                      valid=True, truncated=False, edit={})
        state = np.zeros((self.plan['models'][self.key]['num_hidden_layers'],2,
                          self.plan['models'][self.key]['hidden_size']), dtype=np.uint16) if capture else None
        return result, state

    def close(self):
        pass


class HoldoutProtocol(unittest.TestCase):
    def setUp(self):
        scratch = ROOT/'results/ct_or_clear_v03_protocol_audit_20261115/toy_holdout_tests'
        scratch.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch)
        self.root = Path(self.temp.name).resolve()
        assert self.root.is_relative_to(scratch.resolve())
        self.addCleanup(self.temp.cleanup)
        FakeNative.loads, FakeNative.calls = [], []
        fakeworker = ModuleType('worker')
        fakeworker.Native, fakeworker.read, fakeworker.sha = FakeNative, read, sha
        fakeworker.dump, fakeworker.append = dump, append
        faketorch = ModuleType('torch')
        faketorch.cuda = SimpleNamespace(empty_cache=lambda: None)
        self.modules = patch.dict(sys.modules, {'worker': fakeworker, 'torch': faketorch})
        self.modules.start(); self.addCleanup(self.modules.stop)
        spec = importlib.util.spec_from_file_location('holdout_under_test', SOURCE)
        self.module = importlib.util.module_from_spec(spec); spec.loader.exec_module(self.module)
        self.module.ROOT = self.root
        (self.root/'worker.py').write_text('offline fake worker marker', encoding='utf-8')
        discovery = {'worlds': [{'world_id':'discovery000','partition':'new_discovery'}], 'cases':[]}
        dump(self.root/'dataset.json', discovery)
        worlds = [{'world_id':f'holdout{i:03d}', 'family':f'family{i//20:02d}',
                   'partition':'new_template_holdout'} for i in range(240)]
        cases = []
        for world in worlds:
            for role in ['control','trap','counterfactual']:
                cases.append(dict(world, case_id=world['world_id']+'_'+role,
                                  role=role, variant=None if role=='counterfactual' else 0,
                                  question='Synthetic protocol fixture only.',
                                  answer_spec={'kind':'entity','gold':'A','lure':'B'}))
        banksha = '07e241427bd467cae8f2c0047643cfc51cf427e1e57757ca9de07ab0fbf05f93'
        dump(self.root/'holdout_dataset.json', {'worlds':worlds,'cases':cases,
             'source_sha256':banksha,'source_dataset_sha256':banksha})
        plan = {'model_order':['27b','9b'], 'models':{k:{'hidden_size':2,'num_hidden_layers':64 if k=='27b' else 32}for k in ['27b','9b']},
                'worker_sha256':sha(self.root/'worker.py'), 'dataset_sha256':sha(self.root/'dataset.json'),
                'source_dataset_sha256':banksha, 'max_new_tokens':64}
        dump(self.root/'baseline_plan.json', plan)
        policies = {k:{'model':k,'identity':True,'selected':[],'uses_holdout':False}for k in plan['model_order']}
        for key, policy in policies.items():
            dump(self.root/'causal'/key/'frozen_policy.json', policy)
        joint = {'policies':policies, 'model_policy_hashes':{k:sha(self.root/'causal'/k/'frozen_policy.json')for k in policies},
                 'all_selection_complete':True,'uses_holdout':False,'holdout_generation_authorized':False,
                 'strict_baseline_plan_sha256':sha(self.root/'baseline_plan.json')}
        dump(self.root/'causal/joint_frozen_policy.json', joint)
        combined = {'native_joint_policy_sha256':sha(self.root/'causal/joint_frozen_policy.json'),
                    'native_joint_policy':joint,'dataset_sha256':banksha}
        dump(self.root/'combined_frozen_policy.json', combined)
        original_release = {'released':True,'dataset_sha256':banksha,
                            'policy_sha256':sha(self.root/'combined_frozen_policy.json'),
                            'native_joint_policy_sha256':sha(self.root/'causal/joint_frozen_policy.json'),
                            'strict_baseline_plan_sha256':sha(self.root/'baseline_plan.json')}
        dump(self.root/'root_holdout_release.json', original_release)
        release = {'authorized':True,'root_receipt_observed_before_holdout_generation':True,
                   'joint_policy_sha256':sha(self.root/'causal/joint_frozen_policy.json'),
                   'source_dataset_sha256':banksha,'holdout_dataset_sha256':sha(self.root/'holdout_dataset.json'),
                   'root_receipt_sha256':sha(self.root/'root_holdout_release.json'),
                   'combined_manifest_sha256':sha(self.root/'combined_frozen_policy.json')}
        dump(self.root/'holdout_release.json', release)
        test = {'worker_sha256':sha(SOURCE),'strict_baseline_plan_sha256':sha(self.root/'baseline_plan.json'),
                'joint_policy_sha256':release['joint_policy_sha256'],
                'holdout_dataset_sha256':sha(self.root/'holdout_dataset.json'),
                'release_sha256':sha(self.root/'holdout_release.json'),
                'root_release_sha256':sha(self.root/'holdout_release.json'),
                'original_root_receipt_sha256':sha(self.root/'root_holdout_release.json'),
                'combined_manifest_sha256':sha(self.root/'combined_frozen_policy.json')}
        dump(self.root/'holdout_plan.json', test)

    def test_missing_release_rejected_before_native(self):
        (self.root/'holdout_release.json').unlink()
        with self.assertRaises(FileNotFoundError):
            self.module.main()
        self.assertEqual(FakeNative.loads, [])
        self.assertEqual(FakeNative.calls, [])

    def test_unauthorized_release_rejected_before_native(self):
        release = read(self.root/'holdout_release.json'); release['authorized'] = False
        dump(self.root/'holdout_release.json', release)
        test = read(self.root/'holdout_plan.json')
        test.update(release_sha256=sha(self.root/'holdout_release.json'),root_release_sha256=sha(self.root/'holdout_release.json'))
        dump(self.root/'holdout_plan.json', test)
        with self.assertRaises(AssertionError):
            self.module.main()
        self.assertEqual(FakeNative.loads, [])
        self.assertEqual(FakeNative.calls, [])

    def test_null_policy_all_cases_with_zero_actual_steering(self):
        self.module.main()
        self.assertEqual(len(FakeNative.calls), 1440)
        for key in ['27b','9b']:
            result = read(self.root/'holdout'/key/'complete.json')
            self.assertEqual(result['actual_primary_baseline_generations'], 720)
            self.assertEqual(result['actual_primary_SAE_generations'], 0)
            self.assertEqual(result['identity_reused_outputs'], 720)
            self.assertEqual(result['actual_control_generations'], 0)
            self.assertEqual(result['baseline_state_files'], 720)
            self.assertEqual(result['layers_captured'], 64 if key=='27b' else 32)
            self.assertEqual(result['extra_LLM_calls_for_capture'], 0)
            treated = json.loads((self.root/'holdout'/key/'SAE_policy.jsonl').read_text('utf-8').splitlines()[0])
            self.assertFalse(treated['treated_state_captured'])
            self.assertNotIn('state_file', treated)
            with np.load(self.root/treated['baseline_state_file']) as archive:
                state = archive['states']
            self.assertEqual(state.shape, (64 if key=='27b' else 32,2,2))
            self.assertEqual(state.dtype, np.uint16)
            self.assertEqual(result['metrics']['ALL']['baseline_TSP'], 1)
            self.assertEqual(result['metrics']['ALL']['TSP_trap_repaired'], 0)
            for role in ['control','trap','counterfactual']:
                self.assertEqual(result['metrics']['ALL'][role+'_n'], 240)
                self.assertEqual(result['metrics']['ALL'][role+'_damaged_among_baseline_correct'], 0)
        # Completed resume adds no queries and still verifies retained captures.
        self.module.main()
        self.assertEqual(len(FakeNative.calls), 1440)
        self.assertEqual(len(FakeNative.loads), 2)
        first = json.loads((self.root/'holdout/27b/baseline.jsonl').read_text('utf-8').splitlines()[0])
        (self.root/first['state_file']).write_bytes(b'corrupt synthetic capture')
        with self.assertRaises(AssertionError):
            self.module.main()
        self.assertEqual(len(FakeNative.calls), 1440)
        self.assertEqual(len(FakeNative.loads), 2)

    def test_stale_joint_hash_cache_rejected_before_generation(self):
        cache = {'case_id':'holdout000_control','selection_sha256':'stale_joint'}
        append(self.root/'holdout/27b/baseline.jsonl', cache)
        with self.assertRaises(AssertionError):
            self.module.main()
        self.assertEqual(FakeNative.calls, [])


if __name__ == '__main__':
    unittest.main()
