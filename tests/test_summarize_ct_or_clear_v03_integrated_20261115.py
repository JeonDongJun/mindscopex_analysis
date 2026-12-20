"""Aggregation contracts: no model/API/GPU, no actual final outcomes fabricated."""
from pathlib import Path
import contextlib, importlib.util, io, json, tempfile, unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('integrated_summary_under_test',ROOT/'scripts/summarize_ct_or_clear_v03_integrated_20261115.py')
M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)


def fixture():
    study=object.__new__(M.Study)
    worlds=[];cases=[]
    for i in range(720):
        partition='new_discovery'if i<480 else'new_template_holdout'
        world={'world_id':f'toy{i:03d}','family':f'type{i%12:02d}','partition':partition,
               'original_metadata':{'facts':['Exact original text.'],'CF_definition':'retained metadata'}}
        worlds.append(world)
        roles=['control','trap']+(['counterfactual']if i>=480 else[])
        for role in roles:
            cid=world['world_id']+('__counterfactual'if role=='counterfactual'else'__v0_'+role)
            cases.append({'case_id':cid,'world_id':world['world_id'],'family':world['family'],'partition':partition,
                          'role':role,'variant':None if role=='counterfactual'else 0,'question':'Exact original question '+cid,
                          'answer_spec':{'kind':'number','gold':'1','lure':'0'}})
    study.bank={'name':'Synthetic contract fixture','version':'fixture','families':[f'type{i:02d}'for i in range(12)],'worlds':worlds,'cases':cases}
    study.worlds={w['world_id']:w for w in worlds};study.cases={c['case_id']:c for c in cases}
    study.model_ids={m:m for m in M.API_MODELS}|{'27b':'Qwen/Qwen3.5-27B','9b':'Qwen/Qwen3.5-9B'}
    study.api_plan={'system':'Fixture API system','sampling':'Fixture provider defaults'}
    study.native_plan={'system':M.STRICT_SYSTEM,'models':{k:{'id':study.model_ids[k],'revision':'fixture'}for k in M.NATIVE_MODELS}}
    study.api_root=ROOT/'results/ct_or_clear_v03_protocol_audit_20261115/nonexistent_fixture_API'
    study.sources={};study.pending=[];study.records={}
    study.coverage=[{'model_key':model,'partition':part,'complete':True}for model in M.API_MODELS+M.NATIVE_MODELS for part in M.PARTITIONS]
    true_hits={(M.API_MODELS[0],'toy000'),(M.API_MODELS[1],'toy000'),('27b','toy000'),('9b','toy001')}
    for model in M.API_MODELS+M.NATIVE_MODELS:
        for c in cases:
            if model in M.API_MODELS and c['role']=='counterfactual':continue
            outcome='lure'if c['role']=='trap'and(model,c['world_id'])in true_hits else'correct'
            if c['world_id']=='toy002'and model==M.API_MODELS[2]:outcome='lure'if c['role']=='trap'else'other_incorrect'
            if c['world_id']=='toy003'and model=='27b':outcome='lure'if c['role']=='trap'else'other_incorrect'
            valid=not(c['world_id']=='toy004'and model==M.API_MODELS[0]and c['role']=='trap')
            if not valid:outcome='lure'
            row=dict(c,model=model,response='FINAL: '+('0'if outcome=='lure'else'1'),grade={'outcome':outcome},generated_ids=[1])
            study.records[model,c['partition'],c['case_id']]={'model_key':model,'partition':c['partition'],
                'case_id':c['case_id'],'world_id':c['world_id'],'family':c['family'],'role':c['role'],
                'valid':valid,'outcome':outcome,'row':row,'source':{'path':'synthetic fixture only','sha256':'fixture','line':1}}
    study.load=lambda:study
    return study


class IntegratedCounts(unittest.TestCase):
    def test_same_model_and_valid_pair_required(self):
        study=fixture()
        self.assertEqual(study.count(M.API_MODELS[2])['trap_lure'],1)
        self.assertEqual(study.count(M.API_MODELS[2])['TSP'],0)
        self.assertEqual(study.count(M.API_MODELS[0])['TSP'],1)
        self.assertEqual(study.count(M.API_MODELS[0])['trap_invalid'],1)
        # Another model's correct control cannot rescue27B's wrong control.
        pair=next(p for p in study.pairs('27b')if p[0]['world_id']=='toy003')
        self.assertFalse(study.is_tsp(pair[1],pair[2]))

    def test_unique_worlds_model_worlds_and_exact_copy(self):
        study=fixture();counts,types,overlap,subset=M.summarize(study)
        self.assertEqual((len(counts),len(types)),(18,216))
        all720=overlap['by_partition']['all720']
        self.assertEqual(all720['unique_TSP_any_of_6'],2)
        self.assertEqual(all720['TSP_model_worlds'],4)
        self.assertEqual(all720['API_native_intersection'],1)
        self.assertEqual(subset['counts']['unique_worlds'],2)
        self.assertEqual(subset['counts']['original_v0_C_T_forms'],4)
        self.assertEqual(len(subset['observations']),4)
        for world in subset['worlds']:self.assertEqual(world,study.worlds[world['world_id']])
        for case in subset['cases']:self.assertEqual(case,study.cases[case['case_id']])
        subset['cases'][0]['question']='Changed output copy'
        self.assertNotEqual(subset['cases'][0]['question'],study.cases[subset['cases'][0]['case_id']]['question'])
        self.assertTrue(subset['not_a_formal_dataset_version'])

    def test_missing_stage_never_exports_final_or_becomes_zero(self):
        study=fixture();study.coverage[-1]['complete']=False
        with self.assertRaises(M.IntegrityError):M.summarize(study)
        scratch=ROOT/'results/ct_or_clear_v03_protocol_audit_20261115/aggregation_tests';scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch)as directory:
            output=Path(directory).resolve();self.assertTrue(output.is_relative_to(scratch.resolve()))
            with patch.object(M,'Study',return_value=study),contextlib.redirect_stdout(io.StringIO()):
                code=M.main(['--output',str(output)])
            self.assertEqual(code,2)
            for name in M.EXPORTS:self.assertFalse((output/name).exists())
            ready=json.loads((output/'all720_readiness.json').read_text('utf-8'))
            self.assertEqual(ready['status'],'incomplete')
            self.assertEqual(len(ready['counts_for_completed_stages_only']),11)
            self.assertFalse(any(x['model_key']=='9b'and x['partition']=='new_template_holdout'for x in ready['counts_for_completed_stages_only']))


if __name__=='__main__':unittest.main()
