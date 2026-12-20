"""CPU-only causal-prefix boundary checks. Does not import a model worker."""
from pathlib import Path
import ast,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'_workspace/ct_or_clear_9b_small_steering_20261116/bundle/worker.py'
tree=ast.parse(p.read_text(encoding='utf8'))
ns={};exec(compile(ast.Module(body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in ('advance_gate','window_applies')],type_ignores=[]),str(p),'exec'),ns)
advance,applies=ns['advance_gate'],ns['window_applies']
checks=[]
def run(name,prefixes,expected):
    gate='not_open';step=0;actual={w:[] for w in ('content_first1','content_first4','content_all')};states=[]
    for decoded in prefixes:
        gate,step=advance(gate,step,decoded);states.append([gate,step])
        for w in actual:actual[w].append(applies(w,False,gate,step))
    assert actual==expected,(name,actual,expected)
    checks.append({'name':name,'decoded_observed_prefixes':prefixes,'states':states,'actual':actual,'expected':expected,'PASS':True})
run('space_input_predicts_first_answer_not_colon_input',
    ['FINAL','FINAL:','FINAL: ','FINAL: 7','FINAL: 7a','FINAL: 7ab','FINAL: 7abc','FINAL: 7abcd'],
    {'content_first1':[False,False,True,False,False,False,False,False],
     'content_first4':[False,False,True,True,True,True,False,False],
     'content_all':[False,False,True,True,True,True,True,True]})
off={'content_first1':[False,False],'content_first4':[False,False],'content_all':[False,False]}
run('missing_prefix_no_edits',['Answer:','Answer: 7'],off)
run('content_already_inside_first_matching_token_missed',['FINAL: 7','FINAL: 78'],off)
run('extra_whitespace_inside_first_matching_token_is_noncanonical_missed',['FINAL:  ','FINAL:  7'],off)
run('already_open_gate_counts_later_whitespace_step_without_future_look',
    ['FINAL: ','FINAL: \n','FINAL: \n7'],
    {'content_first1':[True,False,False],'content_first4':[True,True,True],'content_all':[True,True,True]})
assert all(not applies(w,True,'open',1) for w in ('content_first1','content_first4','content_all'))
assert applies('original_all',True,'not_open',0) and applies('original_all',False,'missed_boundary',0)
out=ROOT/'results/ct_or_clear_9b_small_steering_20261116/gate_synthetic_QA.json'
data={'worker_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'all_checks_PASS':True,
      'cases':checks,'content_windows_never_edit_prefill':True,'original_mode_preserves_original_scope':True,
      'no_model_or_GPU_calls':True,'gold_lure_or_future_token_not_used':True,
      'EOS_note':'A counted prediction can produce EOS; EOS is classified only after actual generation.'}
out.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps({'all_checks_PASS':True,'sequences':len(checks),'worker_sha256':data['worker_sha256']}))
