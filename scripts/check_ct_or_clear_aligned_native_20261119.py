"""Model-free prefix/roundoff/source-contract checks for the aligned worker."""
from pathlib import Path
import ast,hashlib,json,py_compile,sys
ROOT=Path(__file__).resolve().parents[1]
B=ROOT/'_workspace/ct_or_clear_9b_aligned_sae_20261119/bundle'
functions={}
tree=ast.parse((B/'aligned_native.py').read_text(encoding='utf8'))
body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='advance_prefix']
exec(compile(ast.Module(body=body,type_ignores=[]),'native_gate','exec'),functions)
gate=functions['advance_prefix'];checks=[]
for name,sequence,expected in [
 ('natural_space',['FINAL','FINAL:','FINAL: ','FINAL: 12'],['not_open','not_open','open','open']),
 ('no_future_content_gate',['FINAL:12','FINAL:12x'],['not_open','not_open']),
 ('merged_content_missed',['FINAL: 12','FINAL: 123'],['missed_boundary','missed_boundary']),
 ('extra_space_missed',['FINAL:  ','FINAL:  12'],['missed_boundary','missed_boundary']),
 ('absent',['Answer:','Answer: 12'],['not_open','not_open'])]:
    previous='not_open';actual=[]
    for text in sequence:previous=gate(previous,text);actual.append(previous)
    assert actual==expected,(name,actual,expected)
    checks.append({'name':name,'observed_prefixes':sequence,'actual':actual,'PASS':True})
files=['aligned_native.py','sae_tools.py','common.py','stage_one.py','stage_two.py','panel_stages.py','worker.py']
for name in files:py_compile.compile(str(B/name),doraise=True)
for name in ('stage_one.py','stage_two.py','panel_stages.py'):
    t=ast.parse((B/name).read_text(encoding='utf8'))
    for node in ast.walk(t):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='n':
            assert node.func.attr not in ('generate','score','editor'),(name,node.func.attr)
result={'all_checks_PASS':True,'model_or_GPU_calls':0,'pure_prefix_cases':checks,
    'syntax_checked':files,'legacy_generation_score_editor_calls':0,
    'source_sha256':{name:hashlib.sha256((B/name).read_bytes()).hexdigest() for name in files}}
out=ROOT/'results/ct_or_clear_9b_aligned_sae_20261119/native_pure_QA.json'
out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
print(json.dumps({'PASS':True,'model_calls':0,'compiled':len(files),'prefix_cases':len(checks)}))
