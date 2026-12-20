"""Freeze completed independent Qwen evidence; local CPU/file operations only."""
from pathlib import Path
import ast,hashlib,json,shutil

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/ct_or_clear_combined_audit_20261115'
FROZEN=OUT/'qwen_frozen'
SOURCE=ROOT/'scripts/audit_ct_or_clear_combined_20261115.py'
TARGET=ROOT/'scripts/audit_ct_or_clear_qwen9b_snapshot_20261115.py'

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def main():
    assert not(FROZEN/'FROZEN_SHA256_MANIFEST.json').exists(),'Already frozen; never amend a released snapshot'
    for name in ['qwen_baseline_evidence_audit.json','qwen_raw_evidence_audit.json','qwen_decode_evidence_audit.json',
                 'qwen_grammar_evidence_audit.json','qwen_SAE_fit_evidence_audit.json','qwen_validation_evidence_audit.json',
                 'qwen_evaluation_evidence_audit.json','qwen_transfer_evidence_audit.json']:
        assert read(OUT/name)['status']=='PASS_complete',(name,read(OUT/name)['status'])
    resources=read(OUT/'qwen_physical_resource_reconciliation.json')
    assert resources['status']=='PASS' and resources['physical_generations']==2099 and resources['TF_forwards']==4400
    assert resources['time_cap_verified_through_latest_ACK']
    joint=read(OUT/'qwen_all219_native_joint_audit.json');assert joint['status']=='PASS_complete' and joint['worlds']==219 and joint['native_primary_inputs']==876 and joint['Qwen_native_TSP']==50
    assert read(OUT/'qwen_owned_runtime_release_audit.json')['status']=='PASS_receipt_and_code_readback'
    allowed={'read','sha','rows','save','objsha','normalize','plain_final','verify_generation_hook',
             'qwen_baseline','qwen_raw','qwen_decode','qwen_grammar','qwen_sae_fit','qwen_validation','qwen_locked_panel','qwen_resources','qwen_native_joint'}
    code=SOURCE.read_text(encoding='utf-8');tree=ast.parse(code);lines=code.splitlines(keepends=True);remove=set()
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name not in allowed:remove.update(range(node.lineno-1,node.end_lineno))
    code=''.join(s for i,s in enumerate(lines) if i not in remove)
    code=code[:code.index("if __name__=='__main__':")]+'''if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['baseline','raw','decode','grammar','sae-fit','validation','evaluation','transfer','resources','native-joint']);a=p.parse_args()
    actions={'baseline':qwen_baseline,'raw':qwen_raw,'decode':qwen_decode,'grammar':qwen_grammar,'sae-fit':qwen_sae_fit,'validation':qwen_validation,'evaluation':lambda:qwen_locked_panel('evaluation'),'transfer':lambda:qwen_locked_panel('transfer'),'resources':qwen_resources,'native-joint':qwen_native_joint}
    print(json.dumps(actions[a.action](),ensure_ascii=True))
'''
    original="OUT = ROOT / 'results/ct_or_clear_combined_audit_20261115'"
    assert original in code
    code=code.replace(original,"OUT = ROOT / 'results/ct_or_clear_combined_audit_20261115/qwen_frozen'\nREPLAY = ROOT / 'results/ct_or_clear_combined_audit_20261115/qwen_reproduction'")
    old="    OUT.mkdir(exist_ok=True)\n    (OUT/name).write_text("
    assert old in code;code=code.replace(old,"    REPLAY.mkdir(exist_ok=True)\n    (REPLAY/name).write_text(")
    compile(code,str(TARGET),'exec');TARGET.write_text(code,encoding='utf-8')
    FROZEN.mkdir(exist_ok=True)
    for p in OUT.glob('qwen_*.json'):shutil.copy2(p,FROZEN/p.name)
    for name in ['qwen_named_QA','policy_freezer_second_review','locked_panel_second_review']:
        if (OUT/name).exists():
            target=FROZEN/name;target.mkdir(exist_ok=True)
            for path in (OUT/name).iterdir():
                if path.is_file():shutil.copy2(path,target/path.name)
    shutil.copy2(ROOT/'docs/ct_or_clear_qwen9b_audit_snapshot_20261115.md',FROZEN/'audit_report.md')
    write(FROZEN/'snapshot_lineage.json',{
        'status':'frozen_Qwen9B_only','source_combined_script_sha256':sha(SOURCE),'replay_script':str(TARGET.relative_to(ROOT)).replace('\\','/'),
        'replay_script_sha256':sha(TARGET),'transformation':'Retain local CPU result-audit functions; read frozen approval evidence and write only qwen_reproduction. No model/network/GPU code.',
        'frozen_policy_sha256':'b00b6a8403db24473c6774d4cab72f13b61636dd2f952ab00b79f5c0c2d7f631',
        'limitations':['Stage-launch gates are historical evidence; they are not rerun after locked outcomes exist.','Original unmodified native QA row was not saved; later independent reproduction and recovery QA rows are preserved.','Helper tests and secondary reviews are explicitly synthetic/offline checks, not model benchmark outputs. Generated synthetic fixture working directories are omitted; their builder/test source and reports are preserved to avoid Windows path length failures.','Reproduction expects the declared source paths, actual recovered rows/states, and final ACK/index/manifest evidence in the archive.']})
    manifest={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in FROZEN.rglob('*') if p.is_file() and p.name!='FROZEN_SHA256_MANIFEST.json'}
    write(FROZEN/'FROZEN_SHA256_MANIFEST.json',manifest)
    print(json.dumps({'frozen_files':len(manifest),'snapshot_script_sha256':sha(TARGET),'manifest_sha256':sha(FROZEN/'FROZEN_SHA256_MANIFEST.json')}))

if __name__=='__main__':main()
