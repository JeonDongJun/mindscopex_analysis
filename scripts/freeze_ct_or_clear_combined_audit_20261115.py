"""Freeze only frontier audit evidence; no model or network operations."""
from pathlib import Path
import ast,hashlib,json,shutil

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/ct_or_clear_combined_audit_20261115'
FROZEN=OUT/'frontier_frozen'
SOURCE=ROOT/'scripts/audit_ct_or_clear_combined_20261115.py'
TARGET=ROOT/'scripts/audit_ct_or_clear_adaptive3_snapshot_20261115.py'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n',encoding='utf-8')

def main():
    assert not (FROZEN/'FROZEN_SHA256_MANIFEST.json').exists(),'Already frozen'
    code=SOURCE.read_text(encoding='utf-8');tree=ast.parse(code);lines=code.splitlines(keepends=True)
    remove=set()
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name.startswith('qwen_'):
            remove.update(range(node.lineno-1,node.end_lineno))
    code=''.join(s for i,s in enumerate(lines) if i not in remove)
    code=code[:code.index("if __name__=='__main__':")]+'''if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['candidate','campaign','frontier-formal','frontier-archive']);p.add_argument('--candidate');a=p.parse_args()
    actions={'campaign':campaign,'frontier-formal':frontier_formal,'frontier-archive':frontier_archive}
    result=candidate(Path(a.candidate).resolve()) if a.action=='candidate' else actions[a.action]()
    print(json.dumps(result,ensure_ascii=True))
'''
    original="OUT = ROOT / 'results/ct_or_clear_combined_audit_20261115'"
    replacement="FROZEN_OUT = ROOT / 'results/ct_or_clear_combined_audit_20261115/frontier_frozen'\nOUT = ROOT / 'results/ct_or_clear_combined_audit_20261115/frontier_reproduction'"
    assert original in code
    code=code.replace(original,replacement)
    code=code.replace("read(OUT/'baseline_independent.json')","read(FROZEN_OUT/'baseline_independent.json')")
    code=code.replace("read(OUT/'frontier_campaign_audit.json')","read(FROZEN_OUT/'frontier_campaign_audit.json')")
    compile(code,str(TARGET),'exec');TARGET.write_text(code,encoding='utf-8')
    FROZEN.mkdir(exist_ok=True)
    inputs=[p for p in OUT.glob('*.json') if not p.name.startswith('qwen_') and p.name!='frontier_final_archive_audit.json']
    for path in inputs:shutil.copy2(path,FROZEN/path.name)
    shutil.copy2(ROOT/'docs/ct_or_clear_adaptive3_audit_snapshot_20261115.md',FROZEN/'audit_report.md')
    write(FROZEN/'snapshot_lineage.json',{
        'status':'frozen_frontier_only','source_combined_script_sha256':sha(SOURCE),
        'frozen_replay_script':str(TARGET.relative_to(ROOT)).replace('\\','/'),
        'frozen_replay_script_sha256':sha(TARGET),
        'transformation':'Remove Qwen-only functions; read frozen inputs and save separate frontier_reproduction outputs. No API/GPU operations.',
        'upstream_offline_audit_helper_sha256':sha(ROOT/'scripts/audit_ct_or_clear_adaptive2_20261115.py'),
        'formal_dataset_sha256':'8b22e9abf062678cdb77ce14caf61d92b8a8123f75449e53073757e773bed2ff'})
    manifest={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in FROZEN.iterdir() if p.is_file() and p.name!='FROZEN_SHA256_MANIFEST.json'}
    write(FROZEN/'FROZEN_SHA256_MANIFEST.json',manifest)
    print(json.dumps({'frozen_files':len(manifest),'snapshot_script_sha256':sha(TARGET),'manifest_sha256':sha(FROZEN/'FROZEN_SHA256_MANIFEST.json')}))

if __name__=='__main__':main()
