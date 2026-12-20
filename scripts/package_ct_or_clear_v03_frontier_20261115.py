"""Package owned frontier evidence without credentials; originals remain unchanged."""
from __future__ import annotations
import argparse,ast,hashlib,json,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts import run_ct_or_clear_v03_frontier_20261115 as R
from scripts.openrouter_common import utc_now
def scrub(v):
    if isinstance(v,dict):return {k:('[REDACTED_ACCOUNT_ID]'if k.lower()in['user_id','account_id']else scrub(x))for k,x in v.items()}
    if isinstance(v,list):return [scrub(x)for x in v]
    return v
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['discovery','full'],required=True);args=parser.parse_args()
    roots=['run_ct_or_clear_v03_frontier_20261115','ct_or_clear_v03_frontier_engine_20261115','analyze_ct_or_clear_v03_frontier_20261115','plot_ct_or_clear_v03_frontier_20261115','package_ct_or_clear_v03_frontier_20261115'];todo=roots[:];seen=set();files=[]
    while todo:
        name=todo.pop();p=ROOT/'scripts'/(name+'.py')
        if name in seen or not p.exists():continue
        seen.add(name);files.append(p)
        for n in ast.walk(ast.parse(p.read_text(encoding='utf-8'))):
            if isinstance(n,ast.ImportFrom)and n.module=='scripts':todo.extend(a.name for a in n.names)
            elif isinstance(n,ast.ImportFrom)and n.module and n.module.startswith('scripts.'):todo.append(n.module.split('.')[1])
    files.extend(p for p in R.OUT.rglob('*')if p.is_file()and p.suffix not in['.zip','.tmp'])
    files.extend([R.DATA,ROOT/'docs/ct_or_clear_v03_frontier_20261115.md',ROOT/'results/ct_or_clear_multivendor_20261115/semantic_audit_protocol.json',ROOT/'results/ct_or_clear_multivendor_20261115/run_plan.json'])
    files.extend(p for p in(ROOT/'results/ct_or_clear_v03_protocol_audit_20261115').glob('*')if p.is_file())
    audit_doc=ROOT/'docs/ct_or_clear_v03_protocol_audit_20261115.md'
    if audit_doc.exists():files.append(audit_doc)
    root_audit=ROOT/'results/ct_or_clear_v03_integrated_20261115/root_audit.json'
    if root_audit.exists():files.append(root_audit)
    released=R.OUT/'stage_holdout/jobs.json'
    if released.exists():
        notes=R.read(released)['notes'];files.extend([Path(notes['root_release_file']),Path(notes['frozen_policy_file'])])
    holdout=R.OUT/'stage_holdout/responses.jsonl';holdout_n=len(holdout.read_text(encoding='utf-8').splitlines())if holdout.exists()else 0
    assert(args.phase=='discovery'and holdout_n==0)or(args.phase=='full'and holdout_n==1920)
    if args.phase=='full':
        audit=R.read(root_audit);assert audit['status']=='passed'and audit['require_complete']is True
    files=sorted(set(files));dest=ROOT/('results/ct_or_clear_v03_frontier_20261115_'+args.phase+'_evidence.zip');manifest=[]
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=6)as z:
        for p in files:
            raw=p.read_bytes();content=raw
            if p.suffix=='.json':
                parsed=json.loads(raw.decode('utf-8'));clean=scrub(parsed)
                if clean!=parsed:content=(json.dumps(clean,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
            elif p.suffix=='.jsonl':
                parsed=[json.loads(line)for line in raw.decode('utf-8').splitlines()if line.strip()];clean=scrub(parsed)
                if clean!=parsed:content=('\n'.join(json.dumps(x,ensure_ascii=False)for x in clean)+'\n').encode('utf-8')
            name=p.relative_to(ROOT).as_posix();z.writestr(name,content);manifest.append({'path':name,'original_sha256':hashlib.sha256(raw).hexdigest(),'archive_sha256':hashlib.sha256(content).hexdigest(),'account_fields_redacted_or_format_changed':content!=raw})
        receipt={'utc':utc_now(),'phase':args.phase,'holdout_responses':holdout_n,'dataset_sha256':R.SHA,'redaction':'Only account/user_id fields in packaged JSON; originals preserved. Other bytes remain unchanged. No .env or Authorization headers included.','files':manifest}
        z.writestr('manifest.json',json.dumps(receipt,ensure_ascii=False,indent=2))
        z.writestr('README.txt','CT-OR Clear v0.3 frozen frontier evidence\n\nUnzip with scripts/, results/, experiments/ and docs/ together.\nRun: python scripts/analyze_ct_or_clear_v03_frontier_20261115.py\nThis analysis is read-only and sends no API requests.\nAPI replay requires your own authorized credential and recreating a fresh campaign, not overwriting archived evidence.\nExact primary grading and pre-frozen format-only auxiliary remain separate.\nSee docs/ct_or_clear_v03_frontier_20261115.md and manifest.json.\n')
    result={'archive':str(dest),'phase':args.phase,'holdout_responses':holdout_n,'bytes':dest.stat().st_size,'sha256':R.sha(dest),'files':len(files)};R.V.write_json(ROOT/('results/ct_or_clear_v03_frontier_20261115_'+args.phase+'_archive_receipt.json'),result);print(json.dumps(result))
if __name__=='__main__':main()
