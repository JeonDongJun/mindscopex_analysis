"""Freeze the completed CPU audit without changing any scientific evidence."""
from pathlib import Path
import hashlib,json

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/ct_or_aligned_steering_audit_20261119/v2'
DST=BASE/'frozen_snapshot'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text(encoding='utf8'))

README='''# Frozen CPU audit: aligned SAE study 20261119

The experiment began 2026-11-19 and completed on 2026-11-20 in Korea.
All model calls and owned GPU work are complete. These commands read local
evidence only: no LLM, SAE encoder, API, Colab, account, or Notion calls.

The independent audit ran on Python 3.12.10 and NumPy 1.26.4. Pin NumPy with
requirements-cpu.txt in a separate CPU environment if needed. Standard-library
modules supply JSON, SHA256 and ZIP checks. No .venv or model/SAE weights are
copied. Plot/report regeneration is optional and not part of the audit commands;
use the reporter's separate plotting dependencies for that purpose.

Extract the complete evidence ZIP into a SHORT new directory such as
D:/dev/colab/_r19, preserving every relative path. Do not run from a long nested
workspace path on Windows. The frozen source lives below results/, so its
workspace root MUST be supplied explicitly. Run the following PowerShell from
the extraction root; replace python with your CPU Python 3.12 environment.

```powershell
$audit = 'results/ct_or_aligned_steering_audit_20261119/v2/frozen_snapshot/audit_snapshot.py'
python $audit verify-frozen --workspace-root . --replay-output _cpu_replay
python $audit preflight --workspace-root . --replay-output _cpu_replay
python $audit qa-all --workspace-root . --replay-output _cpu_replay
python $audit discovery --workspace-root . --replay-output _cpu_replay
python $audit raw --workspace-root . --replay-output _cpu_replay
python $audit fit --workspace-root . --replay-output _cpu_replay
python $audit cal --workspace-root . --replay-output _cpu_replay
python $audit final --workspace-root . --replay-output _cpu_replay
python $audit resources --workspace-root . --replay-output _cpu_replay
```

Every computed receipt must equal its frozen original as a JSON object.
Recomputed copies go only into _cpu_replay; model evidence and frozen receipts
are not overwritten. Historical launch-approval functions are not rerun as new
execution permissions. verify-frozen checks the snapshot source/receipt copies.
preflight verifies source/data/splits; qa-all covers both actual runtime QAs and
loss/restore evidence; later actions verify actual outputs, BF16 interventions,
policy freezes and resource accounting. raw, fit and final also reproduce
descriptive lexical-endpoint, wrong-donor and control-specificity diagnostics.

Safe transport dependencies are listed at
results/ct_or_aligned_steering_audit_20261119/v2/safe_transport_dependency_manifest.json.
Canonical tensors are packaged once under verified_remote/run. All necessary
small prior datasets/plan/helpers are included. Older large evidence ZIPs are
not needed by these commands; their separate live preservation-check receipt
is recorded but that external check is not claimed to be rerun here.

The final accounting is 2,442 recovered generation outputs plus18 reserved
unrecovered original attempts, a conservative ledger of2,460, and520 additional
LLM forwards. The original allocation clock was never reset. Epoch1's39
confirmed ACKs, one fully received but historically unACKed archive and one
metadata-only unrecovered batch remain distinct. Epoch2 has64 ACKs.

CPU replay verifies recorded sparse values/order and actual fixed-vector BF16
application, and recomputes raw nuisance subtraction from original states. It
does not repeat SAE encoder/decoder matrix multiplication without the public
pinned weights. The same limitation applies to full latent-nuisance/decoder-column
arithmetic; frozen source, checkpoint SHA guards and saved arrays supply that
part of the provenance. Deleted historical checkpoint ZIP bodies are not
claimed to be CRC-replayed: their preserved ACK/manifest SHA chains are checked.

Only V2 is the executed96-world bank. V1 was superseded before model calls.
Final contexts are new, but numerical calculations overlap discovery. The
formal frontier-qualified219-world dataset is unchanged. Oracle C donors are
privileged. Main policy is identity; the one fixed SAE setting in final is a
predeclared diagnostic, whose1/9 correction does not establish feature-specific
causal efficacy. Read method_review.md and the actual evidence receipts for
the donor-answer and lexical-endpoint limits.
'''

def main():
    assert read(BASE/'final_resource_and_transport_audit.json')['status']=='PASS_final_resource_and_transport'
    assert not DST.exists(),'Never overwrite an already frozen audit snapshot'
    DST.mkdir()
    sources={}
    def copy(source,name):
        target=DST/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes())
        sources[name]=source.relative_to(ROOT).as_posix()
    copy(ROOT/'scripts/audit_ct_or_aligned_sae_v2_20261119.py','audit_snapshot.py')
    copy(ROOT/'docs/ct_or_aligned_sae_audit_design_20261119.md','method_review.md')
    for p in sorted(BASE.glob('*.json')):
        if p.name not in {'freeze_receipt.json','final_archive_audit.json'}:copy(p,'receipts/'+p.name)
    (DST/'requirements-cpu.txt').write_text('numpy==1.26.4\n',encoding='utf8')
    (DST/'README.md').write_text(README,encoding='utf8')
    files=[{'path':p.relative_to(DST).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p),
            'source_original':sources.get(p.relative_to(DST).as_posix())} for p in sorted(DST.rglob('*')) if p.is_file()]
    manifest={'study':'Qwen9B aligned SAE V2 20261119','CPU_only':True,'model_or_service_calls':0,
              'audit_Python':'3.12.10','audit_NumPy':'1.26.4','files':files,
              'replay_actions':['verify-frozen','preflight','qa-all','discovery','raw','fit','cal','final','resources'],
              'safe_transport_manifest_sha256':sha(BASE/'safe_transport_dependency_manifest.json')}
    (DST/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
    receipt={'status':'FROZEN','snapshot_path':DST.relative_to(ROOT).as_posix(),'snapshot_manifest_sha256':sha(DST/'manifest.json'),
             'snapshot_payload_files':len(files),'audit_source_sha256':sha(DST/'audit_snapshot.py'),
             'safe_transport_dependency_manifest_sha256':sha(BASE/'safe_transport_dependency_manifest.json'),
             'no_further_snapshot_mutations':True,'archive_audit_is_outside_snapshot':True}
    (BASE/'freeze_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    print(json.dumps(receipt))

if __name__=='__main__':main()
