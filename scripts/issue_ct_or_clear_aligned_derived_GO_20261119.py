"""Mechanically bind an independently approved stage under existing root authority."""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys,time
R=Path(__file__).resolve().parents[1];O=R/'results/ct_or_clear_9b_aligned_sae_20261119'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    a=argparse.ArgumentParser();a.add_argument('stage',choices=('raw','fit_train','calibration','final'));a.add_argument('--audit',required=True);args=a.parse_args()
    authority=O/'root_standing_stage_execution_authorization.json'
    assert sha(authority)=='48d2a543f6826ab2ea44da5946df6718ec55ea9aa165d391cecc8337d488f98c'
    issuer='/root/qwen9b_causal_sae_1115';script=R/'scripts/release_ct_or_clear_9b_aligned_stage_20261119.py'
    target=O/f'root_{args.stage}_GO.json';assert not target.exists(),'Do not race or overwrite any existing GO'
    subprocess.run([sys.executable,str(script),args.stage,'--audit',args.audit,'--issuer',issuer],check=True)
    sidecar={'actual_issuer':issuer,'root_decisions_reissued':False,'scientific_scope_changed':False,
        'standing_authorization_file':authority.relative_to(R).as_posix(),'standing_authorization_sha256':sha(authority),
        'GO_file':target.relative_to(R).as_posix(),'GO_sha256':sha(target),
        'frozen_binding_script_file':script.relative_to(R).as_posix(),'frozen_binding_script_sha256':sha(script),
        'audit_file':args.audit,'audit_sha256':sha(R/args.audit),'issuance_unix':time.time(),
        'basis':'Explicit prior root authority plus exact independent stage PASS; mechanical metadata binding only, no new experiment decisions.'}
    path=O/f'derived_{args.stage}_authorization_receipt.json';assert not path.exists()
    path.write_text(json.dumps(sidecar,indent=2)+'\n',encoding='utf8');print(json.dumps(sidecar))
if __name__=='__main__':main()
