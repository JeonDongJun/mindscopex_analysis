"""Independent final two-archive and CPU replay readback; no model/network calls."""
from pathlib import Path
import hashlib,json,re,zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/ct_or_clear_combined_audit_20261115'
Q=ROOT/'results/ct_or_clear_v041_9b_causal_20261115'

def read(p):return json.loads(p.read_text(encoding='utf8'))
def digest(data):return hashlib.sha256(data).hexdigest()
def sha(p):return digest(p.read_bytes())

def main():
    receipt_path=ROOT/'results/ct_or_clear_v041_9b_causal_20261115_archives.json';receipt=read(receipt_path)
    assert receipt['local_only_no_upload'] is True and receipt['physical_generations']==2099 and receipt['TF_forwards']==4400
    assert receipt['native_TSP_worlds']==50 and receipt['formal_worlds']==219
    frozen=OUT/'qwen_frozen';manifest_path=frozen/'FROZEN_SHA256_MANIFEST.json'
    assert sha(manifest_path)=='a07eae975940d6864ff91eeb1968c0b11ab56b9036118190d6ad8bf7d22711a9'
    frozen_manifest=read(manifest_path);assert len(frozen_manifest)==74
    for name,value in frozen_manifest.items():assert sha(ROOT/name)==value
    replay=ROOT/'scripts/audit_ct_or_clear_qwen9b_snapshot_20261115.py'
    assert sha(replay)=='de2b475e360a3d4e91226c1a51dbadf40c30f712dd5797671f27dc5b0e0cf653'
    extra={'CT_OR_9B_EVIDENCE_README.md','CT_OR_9B_METADATA_PAYLOAD_MANIFEST.json','CT_OR_9B_ACTIVATION_PAYLOAD_MANIFEST.json'}
    manifests=None;archive_results=[];all_payload=set()
    for archive_name,proof in receipt['archives'].items():
        path=ROOT/'results'/archive_name;assert path.stat().st_size==proof['bytes'] and sha(path)==proof['sha256']
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None;names=z.namelist();assert len(names)==len(set(names))
            for name in names:assert not name.startswith(('/','\\')) and '..' not in Path(name).parts and ':' not in name
            current={name:z.read(name) for name in extra}
            if manifests is None:manifests=current
            else:assert manifests==current,'Shared README/payload manifests differ between ZIPs'
            for kind,key in [('METADATA','metadata'),('ACTIVATION','activation')]:
                assert digest(current[f'CT_OR_9B_{kind}_PAYLOAD_MANIFEST.json'])==receipt[key+'_payload_manifest_sha256']
            metadata=json.loads(current['CT_OR_9B_METADATA_PAYLOAD_MANIFEST.json']);states=json.loads(current['CT_OR_9B_ACTIVATION_PAYLOAD_MANIFEST.json'])
            assert len(metadata)==receipt['metadata_payload_files']==474 and len(states)==receipt['activation_payload_files']==452
            assert not set(metadata)&set(states)
            is_states=archive_name.endswith('_activations.zip');expected=states if is_states else metadata
            assert set(names)==set(expected)|extra
            for name,detail in expected.items():
                assert name not in all_payload;all_payload.add(name)
                data=z.read(name);assert len(data)==detail['bytes'] and digest(data)==detail['sha256']
                source=ROOT/name;assert source.is_file() and source.stat().st_size==detail['bytes'] and sha(source)==detail['sha256']
                assert '__pycache__' not in name and not Path(name).name.startswith('.env') and Path(name).suffix not in ['.safetensors','.pt','.bin']
                if Path(name).suffix in ['.json','.jsonl','.md','.py','.csv']:
                    text=data.decode('utf8')
                    assert not re.search(r'\bsk-(?:or-v1-|proj-)?[A-Za-z0-9_-]{24,}',text),name
            if is_states:
                assert all('/verified_remote/run/' in name and '/states/' in name and name.endswith('.npz') for name in expected)
                counts={group:sum('/run/'+group+'/states/' in name for name in expected) for group in ['baseline','grammar','evaluation','transfer']}
                assert counts=={'baseline':280,'grammar':14,'evaluation':42,'transfer':116}
            else:
                required={str(p.relative_to(ROOT)).replace('\\','/') for p in [replay,manifest_path,Q/'verified_remote/runtime_start.json',Q/'verified_remote/model_receipt_9b.json',
                    Q/'transport/transfer_final_stream_index.json',Q/'transport/snapshots/0104_transfer_complete/checkpoint_manifest.json',
                    Q/'transport/snapshots/0056_validation/run/validation/results.jsonl',ROOT/'experiments/assets/ct_or_clear_v03_20261115/dataset.json',
                    ROOT/'experiments/assets/ct_or_clear_v041_20261115/dataset.json',ROOT/'experiments/assets/ct_or_clear_v042_20261115/dataset.json']}
                assert required<=set(expected) and set(frozen_manifest)<=set(expected)
                assert sum(name.endswith('.ack.json') and '/transport/' in name for name in expected)==105
                assert sum(name.endswith('.npz') for name in expected)==66
                assert not any('synthetic_fixtures/' in name or '/replay_cache/' in name for name in expected)
            archive_results.append({'file':archive_name,'sha256':sha(path),'bytes':path.stat().st_size,'payload_files':len(expected),'CRC_and_all_payload_hashes_match_current_sources':True})
    files={'baseline':'qwen_baseline_evidence_audit.json','raw':'qwen_raw_evidence_audit.json','decode':'qwen_decode_evidence_audit.json',
           'grammar':'qwen_grammar_evidence_audit.json','sae-fit':'qwen_SAE_fit_evidence_audit.json','validation':'qwen_validation_evidence_audit.json',
           'evaluation':'qwen_evaluation_evidence_audit.json','transfer':'qwen_transfer_evidence_audit.json','resources':'qwen_physical_resource_reconciliation.json',
           'native-joint':'qwen_all219_native_joint_audit.json'}
    replay_results=[]
    for action,name in files.items():
        p=OUT/'qwen_reproduction'/name;actual=read(p);expected=read(frozen/name)
        assert actual['status'] in ['PASS','PASS_complete'] and actual==expected,(action,'Frozen scientific JSON values and replay differ')
        canonical=digest(json.dumps(actual,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode())
        replay_results.append({'action':action,'status':actual['status'],'report_sha256':sha(p),'frozen_report_sha256':sha(frozen/name),
                               'canonical_scientific_JSON_sha256':canonical,'frozen_report_bytes_identical':sha(p)==sha(frozen/name),'all_scientific_JSON_values_identical':True})
    for name,expected in read(OUT/'frontier_frozen/baseline_independent.json')['immutable_expected_sha256'].items():assert sha(ROOT/name)==expected
    assert sha(ROOT/'results/ct_or_clear_adaptive3_20261115_evidence.zip')=='7b72717e6fba96e9f2ae9023b0bfae6b835612b3c1d70f28bb10e4e9ea2c647a'
    result={'status':'PASS','archives':archive_results,'external_archive_receipt_sha256':sha(receipt_path),'frozen_audit_files':74,
            'frozen_audit_manifest_sha256':sha(manifest_path),'frozen_replay_script_sha256':sha(replay),'CPU_replay_actions':replay_results,
            'all_replay_scientific_JSON_values_identical_to_frozen_reports':True,'model_or_network_calls_by_this_audit':0,
            'model_weights_and_credentials_excluded':True,'required_source_data_states_QA_and_time_proof_dependencies_present':True,
            'old_frontier_archives_and_formal_source_data_unchanged':True,'no_self_referential_archive_hashing':True,
            'scope':'This postflight receipt is outside the frozen snapshot and ZIPs. Both ZIPs must be extracted into the same root for complete CPU reproduction. Python set-derived dictionary key order may change JSON serialization bytes across processes; scientific JSON values and canonical SHA are checked, with list order preserved.'}
    (OUT/'qwen_final_archive_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps({key:value for key,value in result.items() if key!='CPU_replay_actions'}))

if __name__=='__main__':main()
