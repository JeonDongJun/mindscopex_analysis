"""Independent immutable ZIP/extraction and nine-command CPU replay audit."""
from pathlib import Path,PurePosixPath
import hashlib,json,subprocess,sys,time,zipfile

ROOT=Path(__file__).resolve().parents[1]
ARCHIVE=ROOT/'results/ct_or_clear_9b_aligned_sae_20261119_evidence.zip'
EXTRACT=(ROOT/'_r19').resolve()
OUT=ROOT/'results/ct_or_aligned_steering_audit_20261119/v2/final_archive_audit.json'
EXPECTED='f06ac5cb28bdfc88446b36e947728b29830cc50f911010c5e88b0f501eb87a6c'
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while chunk:=f.read(4*1024*1024):h.update(chunk)
    return h.hexdigest()

def main():
    assert sha(ARCHIVE)==EXPECTED and ARCHIVE.stat().st_size==244912425
    assert EXTRACT.is_relative_to(ROOT.resolve()) and EXTRACT.parent==ROOT.resolve()
    assert not EXTRACT.exists(),'Use a new checked-short root; never overwrite or delete an earlier extraction'
    EXTRACT.mkdir();started=time.time()
    with zipfile.ZipFile(ARCHIVE) as z:
        names=z.namelist();assert len(names)==len(set(names)) and z.testzip() is None
        mfbytes=z.read('manifest.json');mf=json.loads(mfbytes)
        files={r['path']:r for r in mf['files']};assert len(files)==len(mf['files'])==mf['payload_files']==9276
        assert set(names)==set(files)|{'manifest.json','README_REPLAY.md'}
        for info in z.infolist():
            name=info.filename;rel=PurePosixPath(name)
            assert not rel.is_absolute() and '..' not in rel.parts and '\\' not in name
            assert (info.external_attr>>16)&0xF000!=0xA000,'Symlink payload rejected'
            target=(EXTRACT/Path(*rel.parts)).resolve()
            assert target.is_relative_to(EXTRACT) and len(str(target))<260
            data=z.read(name)
            if name in files:
                proof=files[name];assert len(data)==proof['bytes'] and hashlib.sha256(data).hexdigest()==proof['sha256']
                original=ROOT/Path(*rel.parts);assert original.is_file() and original.stat().st_size==proof['bytes'] and sha(original)==proof['sha256'],name
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
    print(json.dumps({'phase':'CRC_manifest_current_originals_and_new_short_extraction_PASS','payload_files':len(files)}),flush=True)
    entry=EXTRACT/'results/ct_or_aligned_steering_audit_20261119/v2/frozen_snapshot/audit_snapshot.py'
    assert sha(entry)=='8c6effc56382012060cc68945b0d255ea1f9c99908b0b8582dc1337f383cdf7c'
    output=EXTRACT/'_cpu_replay';logs=EXTRACT/'_cpu_replay_logs';logs.mkdir()
    actions=['verify-frozen','preflight','qa-all','discovery','raw','fit','cal','final','resources'];proofs=[]
    for action in actions:
        begin=time.time();command=[sys.executable,str(entry),action,'--workspace-root',str(EXTRACT),'--replay-output',str(output)]
        p=subprocess.run(command,cwd=EXTRACT,capture_output=True,timeout=240)
        (logs/(action+'.stdout.json')).write_bytes(p.stdout);(logs/(action+'.stderr.txt')).write_bytes(p.stderr)
        assert p.returncode==0,(action,p.stderr.decode('utf8',errors='replace')[-6000:])
        json.loads(p.stdout)
        proofs.append({'action':action,'exit_code':p.returncode,'elapsed_seconds':time.time()-begin,'stdout_sha256':hashlib.sha256(p.stdout).hexdigest()})
        print(json.dumps({'phase':'CPU_replay_PASS','action':action,'elapsed_seconds':proofs[-1]['elapsed_seconds']}),flush=True)
    compared=[]
    for p in sorted(output.glob('*.json')):
        source=EXTRACT/'results/ct_or_aligned_steering_audit_20261119/v2'/p.name
        assert json.loads(p.read_text(encoding='utf8'))==json.loads(source.read_text(encoding='utf8'));compared.append(p.name)
    # None of the archived inputs may be altered by the CPU replay.
    for name,proof in files.items():assert sha(EXTRACT/Path(*PurePosixPath(name).parts))==proof['sha256'],('Replay mutated an input',name)
    import numpy
    result={'status':'PASS_independent_isolated_archive_and_CPU_replay','archive_file':ARCHIVE.relative_to(ROOT).as_posix(),
            'archive_bytes':ARCHIVE.stat().st_size,'archive_sha256':EXPECTED,'archive_CRC_PASS':True,'payload_files':len(files),
            'all_payload_SHA_and_current_originals_PASS':True,'new_checked_short_extraction_root':EXTRACT.relative_to(ROOT).as_posix(),
            'ZIP_path_and_symlink_guards_PASS':True,'all_nine_CPU_commands_PASS':proofs,'independent_equal_receipts':compared,
            'all_archived_inputs_unchanged_after_replay':True,'audit_Python':sys.version.split()[0],'audit_NumPy':numpy.__version__,
            'model_GPU_API_or_service_calls_by_this_audit':0,'historical_large_evidence_ZIPs_required_by_replay':False,
            'snapshot_manifest_sha256':sha(entry.parent/'manifest.json'),'audit_source_sha256':sha(entry),'elapsed_seconds':time.time()-started,
            'scope_limit':'Does not reexecute LLMs or SAE weight-matrix arithmetic; verifies actual recorded evidence and fixed-vector BF16 arithmetic.'}
    assert not OUT.exists(),'Preserve an existing external archive audit'
    OUT.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');print(json.dumps({'status':result['status'],'receipt':OUT.relative_to(ROOT).as_posix(),'equal_receipts':len(compared)}),flush=True)

if __name__=='__main__':main()
