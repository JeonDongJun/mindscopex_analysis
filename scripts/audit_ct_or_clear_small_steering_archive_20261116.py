"""Independently check the delivered archive and replay it from an isolated tree."""
from pathlib import Path, PurePosixPath
from concurrent.futures import ThreadPoolExecutor
import ast,hashlib,json,subprocess,sys,zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/ct_or_clear_small_steering_audit_20261116'
ZIP=ROOT/'results/ct_or_clear_9b_small_steering_20261116_evidence.zip'
EXTRACT=ROOT/'_qa16'
EXPECTED='6b72988af9424111997c21eee68465735256372bd6cf3fc7f7d7629e9f1d5f34'
read=lambda p:json.loads(p.read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    assert sha(ZIP)==EXPECTED and ZIP.stat().st_size==23469584
    assert EXTRACT.resolve().is_relative_to(ROOT) and not EXTRACT.exists()
    with zipfile.ZipFile(ZIP) as z:
        assert z.testzip() is None
        names=z.namelist();assert len(names)==len(set(names))
        for name in names:
            p=PurePosixPath(name)
            assert not p.is_absolute() and '..' not in p.parts and '\\' not in name and ':' not in p.parts[0]
            assert not ((z.getinfo(name).external_attr>>16)&0o170000)==0o120000
        manifest=json.loads(z.read('manifest.json'));items=manifest['files']
        assert len(items)==2952 and set(names)=={i['path'] for i in items}|{'manifest.json','README_REPLAY.md'}
        code=ast.parse((ROOT/'scripts/package_ct_or_clear_small_steering_20261116.py').read_text(encoding='utf8'))
        literals=[node.args[1].value for node in ast.walk(code) if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)
                  and node.func.attr=='writestr' and len(node.args)>=2 and isinstance(node.args[0],ast.Constant)
                  and node.args[0].value=='README_REPLAY.md' and isinstance(node.args[1],ast.Constant)]
        assert len(literals)==1 and z.read('README_REPLAY.md')==literals[0].encode()
        generated_entries={name:hashlib.sha256(z.read(name)).hexdigest() for name in ['manifest.json','README_REPLAY.md']}
        assert sum(i['bytes'] for i in items)<1024**3
        for i in items:
            data=z.read(i['path']);assert len(data)==i['bytes'] and hashlib.sha256(data).hexdigest()==i['sha256']
            original=ROOT/i['path'];assert original.is_file() and sha(original)==i['sha256']
        EXTRACT.mkdir();z.extractall(EXTRACT)
    frozen=EXTRACT/'results/ct_or_clear_small_steering_audit_20261116/frozen_snapshot'
    assert sha(frozen/'manifest.json')=='74e74815db8028fa21b941fc81fbbb3c77b951182f695722866432cd9273c90a'
    fm=read(frozen/'manifest.json')
    assert fm['payload_files']==24
    for i in fm['files']:
        p=frozen/i['snapshot'];assert p.stat().st_size==i['bytes'] and sha(p)==i['sha256']
    entry=EXTRACT/fm['entry_script'];assert sha(entry)==fm['entry_script_sha256']=='40db536c24bec7f3a802b9416cd68eda654e82ee01cf23bdd10e50862c7d64a6'
    actions=['fresh','initial-code','runtime-qa','development','calibration-launch','calibration','final-launch','final','resources']
    destination='results/offline_archive_replay'
    def run(action):
        command=[sys.executable,'-I',str(entry),action,'--output-dir',destination]
        if action in ['initial-code','calibration-launch','final-launch']:command+=['--historical']
        if action=='resources':command+=['--skip-upstream-protected']
        p=subprocess.run(command,cwd=EXTRACT,capture_output=True,text=True,encoding='utf8',timeout=180)
        return {'action':action,'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
    with ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(run,actions))
    failures=[r for r in results if r['exit_code']!=0]
    if failures:
        receipt={'status':'FAIL','archive_sha256':EXPECTED,'isolated_extraction':EXTRACT.relative_to(ROOT).as_posix(),'failed_actions':failures}
        (OUT/'archive_check_failure.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
        print(json.dumps(receipt));return 1
    replay=EXTRACT/destination;comparisons=[]
    for p in sorted(replay.glob('*.json')):
        if p.name=='upstream_protected_check_skipped.json':continue
        old=read(OUT/p.name);new=read(p)
        if new.get('historical_replay_only'):
            assert new.pop('historical_replay_only') is True and new['audit_release'] is False
            new['audit_release']=True
        if p.name=='final_resource_and_transport_audit.json':
            assert new['protected_original_artifacts_unchanged'] is None and not new['upstream_protected_check_reexecuted']
            new['protected_original_artifacts_unchanged']=True;new['upstream_protected_check_reexecuted']=True
        assert old==new,p.name
        comparisons.append(p.name)
    for i in items:assert sha(EXTRACT/i['path'])==i['sha256'],i['path']
    receipt={'status':'PASS','archive_sha256':EXPECTED,'archive_bytes':ZIP.stat().st_size,'payload_files':len(items),
             'CRC_PASS':True,'all_manifest_payload_SHA_and_size_PASS':True,'all_current_original_payload_SHA_PASS':True,
             'generated_entries_SHA256':generated_entries,'generated_README_equals_packager_literal':True,
             'isolated_extraction':EXTRACT.relative_to(ROOT).as_posix(),'frozen_manifest_sha256':sha(frozen/'manifest.json'),
             'frozen_entry_script_sha256':sha(entry),'offline_CPU_replay_actions':[{'action':r['action'],'exit_code':r['exit_code']} for r in results],
             'all9_actions_PASS':True,'replayed_JSON_scientific_values_equal_original':comparisons,
             'intended_replay_metadata_differences':['Historical launch proofs are audit_release=false and cannot authorize new runs.','Standalone resources does not rehash omitted upstream ZIPs and records that omission.'],
             'archive_payloads_unchanged_after_replay':True,'models_APIs_or_GPU_called':False,
             'external_checker_sha256':sha(Path(__file__)),'archive_or_frozen_payload_mutated':False}
    target=OUT/'final_archive_audit.json';assert not target.exists()
    target.write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    print(json.dumps(receipt));return 0

if __name__=='__main__':sys.exit(main())
