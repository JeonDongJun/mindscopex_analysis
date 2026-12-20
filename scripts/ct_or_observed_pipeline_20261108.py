"""Resume all3bounded rounds without overwriting stage inputs or responses."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/cognitive_traps_observed_expansion_20261108'


def execute(module,args):
    p=subprocess.run([sys.executable,'-m',module,*args],cwd=ROOT,capture_output=True,text=True,encoding='utf-8',errors='replace')
    record={'module':module,'args':args,'returncode':p.returncode,'output':p.stdout[-5000:],'error':p.stderr[-2500:]}
    with (OUT/'pipeline_execution.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
    print(json.dumps(record,ensure_ascii=False),flush=True)
    if p.returncode:raise RuntimeError('Stage failed; preserved artifacts require inspection')


def complete(stage):
    p=OUT/stage/'summary.json'
    return p.exists() and json.loads(p.read_text()).get('complete') is True


def main():
    # The root started round1 already. Do not launch a duplicate process.
    deadline=time.monotonic()+1200
    while not complete('round1'):
        if time.monotonic()>deadline:raise TimeoutError('Initial running stage did not finish')
        time.sleep(5)
    for n in (1,2,3):
        if n>1:
            if not (OUT/f'round{n}/jobs.json').exists():execute('scripts.ct_or_observed_stages_v2_20261108',['prepare','--round',str(n)])
            if not complete(f'round{n}'):execute('scripts.ct_or_observed_runner_20261108',['run','--stage',f'round{n}'])
            assert complete(f'round{n}')
        if not (OUT/f'round{n}_controls/jobs.json').exists():execute('scripts.ct_or_observed_stages_v2_20261108',['controls','--round',str(n)])
        if not complete(f'round{n}_controls'):execute('scripts.ct_or_observed_runner_20261108',['run','--stage',f'round{n}_controls'])
        assert complete(f'round{n}_controls')
        if not (OUT/f'round{n}_readout.json').exists():execute('scripts.ct_or_observed_stages_v2_20261108',['merge','--round',str(n)])
    (OUT/'search_complete.json').write_text(json.dumps({'complete':True,'rounds':3,'all_stage_inputs_and_responses_preserved':True})+'\n')


if __name__=='__main__':main()
