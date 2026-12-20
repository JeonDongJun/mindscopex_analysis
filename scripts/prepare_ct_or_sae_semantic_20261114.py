"""Annotate exact semantic spans without consulting model answers."""
from pathlib import Path
import hashlib,json,re,zipfile
ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT/'results/ct_or_sae_followup_20261114';OUT=ROOT/'results/ct_or_sae_semantic_20261114'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def spans(question,family):
    if family=='conditional_direction':
        rule=re.search(r'Rule:\s*(If[^\n]*?\.)',question).group(1)
        evidence=re.search(r'Observation:\s*([^\n]*?\.)',question).group(1)
    else:
        facts=re.findall(r'^- (All[^\n]+\.)$',question,re.M)
        assert len(facts)==2
        rule,evidence=facts
    return{'rule_end':rule,'evidence_end':evidence}
def main():
    OUT.mkdir(exist_ok=True);assert not(OUT/'spec.json').exists()
    cases={c['case_id']:c for c in read(PARENT/'cases.json')['cases']};worlds=read(PARENT/'worlds.json')
    annotations={}
    for w in worlds:
        shared=spans(cases[w['case_ids']['control']]['question'],w['family'])
        for role,cid in w['case_ids'].items():
            q=cases[cid]['question'];ss=spans(q,w['family'])if role=='counterfactual'else shared
            anns={}
            for anchor,text in ss.items():
                matches=list(re.finditer(re.escape(text),q));assert matches,(cid,text)
                match=matches[0]if anchor=='rule_end'else matches[-1]
                anns[anchor]={'text':text,'char_start':match.start(),'char_end':match.end(),'match_count':len(matches),
                    'occurrence':'first'if anchor=='rule_end'else'last'}
            annotations[cid]=anns
    dump(OUT/'annotations.json',annotations)
    worker=ROOT/'experiments/jobs/ct_or_sae_semantic_20261114.py'
    spec={'experiment_id':OUT.name,'client_date':'2026-11-14','parent_experiment':PARENT.name,'worker_sha256':sha(worker),'annotations_sha256':sha(OUT/'annotations.json'),
        'design':'Separate secondary pilot after primary frozen run completes. Annotation from exact shared premise text, not model outputs. First rule premise end and last evidence/second-category premise end, tokenizer offset mapping audited.',
        'diagnostic':'Both K50/K100; fixed late causal sites L63 belief/L62 conditional. Full raw, full SAE code, and residual-error-only paired-control oracle patches; trap only.',
        'steering':'Reuse primary DISCOVERY-selected feature vector and layer/K unchanged; move only intervention token to each semantic end. No evaluation-control information in steering. Evaluate discovery and exposed evaluation separately; no posthoc best-position selection.',
        'scope':'12sourceworlds/36inputs, exact native BF16 OFF. Capture all64layers at two semantic anchors. Revalidate baseline. Expected252fullgenerations.',
        'limitations':['Oracle diagnostics use paired control states.','Only two existing types and already-exposed evaluation; no new generalization claim.','Code patching preserves original error additively but does not exactly clamp reencoded coefficients.','Natural vector transfers unchanged from prompt-end/site where selected, so negative results can reflect feature/position mismatch.']}
    dump(OUT/'spec.json',spec)
    with zipfile.ZipFile(OUT/'bundle.zip','x',compression=zipfile.ZIP_DEFLATED)as z:
        for n in('spec.json','annotations.json'):z.write(OUT/n,n)
        z.write(worker,'worker.py')
    dump(OUT/'bundle_manifest.json',{'bytes':(OUT/'bundle.zip').stat().st_size,'sha256':sha(OUT/'bundle.zip')})
    print(json.dumps({'cases':len(annotations),'semantic_spans':2*len(annotations),'bytes':(OUT/'bundle.zip').stat().st_size}))
if __name__=='__main__':main()
