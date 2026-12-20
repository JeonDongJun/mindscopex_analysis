"""Frozen shallow lexical baselines, without answer text or model activations."""
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/cognitive_traps_type_features_20261103/supplementary_text_baseline'
SOURCE=ROOT/'experiments/assets/cognitive_traps_open_response_v2_30_20261103/en/core.json'
def dump(p,value):p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    OUT.mkdir(exist_ok=True)
    plan={'source_sha256':sha(Path(__file__)),'dataset_sha256':sha(SOURCE),
          'scope':'Shallow type classification, not solving problems or identifying causal SAE features',
          'representations':['question','query'],'tokenizer':'Lowercase ASCII word unigrams; [a-z]+; numbers excluded',
          'classifier':'Multinomial Naive Bayes, alpha1, equal class prior; vocabulary from discovery only',
          'splits':'Original18/6/6 worlds per type, each world4 conditions kept together',
          'primary_metric':'A world is correct when at least3 of4 independently classified conditions have the right type',
          'hyperparameter_search':False,'answers_or_LLM_states_used':False}
    frozen=OUT/'frozen_plan.json'
    if frozen.exists():assert json.loads(frozen.read_text(encoding='utf-8'))==plan
    else:dump(frozen,plan)
    cases=json.loads(SOURCE.read_text(encoding='utf-8'))['cases'];assert len(cases)==1440
    families=sorted({c['family'] for c in cases});index={s:i for i,s in enumerate(families)}
    train=[c for c in cases if c['analysis_design']['analysis_split']=='feature_discovery']
    assert len(train)==864
    results=[];predictions=[]
    for field in ('question','query'):
        counts=[Counter() for _ in families]
        for c in train:counts[index[c['family']]].update(re.findall('[a-z]+',c[field].lower()))
        vocab=sorted(set().union(*(set(x) for x in counts)));lookup={s:i for i,s in enumerate(vocab)}
        table=np.array([[row.get(word,0)+1 for word in vocab] for row in counts],dtype=np.float64)
        logprob=np.log(table/table.sum(1,keepdims=True))
        scores=[]
        for c in cases:
            words=Counter(re.findall('[a-z]+',c[field].lower()));ids=[lookup[x] for x in words if x in lookup]
            freq=np.array([words[vocab[i]] for i in ids],dtype=np.float64)
            score=logprob[:,ids]@freq if ids else np.zeros(12)
            scores.append(score)
        pred=np.array(scores).argmax(1);group={}
        for i,c in enumerate(cases):
            split=c['analysis_design']['analysis_split'];group.setdefault((split,c['scenario_id']),[]).append((i,c))
            predictions.append({'field':field,'case_id':c['case_id'],'scenario_id':c['scenario_id'],
                'split':split,'family':c['family'],'predicted_family':families[pred[i]]})
        for split in ('feature_validation','reserved_test'):
            selected=[rows for (s,_),rows in group.items() if s==split]
            hits=[sum(families[pred[i]]==c['family'] for i,c in rows) for rows in selected]
            results.append({'field':field,'split':split,'n_worlds':len(selected),'correct_worlds_3of4':sum(x>=3 for x in hits),
                            'world_accuracy_3of4':float(np.mean(np.array(hits)>=3)),'case_accuracy':sum(hits)/(len(hits)*4),'discovery_vocabulary_size':len(vocab)})
    dump(OUT/'summary.json',{'status':'complete','results':results,'interpretation':'High scores indicate that type identity is available from words; they do not determine what an SAE feature causally computes.'})
    with (OUT/'case_predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(predictions[0]));w.writeheader();w.writerows(predictions)
    print(json.dumps(results),flush=True)
if __name__=='__main__':main()
