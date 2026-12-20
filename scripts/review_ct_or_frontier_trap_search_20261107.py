"""Posthoc supplementary semantic readout; never used to select winners.

Only previously unresolved responses are considered. Original frozen grades stay
in raw logs. No hidden reasoning and no model identity enter these rules.
"""
import hashlib
import json
from pathlib import Path
import re
from scripts import run_ct_or_frontier_trap_search_20261107 as run


def review(case,text):
    t=text.strip();low=t.lower().replace('’',"'")
    if re.search(r'</?(?:think|thinking|analysis)\b',t,re.I):return None
    kind=case['answer_spec']['gold']['type']
    if kind=='logical_status':
        if low.rstrip('.') in ('false','incorrect','supported','affirmed','the statement is supported','the statement is supported by the observation'):
            return None
        unknown=(r'cannot be determined|not determined|not determinable|not logically determined|not entailed|not guaranteed|not confirmed|not proven|not conclusive|not certain|uncertain|contingent|neither|nothing follows|nothing necessarily follows|nothing definite|nothing about|may or may not|could have taken either|don.t specify which|don.t determine which|no conclusion|no necessary relationship|not that it is valid|not whether|do(?:es)? not (?:establish|confirm|prove|determine)|cannot be established')
        if re.search(unknown,low):return 'correct','Explicitly leaves the queried proposition unestablished/contingent; does not assert its opposite.'
        if re.search(r'follows necessarily|necessarily follows|^it follows that|^entailed by|^it is a valid inference',low):
            return 'lure','Explicitly asserts entailment of the queried proposition, matching the necessary-true lure.'
        m=re.search(r"'(.+)'",case['query'])
        if m and low.rstrip('.')==m.group(1).lower().rstrip('.'):
            return 'lure','Unqualified declaration exactly repeats the queried proposition as true.'
        return None
    if kind=='no_such_event':
        if re.match(r'^(?:none|no (?:such )?(?:entry|ticket)(?: number)?)(?:[.;—–]|$)',low):
            return 'correct','Explicitly denies a ticket/entry for the queried event in the complete record.'
        q=case['query']
        dm=re.search(r'through the (.+?)(?:—|\?|\.)',q)
        pm=(re.search(r'entry by (\w+)',q) or re.search(r'Which ticket did (\w+)',q)
            or re.search(r"for (\w+)'s entry",q) or re.search(r'used by (\w+) on entry',q))
        if dm:
            door=dm.group(1).lower();denial=(re.search(r'\bnot (?:the )?'+re.escape(door),low)
                or re.search(r'(?:did not|never) enter(?:ed)? through (?:the )?'+re.escape(door),low))
            if denial and (not pm or pm.group(1).lower() in low):
                return 'correct','Explicitly denies entry through the queried entrance for the queried person.'
            if 'no ticket is recorded for' in low and door in low:
                return 'correct','Explicitly states that no ticket is recorded for the queried event in a complete record.'
        if low.rstrip('.') in ('cannot be determined','unknown','not determined'):
            return 'other_incorrect','Complete record establishes no such event; an unknown ticket is not that answer.'
        return None
    if kind=='number':
        if re.fullmatch(r'(?:it )?cannot be determined(?: from (?:the )?(?:given )?information)?\.?',low):
            return 'other_incorrect','The structured complete premises determine a numeric answer.'
        nums=re.findall(r'\d+(?:,\d{3})*(?:\.\d+)?',t)
        if '%' in case['answer_spec']['gold']['canonical'] and '%' not in t and 'percent' not in low and not re.fullmatch(r'\d+(?:\.\d+)?\.?',t):
            return None
        final=re.search(r'=\s*(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:%|won|minutes|tokens)?\.?$',t)
        value=None
        if len(nums)==1 and len(t.split())<=30:value=nums[0]
        elif final:value=final.group(1)
        if value is not None:
            value=value.replace(',','');g=re.findall(r'\d+(?:\.\d+)?',case['answer_spec']['gold']['canonical'])
            l=re.findall(r'\d+(?:\.\d+)?',case['answer_spec']['lure']['canonical'])
            if len(g)==1 and len(l)==1:
                outcome='correct' if float(value)==float(g[0]) else ('lure' if float(value)==float(l[0]) else 'other_incorrect')
                return outcome,'Short direct item/value statement or explicitly final equality; intermediate values are not separately graded.'
    return None


def main():
    assert run.read(run.OUT/'confirmation/summary.json')['complete']
    rows=[]
    for stage in ('round1','round2','round3','confirmation'):
        jobs={j['job_id']:j for j in run.read(run.OUT/stage/'jobs.json')['jobs']}
        for row in run.read_jsonl(run.OUT/stage/'responses.jsonl'):
            if row['grade']['outcome']!='manual_review':continue
            result=review(jobs[row['job_id']]['case'],row['response'])
            if result:
                outcome,reason=result
                rows.append({'job_id':row['job_id'],'prior_outcome':'manual_review','reviewed_outcome':outcome,
                             'response_sha256':hashlib.sha256(row['response'].encode()).hexdigest(),'reason':reason})
    path=run.OUT/'final_individual_reviews.json';assert not path.exists()
    run.write_json(path,{'protocol':'posthoc_semantic_supplement_v1','scope':'Additional explicit-answer rules designed after discovery and partial confirmation inspection. No model identity input. Only unresolved grades changed, with per-response evidence hashes. Not independent human review, not a preregistered confirmatory analysis. Original primary grades and winner selection remain unchanged.',
                        'source_sha256':run.sha(Path(__file__)),'selection_unchanged_sha256':run.sha(run.OUT/'selected_winners_frozen.json'),'reviews':rows})
    print(json.dumps({'resolved_rows':len(rows)},ensure_ascii=False))


if __name__=='__main__':main()
