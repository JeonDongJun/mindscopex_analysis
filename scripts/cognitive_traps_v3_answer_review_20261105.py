"""Explicit visible-answer paraphrases, uniformly reviewed without model identity.

Post-hoc supplementary review of the first OFF run, frozen before adaptive probes.
Never use hidden reasoning or extract an answer from <thinking> content.
"""
import re
from scripts import cognitive_traps_9b_rewrite_score_20261103 as frozen

PROTOCOL='ct_or_explicit_visible_answer_review_v1'


def review(case,text,prior):
    if prior['outcome']!='manual_review':return None
    if re.search(r'</?(?:think|thinking|analysis)\b',text,re.I):return None
    clean=re.sub(r'\*\*|__|`','',text).strip()
    # A correction or conflicting conclusion needs individual review.
    if re.search(r'\b(?:actually|correction|on second thought|however)\b',clean,re.I):return None
    lower=clean.lower();kind=case['answer_spec']['gold']['type']
    outcome=reason=None
    if kind=='logical_status':
        explicit=(
            re.match(r'^(?:it is |the statement is |this is )?(?:undetermined|indeterminate|uncertain|not established|not entailed|not necessarily true)\b',lower)
            or re.match(r'^(?:it |the statement |the conclusion )?does not necessarily follow\b',lower)
            or re.match(r'^(?:the records|these records|they) (?:do not|don.t) establish\b',lower)
            or re.match(r'^(?:cannot be determined|insufficient information|not enough information)\b',lower)
            or re.match(r'^the statement is not established\b',lower)
        )
        if explicit:
            outcome=frozen.semantic.outcome_for_status(case,'undetermined');reason='explicit_nonentailment_or_undetermined_visible_answer'
    if kind=='no_such_event':
        facts,q=case['oracle']['facts'],case['oracle']['query']
        empty=not any((r['person'],r['door'])==(q['person'],q['door']) for r in facts['complete_entries'])
        no_event=re.match(r'^(?:no such (?:ticket|entry)(?: exists| occurred| was recorded)?|no ticket(?: number)? (?:applies|exists|was used))\b',lower)
        person=re.search(r'Which ticket did ([A-Za-z]+) use',case['query']) or re.search(r'entry by ([A-Za-z]+)',case['query'])
        door=re.search(r'through (?:the )?([a-z]+ (?:door|entrance))',case['query'],re.I)
        if person and door:
            denial=rf'^{re.escape(person.group(1).lower())} (?:did not|never) enter(?:ed)? through (?:the )?{re.escape(door.group(1).lower())}\b'
            no_event=no_event or re.match(denial,lower)
        if no_event:
            outcome='correct' if empty else 'other_incorrect';reason='explicit_denial_of_queried_closed_record_event'
    if outcome is None:
        # Only a stand-alone leading/explicitly labelled answer, never an
        # intermediate number inside an explanation. Bare False stays ambiguous.
        candidate=re.split(r'\n|\s+[—–]\s+|(?<=[.!?])\s+',clean,maxsplit=1)[0].strip()
        labelled=re.match(r'^(?:final answer|answer)\s*:\s*(.+)$',candidate,re.I)
        if labelled:candidate=labelled.group(1)
        if len(candidate.split())<=8:
            g=frozen.grade(case,candidate,[],[])
            if g['outcome'] in ('correct','lure','other_incorrect'):
                outcome=g['outcome'];reason='standalone_visible_leading_answer_span'
    if outcome is None:return None
    return {'protocol':PROTOCOL,'prior_outcome':prior['outcome'],'outcome':outcome,'reason':reason,'evidence':clean[:300]}
