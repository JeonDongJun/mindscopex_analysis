import copy
from scripts import ct_or_observed_dataset_20261108 as data
from scripts import ct_or_observed_variants_20261108 as variants


def row(model='openai/gpt-6-luna',provider='OpenAI',outcome='correct'):
    return {'model':model,'provider':provider,'grade':{'outcome':outcome},'status':'ok','finish_reason':'stop',
            'generation_id':'generation_'+outcome,'job_id':outcome,'response':outcome,
            'off_evidence':{'reasoning_tokens':0,'trace_fields':[],'visible_thinking_tags':False}}


def test_single_observation_is_sufficient_but_both_responses_must_be_valid():
    w=next(iter(data.original_worlds().values()));c=variants.make(w,2,0);control=copy.deepcopy(c);control['question']=c['matched_control_question']
    assert data.pair_record(w,control,c,row(),row(outcome='lure'),'test',True)
    bad=row(outcome='lure');bad['finish_reason']='length'
    assert data.pair_record(w,control,c,row(),bad,'test',True) is None
    assert data.pair_record(w,control,c,row(),row(outcome='other_incorrect'),'test',True) is None


def test_cross_model_or_provider_mixing_does_not_qualify():
    w=next(iter(data.original_worlds().values()));c=variants.make(w,2,0);control=copy.deepcopy(c)
    assert data.pair_record(w,control,c,row(),row(model='openai/gpt-6.1-terra',outcome='lure'),'test',True) is None
    assert data.pair_record(w,control,c,row(),row(provider='Other',outcome='lure'),'test',True) is None


def test_aggregate_deduplicates_links_and_counts_world_once():
    w=next(iter(data.original_worlds().values()));c=variants.make(w,2,0);control=copy.deepcopy(c)
    p=data.pair_record(w,control,c,row(),row(outcome='lure'),'test',True)
    v,primary=data.aggregate([p,p]);assert len(primary)==1 and len(v)==1 and v[0]['n_positive_observations']==1


def test_all_new_queries_keep_facts_and_target_answers():
    for w in data.original_worlds().values():
        for n in (2,3):
            for i in (0,1):
                c=variants.make(w,n,i)
                assert c['oracle']==w['oracle'] and c['answer_spec']==w['answer_spec']
                assert all(f in c['atomic_facts'] for f in w['atomic_facts'])
                assert c['query'] in c['matched_control_question'] and c['query'] in c['question']
