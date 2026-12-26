"""Shared fixed synthetic dataset and exact comparator/metrics. No network or GPU dependencies."""
from collections import Counter

MODELS = ['Qwen/Qwen2.5-1.5B-Instruct', 'HuggingFaceTB/SmolLM2-1.7B-Instruct', 'TinyLlama/TinyLlama-1.1B-Chat-v1.0']

DATASET_VERSION = 'public-synthetic-v1.0'

LABELS = ['MATCH', 'REVIEW', 'CONFLICT']

HEADERS = ['ID','Category','Candidate','Evidence','Reference','Prediction','Raw model response','Outcome']

CASES = [
('D01','Exact match','Paper Lantern Atlas; 2024; 116','Paper Lantern Atlas; 2024; 116','MATCH'),
('D02','Missing pages','The Violet Index; 2019; -','The Violet Index; 2019; 207','REVIEW'),
('D03','Year conflict','A Garden of Glass; 2018; 144','A Garden of Glass; 2020; 144','CONFLICT'),
('D04','Title case','Moonlit Terraces; 2023; 125','moonlit terraces; 2023; 125','MATCH'),
('D05','Missing evidence title','The Copper Orchard; 2022; 191','-; 2022; 191','REVIEW'),
('D06','Conflict despite missing field','Maps of Lichen; -; 92','Maps of Lichen; 2021; 97','CONFLICT'),
('D07','Whitespace','A  Letter of Ferns; 2017; 38','A Letter of Ferns; 2017; 38','MATCH'),
('D08','Missing year','The Amber Lane; 2021; 312','The Amber Lane; -; 312','REVIEW'),
('D09','Punctuation conflict','Waves, Sand and Sky; 2022; 98','Waves Sand and Sky; 2022; 98','CONFLICT'),
('D10','Numeric formatting','Twelve Rain Gardens; 02019; 0088','Twelve Rain Gardens; 2019; 88','MATCH'),
('D11','Missing on both sides','-; 2025; 75','-; 2025; 75','REVIEW'),
('D12','Page conflict','Orchids in Snow; 2024; 104','Orchids in Snow; 2024; 140','CONFLICT'),
('D13','Mixed normalisation','  A BLUE THREAD ; 2020; 102','a blue thread; 02020; 0102','MATCH'),
('D14','Missing candidate title','-; 2020; 63','Parchment and Dew; 2020; 63','REVIEW'),
('D15','Spelling conflict','Saffron Hills; 2015; 75','Saffron Hils; 2015; 75','CONFLICT'),
('D16','Exact punctuation','Clouds: A Field Guide; 2011; 212','Clouds: A Field Guide; 2011; 212','MATCH'),
('D17','Multiple missing fields','Hearthside Stories; -; -','Hearthside Stories; 2023; 217','REVIEW'),
('D18','Word order conflict','Blue River Stones; 2022; 135','River Blue Stones; 2022; 135','CONFLICT'),
('D19','Case and spaces','The  NIGHT Meadow; 2016; 310','the night meadow; 2016; 310','MATCH'),
('D20','Evidence absent','The Silent Bell; 2021; 170','-; -; -','REVIEW'),
('D21','Title conflict despite missing','Silver Path; 2023; -','Golden Path; 2023; 90','CONFLICT'),
('D22','Exact numeric match','Winter Violets; 2025; 77','Winter Violets; 2025; 77','MATCH'),
('D23','Missing evidence pages','Cedar and Rain; 2018; 55','Cedar and Rain; 2018; -','REVIEW'),
('D24','Multiple conflicts','Green Lantern; 2013; 81','Green Lanterns; 2014; 82','CONFLICT'),
]

RULE = ('Compare fictional catalogue records: fields in order title; year; pages. All three fields are required. '
        'For title only, trim and collapse whitespace and ignore case; never change spelling, punctuation or word order. '
        'Compare years and page counts numerically. A dash means missing. '
        'If any corresponding pair of nonmissing values disagrees, output CONFLICT even if another field is missing. '
        'Otherwise if either record has a missing value, output REVIEW. Otherwise output MATCH. '
        'Return exactly one label MATCH, REVIEW or CONFLICT. Do not infer missing data.')

def reference(a,b):
    def parse(s):
        title,year,pages=[x.strip() for x in s.split(';')]
        return [None if title=='-' else ' '.join(title.split()).casefold(), None if year=='-' else int(year),None if pages=='-' else int(pages)]
    x,y=parse(a),parse(b)
    if any(u is not None and v is not None and u != v for u,v in zip(x,y)): return 'CONFLICT'
    return 'REVIEW' if any(u is None for u in x+y) else 'MATCH'

def analyse(model_id,rows,elapsed):
    n=len(rows)
    pred_labels=LABELS+['INVALID']
    cm={g:{p:sum(r[5]==g and r[6]==p for r in rows) for p in pred_labels} for g in LABELS}
    correct=sum(r[-1]=='Correct' for r in rows)
    missed=sum(r[5]=='CONFLICT' and r[6]!='CONFLICT' for r in rows)
    false_alarm=sum(r[5]!='CONFLICT' and r[6]=='CONFLICT' for r in rows)
    missed_review=sum(r[5]=='REVIEW' and r[6]!='REVIEW' for r in rows)
    invalid=sum(r[6]=='INVALID' for r in rows)
    f1=[]
    for label in LABELS:
        tp=cm[label][label]; fp=sum(cm[g][label] for g in LABELS if g!=label); fn=sum(cm[label][p] for p in pred_labels if p!=label)
        f1.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
    return {'status':'complete','model':model_id,'n':n,'correct':correct,'accuracy':round(correct/n,4),'macro_f1':round(sum(f1)/3,4),'missed_conflicts':missed,'false_conflict_flags':false_alarm,'missed_reviews':missed_review,'invalid_outputs':invalid,'seconds':round(elapsed,3),'confusion_matrix':cm}

def pairwise(rows):
    from itertools import combinations
    by_model={}
    for r in rows:
        by_model.setdefault(r[0],{})[r[1]]=(r[5],r[6])
    output=[]
    for a,b in combinations(by_model,2):
        pairs=[(by_model[a][k],by_model[b][k]) for k in sorted(by_model[a].keys() & by_model[b].keys())]
        ac=[x[0]==x[1] for x,y in pairs]; bc=[y[0]==y[1] for x,y in pairs]
        output.append([a,b,len(pairs),sum(x[1]==y[1] for x,y in pairs),sum(x and y for x,y in zip(ac,bc)),sum(not x and not y for x,y in zip(ac,bc)),sum(x and not y for x,y in zip(ac,bc)),sum(y and not x for x,y in zip(ac,bc))])
    return output

AUDIT_HEADERS=['model_a','model_b','common','agree','both_correct','both_wrong','a_only','b_only']

