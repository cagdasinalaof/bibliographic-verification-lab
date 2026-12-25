import csv
import json
import re
import tempfile
import time
from collections import Counter
from pathlib import Path
import gradio as gr
import spaces
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM

MODELS = ['Qwen/Qwen2.5-1.5B-Instruct', 'HuggingFaceTB/SmolLM2-1.7B-Instruct', 'TinyLlama/TinyLlama-1.1B-Chat-v1.0']
DATASET_VERSION = 'public-synthetic-v1.0'
LABELS = ['MATCH', 'REVIEW', 'CONFLICT']
HEADERS = ['ID','Category','Candidate','Evidence','Reference','Prediction','Raw model response','Outcome']
# Separate demonstration set: fictional titles; no private research examples.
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

assert len({r[0] for r in CASES}) == 24
assert all(reference(a,b)==gold for _,_,a,b,gold in CASES)
assert Counter(r[-1] for r in CASES) == Counter({'MATCH':8,'REVIEW':8,'CONFLICT':8})

# Each model is loaded independently; failure does not prevent other models from running.
loaded = {}
load_errors = {}
for model_id in MODELS:
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        tokenizer.padding_side = 'left'
        if tokenizer.pad_token_id is None: tokenizer.pad_token = tokenizer.eos_token
        llm = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation='sdpa').cuda().eval()
        loaded[model_id] = (tokenizer, llm)
    except Exception as e:
        load_errors[model_id] = type(e).__name__ + ': ' + str(e)[:300]
        print('Model load failed:', model_id, load_errors[model_id], flush=True)

@spaces.GPU(duration=40)
@torch.inference_mode()
def infer_one(model_id, size):
    tokenizer, llm = loaded[model_id]
    cases=CASES[:int(size)]
    rows=[]
    start=time.monotonic()
    for offset in range(0,len(cases),6):
        batch=cases[offset:offset+6]
        # A single user turn works for chat templates that do not support system roles.
        prompts=[tokenizer.apply_chat_template([{'role':'user','content':RULE+'\nCandidate: '+a+'\nEvidence: '+b}], tokenize=False,add_generation_prompt=True) for _,_,a,b,_ in batch]
        inputs=tokenizer(prompts,return_tensors='pt',padding=True,add_special_tokens=False).to('cuda')
        out=llm.generate(**inputs,max_new_tokens=12,do_sample=False,pad_token_id=tokenizer.pad_token_id)
        predictions=tokenizer.batch_decode(out[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)
        for (ident,category,a,b,gold),raw in zip(batch,predictions):
            normalized=raw.strip().upper()
            label=normalized if re.fullmatch(r'MATCH|REVIEW|CONFLICT',normalized) else 'INVALID'
            rows.append([model_id,ident,category,a,b,gold,label,raw.strip(),'Correct' if label==gold else 'Incorrect'])
    return rows, time.monotonic()-start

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


from locales import LANGUAGES, tr

def chart_html(reports, lang):
    from html import escape
    t=lambda k: escape(tr(k,lang))
    cards=[]
    for report in reports:
        name=escape(report['model'])
        if report['status']!='complete':
            cards.append(f'<div style="border:1px solid #d1d5db;border-radius:12px;padding:14px;margin:10px 0"><strong>{name}</strong><p>{t("failed")}</p></div>')
            continue
        n=report['n']; c=report['correct']; inv=report['invalid_outputs']; wrong=n-c-inv
        cp=100*c/n; wp=100*wrong/n; ip=100*inv/n
        def bar(key,value,colour):
            return f'<div style="margin:8px 0"><span>{t(key)} — {value:.1f}%</span><div style="background:#e5e7eb;height:16px;border-radius:8px;overflow:hidden"><div style="width:{value:.1f}%;background:{colour};height:16px"></div></div></div>'
        donut=f'<div style="display:flex;gap:18px;align-items:center;flex-wrap:wrap;margin:12px 0"><div role="img" aria-label="{t("Correct")} {c}, {t("Incorrect")} {wrong}, {t("Invalid")} {inv}" style="width:94px;height:94px;border-radius:50%;background:conic-gradient(#059669 0% {cp:.3f}%,#f59e0b {cp:.3f}% {cp+wp:.3f}%,#dc2626 {cp+wp:.3f}% 100%);border:1px solid #64748b"></div><div><div style="color:#059669">● {t("Correct")} {c}/{n}</div><div style="color:#b45309">● {t("Incorrect")} {wrong}/{n}</div><div style="color:#dc2626">● {t("Invalid")} {inv}/{n}</div></div></div>'
        details=' · '.join(f'{t(label)}: {report[key]}' for label,key in [('Missed conflicts','missed_conflicts'),('False conflict flags','false_conflict_flags'),('Missed reviews','missed_reviews')])
        cards.append(f'<div style="border:1px solid #d1d5db;border-radius:12px;padding:16px;margin:10px 0"><strong>{name}</strong>{bar("Accuracy",100*report["accuracy"],"#2563eb")}{bar("Macro F1",100*report["macro_f1"],"#059669")}{bar("Invalid",ip,"#dc2626")}{donut}<small>{details}</small></div>')
    return f'<section><h3>{t("overview")}</h3>'+''.join(cards)+'</section>'

def run_suite(size,selected,lang):
    selected=[m for m in MODELS if m in selected]
    if not selected:
        raise gr.Error(tr('choose',lang))
    run_folder=Path(tempfile.mkdtemp(prefix='catalogue_suite_'))
    all_rows=[]; reports=[]; comparison=[]; matrices=[]
    for index,model_id in enumerate(selected,1):
        try:
            if model_id not in loaded: raise RuntimeError(load_errors.get(model_id,'Model unavailable'))
            rows,elapsed=infer_one(model_id,size)
            report=analyse(model_id,rows,elapsed)
            all_rows.extend(rows)
            # Each completed run is written before the next model starts.
            with (run_folder/f'model_{index:02d}.csv').open('w',encoding='utf-8-sig',newline='') as f:
                w=csv.writer(f); w.writerow(['Model']+HEADERS); w.writerows(rows)
            comparison.append([model_id,tr('complete',lang),report['n'],report['correct'],report['accuracy'],report['macro_f1'],report['missed_conflicts'],report['false_conflict_flags'],report['missed_reviews'],report['invalid_outputs'],report['seconds']])
            matrices.extend([[model_id,g]+[report['confusion_matrix'][g][p] for p in LABELS+['INVALID']] for g in LABELS])
        except Exception as e:
            report={'status':'failed','model':model_id,'error':type(e).__name__+': '+str(e)[:300]}
            comparison.append([model_id,tr('failure',lang)+': '+type(e).__name__,0,None,None,None,None,None,None,None,None])
        reports.append(report)
        prefix=f'checkpoint_{index:02d}'
        csv_path=run_folder/(prefix+'_cases.csv'); json_path=run_folder/(prefix+'_metrics.json')
        with csv_path.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f); w.writerow(['Model']+HEADERS); w.writerows(all_rows)
        json_path.write_text(json.dumps({'dataset':DATASET_VERSION,'transformers':transformers.__version__,'torch':str(torch.__version__),'request_n':int(size),'selected_models':selected,'decoding':'greedy','results':reports,'limitation':'Illustrative synthetic cases only; no claims of generalisation or human performance.'},ensure_ascii=False,indent=2),encoding='utf-8')
        summary_text=f'{tr("progress",lang)}: **{index}/{len(selected)}** · {tr("complete",lang)}: {sum(r["status"]=="complete" for r in reports)} · {tr("failure",lang)}: {sum(r["status"]=="failed" for r in reports)}'
        display_rows=[r[:5]+[tr(r[5],lang),tr(r[6],lang),r[7],tr(r[8],lang)] for r in all_rows]
        display_matrices=[[r[0],tr(r[1],lang)]+r[2:] for r in matrices]
        yield (summary_text,chart_html(reports,lang),comparison,display_rows,display_matrices,reports,str(csv_path),str(json_path))

with gr.Blocks(title='Bibliographic Verification Lab') as app:
    language=gr.Radio(choices=[tuple(row) for row in LANGUAGES],value='en',label='Language / Dil / 언어 / Langue / 语言',interactive=True)
    @gr.render(inputs=language)
    def interface(lang):
        t=lambda key: tr(key,lang)
        gr.Markdown('# '+t('title')+'\n**Çağdaş İNAL**\n\n'+t('intro'))
        with gr.Tabs(selected=0):
            with gr.Tab(t('comparison'),id=0):
                gr.Markdown(t('how'))
                models=gr.CheckboxGroup(choices=MODELS,value=MODELS,label=t('registry'),interactive=True)
                size=gr.Radio(choices=['6','12','24'],value='6',label=t('size'),interactive=True)
                button=gr.Button(t('run'),variant='primary')
                summary=gr.Markdown(t('empty'))
                chart=gr.HTML(value='<p>'+t('chart_empty')+'</p>')
                comparison=gr.Dataframe(headers=[t(k) for k in ['Model','Status','N','Correct','Accuracy','Macro F1','Missed conflicts','False conflict flags','Missed reviews','Invalid','Seconds']],interactive=False)
                table=gr.Dataframe(headers=[t(k) for k in ['Model']+HEADERS],interactive=False)
                gr.Markdown('### '+t('matrix'))
                matrix=gr.Dataframe(headers=[t(k) for k in ['Model','Reference','MATCH','REVIEW','CONFLICT','INVALID']],interactive=False)
                with gr.Row():
                    csv_file=gr.File(label=t('csv'),interactive=False)
                    json_file=gr.File(label=t('json'),interactive=False)
                metrics=gr.JSON(label=t('metrics'))
                button.click(run_suite,inputs=[size,models,language],outputs=[summary,chart,comparison,table,matrix,metrics,csv_file,json_file],concurrency_limit=1,api_name=False)
            with gr.Tab(t('dataset'),id=1):
                gr.Markdown('### '+t('rule')+'\n'+t('rule_explanation')+'\n\n'+RULE)
                gr.Dataframe(value=[list(r[:4])+[t(r[4])] for r in CASES],headers=[t(k) for k in HEADERS[:5]],interactive=False)
            with gr.Tab(t('limits'),id=2):
                gr.Markdown(t('scope'))
                gr.JSON(value={'loaded_models':list(loaded),'load_failures':load_errors,'dataset':DATASET_VERSION},label=t('startup'))
app.queue(max_size=8).launch()
