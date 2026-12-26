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
def infer_one(model_id, size, custom_cases=None):
    tokenizer, llm = loaded[model_id]
    cases=CASES[:int(size)] if custom_cases is None else custom_cases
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
# Additional research interface translations.
from locales import TEXT, LANG_CODES
EXTRA_ROWS = [
  [
    "own",
    "Try your own fictional record",
    "Kendi kurmaca kaydını dene",
    "가상 기록 직접 테스트",
    "Tester une notice fictive",
    "测试自定义虚构记录"
  ],
  [
    "own_note",
    "Enter fictional book metadata only. No real people, personal or confidential information. Blank fields mean missing; this is an illustrative comparison, not part of the fixed benchmark.",
    "Yalnızca kurmaca kitap bilgisi girin; kişisel veya gizli veri girmeyin. Boş alan eksik bilgi demektir. Bu karşılaştırma sabit test veri setine dahil değildir.",
    "가상 도서 정보만 입력하세요. 개인 정보나 기밀 정보는 입력하지 마세요. 빈 칸은 누락으로 처리되며 고정 벤치마크에 포함되지 않습니다.",
    "N’utilisez que des métadonnées de livres fictifs, sans données personnelles ou confidentielles. Un champ vide est manquant. Ce test ne fait pas partie du benchmark fixe.",
    "仅输入虚构图书信息，不含个人或机密信息。空字段视为缺失；此测试不属于固定基准。"
  ],
  [
    "book_title",
    "Book title",
    "Kitap başlığı",
    "도서 제목",
    "Titre du livre",
    "书名"
  ],
  [
    "year",
    "Publication year",
    "Yayın yılı",
    "발행 연도",
    "Année de publication",
    "出版年份"
  ],
  [
    "pages",
    "Pages",
    "Sayfa sayısı",
    "페이지 수",
    "Pages",
    "页数"
  ],
  [
    "own_run",
    "Compare this record",
    "Bu kaydı karşılaştır",
    "이 기록 비교",
    "Comparer cette notice",
    "比较此记录"
  ],
  [
    "own_invalid",
    "Use short fictional titles without semicolons/newlines and valid positive years/pages, or leave fields blank.",
    "Noktalı virgül veya satır sonu içermeyen kısa kurmaca başlık, pozitif yıl/sayfa sayısı girin veya boş bırakın.",
    "세미콜론 또는 줄바꿈 없는 짧은 가상 제목과 양의 연도 및 페이지 수를 입력하거나 비워 두세요.",
    "Saisissez des titres fictifs courts sans point-virgule ni saut de ligne, et des nombres positifs, ou laissez vide.",
    "请输入不含分号或换行的简短虚构标题及正整数，或留空。"
  ],
  [
    "audit",
    "Model agreement and joint errors",
    "Model uyumu ve ortak hatalar",
    "모델 일치 및 공동 오류",
    "Accord et erreurs conjointes",
    "模型一致性与共同错误"
  ],
  [
    "audit_note",
    "Agreement is not proof of correctness. Pairwise counts compare complete runs on common cases; invalid output counts as incorrect. No human results are claimed.",
    "Uzlaşma doğruluk kanıtı değildir. İkili sayımlar ortak vakalardaki tamamlanmış çalışmaları karşılaştırır; geçersiz yanıtlar yanlış sayılır. İnsan sonucu iddiası yoktur.",
    "일치는 정답을 보장하지 않습니다. 공통 사례의 완료된 실행을 비교하며 무효 출력은 오답입니다. 인간 결과에 대한 주장은 없습니다.",
    "Un accord ne prouve pas la justesse. Les paires comparent les exécutions terminées sur des cas communs ; les sorties invalides sont des erreurs. Aucun résultat humain.",
    "一致不代表正确。两两比较共同案例上的已完成运行；无效输出计为错误。没有人类实验结论。"
  ],
  [
    "model_a",
    "Model A",
    "Model A",
    "모델 A",
    "Modèle A",
    "模型 A"
  ],
  [
    "model_b",
    "Model B",
    "Model B",
    "모델 B",
    "Modèle B",
    "模型 B"
  ],
  [
    "common",
    "Common cases",
    "Ortak vakalar",
    "공통 사례",
    "Cas communs",
    "共同案例"
  ],
  [
    "agree",
    "Same prediction",
    "Aynı tahmin",
    "동일 예측",
    "Même prédiction",
    "预测相同"
  ],
  [
    "both_correct",
    "Both correct",
    "İkisi de doğru",
    "둘 다 정답",
    "Tous deux corrects",
    "均正确"
  ],
  [
    "both_wrong",
    "Both wrong",
    "İkisi de yanlış",
    "둘 다 오답",
    "Tous deux incorrects",
    "均错误"
  ],
  [
    "a_only",
    "Only A correct",
    "Yalnız A doğru",
    "A만 정답",
    "A seul correct",
    "仅 A 正确"
  ],
  [
    "b_only",
    "Only B correct",
    "Yalnız B doğru",
    "B만 정답",
    "B seul correct",
    "仅 B 正确"
  ],
  [
    "provenance",
    "Reproducibility metadata",
    "Tekrarlanabilirlik bilgileri",
    "재현성 메타데이터",
    "Métadonnées de reproductibilité",
    "可复现性元数据"
  ],
  [
    "reference_only",
    "Rule-based reference",
    "Kural tabanlı referans",
    "규칙 기반 기준",
    "Référence par règles",
    "基于规则的参考"
  ]
]
for i, code in enumerate(LANG_CODES):
    TEXT[code].update({row[0]:row[i+1] for row in EXTRA_ROWS})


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

def provenance():
    import hashlib
    return {'dataset_version':DATASET_VERSION,'rule_sha256':hashlib.sha256(RULE.encode()).hexdigest(),'model_revisions':{m:getattr(llm.config,'_commit_hash',None) for m,(_,llm) in loaded.items()},'max_new_tokens':12,'decoding':'greedy','transformers':transformers.__version__,'torch':str(torch.__version__)}

def custom_record(title,year,pages):
    title=(title or '').strip()
    if len(title)>150 or ';' in title or any(ord(c)<32 for c in title): raise ValueError('title')
    def integer(value):
        value=(value or '').strip()
        if value in ('','-'): return '-'
        if not re.fullmatch(r'[0-9]{1,6}',value) or int(value)<1: raise ValueError('integer')
        return value
    return '; '.join([title or '-',integer(year),integer(pages)])

def run_custom(at,ay,ap,bt,by,bp,selected,lang):
    t=lambda k: tr(k,lang)
    try:
        a=custom_record(at,ay,ap); b=custom_record(bt,by,bp)
    except ValueError:
        raise gr.Error(t('own_invalid'))
    selected=[m for m in MODELS if m in selected]
    if not selected: raise gr.Error(t('choose'))
    gold=reference(a,b)
    case=[('U01','Custom fictional example',a,b,gold)]
    rows=[]; results=[]
    for model in selected:
        try:
            if model not in loaded: raise RuntimeError('unavailable')
            pred,elapsed=infer_one(model,1,case)
            r=pred[0]
            rows.append(r)
            results.append([model,t(r[6]),t(r[8]),round(elapsed,3),t('complete')])
        except Exception as e:
            results.append([model,None,None,None,t('failure')+': '+type(e).__name__])
    return t('reference_only')+': **'+t(gold)+'**',results,pairwise(rows)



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
        json_path.write_text(json.dumps({'dataset':DATASET_VERSION,'transformers':transformers.__version__,'torch':str(torch.__version__),'request_n':int(size),'selected_models':selected,'decoding':'greedy','provenance':provenance(),'pairwise_headers':AUDIT_HEADERS,'pairwise':pairwise(all_rows),'results':reports,'limitation':'Illustrative synthetic cases only; no claims of generalisation or human performance.'},ensure_ascii=False,indent=2),encoding='utf-8')
        summary_text=f'{tr("progress",lang)}: **{index}/{len(selected)}** · {tr("complete",lang)}: {sum(r["status"]=="complete" for r in reports)} · {tr("failure",lang)}: {sum(r["status"]=="failed" for r in reports)}'
        display_rows=[r[:5]+[tr(r[5],lang),tr(r[6],lang),r[7],tr(r[8],lang)] for r in all_rows]
        display_matrices=[[r[0],tr(r[1],lang)]+r[2:] for r in matrices]
        yield (summary_text,chart_html(reports,lang),comparison,display_rows,display_matrices,reports,str(csv_path),str(json_path),pairwise(all_rows))

assert custom_record('Fictional Oak Atlas','2024','120') == 'Fictional Oak Atlas; 2024; 120'
assert custom_record('', '', '') == '-; -; -'
assert reference('Fictional Oak Atlas; 2024; 120','Fictional Oak Atlas; 2024; 125') == 'CONFLICT'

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
                gr.Markdown('### '+t('audit')+'\n\n'+t('audit_note'))
                audit=gr.Dataframe(headers=[t(k) for k in AUDIT_HEADERS],interactive=False)
                button.click(run_suite,inputs=[size,models,language],outputs=[summary,chart,comparison,table,matrix,metrics,csv_file,json_file,audit],concurrency_limit=1,api_name=False)
            with gr.Tab(t('own'),id=3):
                gr.Markdown(t('own_note'))
                with gr.Row():
                    with gr.Column():
                        gr.Markdown('### '+t('Candidate'))
                        at=gr.Textbox(value='Fictional Oak Atlas',label=t('book_title'),max_lines=1,interactive=True)
                        ay=gr.Textbox(value='2024',label=t('year'),max_lines=1,interactive=True)
                        ap=gr.Textbox(value='120',label=t('pages'),max_lines=1,interactive=True)
                    with gr.Column():
                        gr.Markdown('### '+t('Evidence'))
                        bt=gr.Textbox(value='Fictional Oak Atlas',label=t('book_title'),max_lines=1,interactive=True)
                        by=gr.Textbox(value='2024',label=t('year'),max_lines=1,interactive=True)
                        bp=gr.Textbox(value='125',label=t('pages'),max_lines=1,interactive=True)
                own_models=gr.CheckboxGroup(choices=MODELS,value=MODELS,label=t('registry'),interactive=True)
                own_button=gr.Button(t('own_run'),variant='primary')
                own_ref=gr.Markdown(t('empty'))
                own_results=gr.Dataframe(headers=[t(k) for k in ['Model','Prediction','Outcome','Seconds','Status']],interactive=False)
                gr.Markdown('### '+t('audit'))
                own_audit=gr.Dataframe(headers=[t(k) for k in AUDIT_HEADERS],interactive=False)
                own_button.click(run_custom,[at,ay,ap,bt,by,bp,own_models,language],[own_ref,own_results,own_audit],concurrency_limit=1,api_name=False)
            with gr.Tab(t('dataset'),id=1):
                gr.Markdown('### '+t('rule')+'\n'+t('rule_explanation')+'\n\n'+RULE)
                gr.Dataframe(value=[list(r[:4])+[t(r[4])] for r in CASES],headers=[t(k) for k in HEADERS[:5]],interactive=False)
            with gr.Tab(t('limits'),id=2):
                gr.Markdown(t('scope'))
                gr.JSON(value={'loaded_models':list(loaded),'load_failures':load_errors,'dataset':DATASET_VERSION},label=t('startup'))
                gr.JSON(value=provenance(),label=t('provenance'))
app.queue(max_size=8).launch()
