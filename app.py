import csv
import json
import re
import tempfile
import time
from collections import Counter
from pathlib import Path
from bvl_credit import credit_html, credit_js
from bvl_brand import logo_masthead
from evidence_network import evidence_network_html
from analytics_consent import consent_html, consent_head
import gradio as gr
import spaces
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
from benchmark_core import MODELS, DATASET_VERSION, LABELS, HEADERS, CASES, RULE, reference, analyse, pairwise, AUDIT_HEADERS
from provider_catalog import public_rows, CATALOG
from gateway_client import remote_choices, hosted_selected, configured_url, submit_remote, submit_many, MAX_HOSTED_MODELS

# Separate demonstration set: fictional titles; no private research examples.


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

def run_custom(at,ay,ap,bt,by,bp,selected,lang,capture=False):
    t=lambda k: tr(k,lang)
    try:
        a=custom_record(at,ay,ap); b=custom_record(bt,by,bp)
    except ValueError:
        raise gr.Error(t('own_invalid'))
    selected=[m for m in MODELS if m in (selected or [])]
    if not selected: raise gr.Error(t('choose'))
    gold=reference(a,b)
    case=[('U01','Custom fictional example',a,b,gold)]
    rows=[]; results=[]; canonical=[]
    for model in selected:
        try:
            if model not in loaded: raise RuntimeError('unavailable')
            pred,elapsed=infer_one(model,1,case)
            r=pred[0]
            rows.append(r)
            results.append([model,t(r[6]),t(r[8]),round(elapsed,3),t('complete')])
            canonical.append([model,r[6],r[8],round(elapsed,3),"complete"])
        except Exception as e:
            results.append([model,None,None,None,t('failure')+': '+type(e).__name__])
            canonical.append([model,None,None,None,'failure:'+type(e).__name__])
    displayed=(t('reference_only')+': **'+t(gold)+'**',results,pairwise(rows))
    return (*displayed,{'gold':gold,'results':canonical,'pairs':pairwise(rows)}) if capture else displayed



def chart_html(reports, lang):
    from html import escape
    t=lambda k: escape(tr(k,lang))
    cards=[]
    for report in reports:
        name=escape(report['model'])
        if report['status']!='complete':
            cards.append(f'<div class="bvl-card"><strong class="bvl-card-title">{name}</strong><p>{t("failed")}</p></div>')
            continue
        n=report['n']; c=report['correct']; inv=report['invalid_outputs']; wrong=n-c-inv
        cp=100*c/n; wp=100*wrong/n; ip=100*inv/n
        def bar(key,value,colour):
            return f'<div class="bvl-bar"><span>{t(key)} — {value:.1f}%</span><div class="bvl-track"><div class="bvl-barfill {colour}" style="width:{value:.1f}%"></div></div></div>'
        donut=f'<div class="bvl-donut-row"><div role="img" aria-label="{t("Correct")} {c}, {t("Incorrect")} {wrong}, {t("Invalid")} {inv}" class="bvl-donut" style="--correct:{cp:.3f}%;--through-wrong:{cp+wp:.3f}%"></div><div><div class="bvl-positive">● {t("Correct")} {c}/{n}</div><div class="bvl-warn">● {t("Incorrect")} {wrong}/{n}</div><div class="bvl-danger">● {t("Invalid")} {inv}/{n}</div></div></div>'
        details=' · '.join(f'{t(label)}: {report[key]}' for label,key in [('Missed conflicts','missed_conflicts'),('False conflict flags','false_conflict_flags'),('Missed reviews','missed_reviews')])
        cards.append(f'<div class="bvl-card"><strong class="bvl-card-title">{name}</strong><div class="bvl-kpi"><strong>{100*report["accuracy"]:.1f}%</strong><span>{t("Accuracy")} · {c}/{n} {t("Correct")}</span></div>{bar("Accuracy",100*report["accuracy"],"bvl-accuracy")}{bar("Macro F1",100*report["macro_f1"],"bvl-f1")}{bar("Invalid",ip,"bvl-invalid")}{donut}<small>{details}</small></div>')
    return f'<section class="bvl-chart"><h3>{t("overview")}</h3><div class="bvl-grid">'+''.join(cards)+'</div></section>'

def gateway_ui_prepare(size,selected,username,password,confirm,lang):
    # Runs synchronously without Gradio queue; no credential goes into State or queued GPU callback.
    try:
        result=submit_many(size,selected,username,password,confirm)
    except Exception:
        result={"status":"failed","models":[],"error":"gateway_error"}
    status=result.get("status")
    if status=="none": message=tr("hosted_no_selection",lang)
    elif status=="complete": message=tr("hosted_complete",lang)
    elif status=="partial": message=tr("hosted_partial",lang)
    else: message=tr("hosted_failure",lang)+" ("+result.get("error","gateway_error")+")"
    # Clear the username/password and run confirmation on both success and failure.
    return result,"","",False,message


def gateway_ui_selection(local,nvidia,cloudflare,size,lang,previous=None):
    selected=(local or [])+(nvidia or [])+(cloudflare or [])
    count=len(hosted_selected(selected))
    remote=count>0
    notice=t_batch(lang,count,len(local or []))
    permitted=bool(selected) and count<=MAX_HOSTED_MODELS
    # Selecting a model never opens the password dialog. Only an explicit run click does.
    return (selected,gr.update(visible=False),gr.update(value="6" if remote else size,interactive=not remote),
            "","",False,notice,gr.update(visible=not remote,interactive=permitted),gr.update(value=modal_text(lang,1),visible=remote,interactive=permitted),notice)


from access_forms import access_form
def modal_text(lang,index):
    texts={
        "en":("Protected model access","Review access & run","Sign in and run comparison","Back to model selection","Request access","Access applications are not open yet. No personal data is collected."),
        "tr":("Korumalı model erişimi","Erişimi incele ve çalıştır","Giriş yap ve karşılaştır","Model seçimine dön","Erişim başvurusu","Erişim başvuruları henüz açık değil. Kişisel veri toplanmaz."),
        "ko":("보호된 모델 접근","접근 검토 및 실행","로그인 및 비교 실행","모델 선택으로 돌아가기","접근 신청","아직 신청을 받지 않습니다. 개인정보를 수집하지 않습니다."),
        "fr":("Accès protégé aux modèles","Vérifier l’accès et exécuter","Se connecter et comparer","Revenir à la sélection","Demander un accès","Les demandes ne sont pas encore ouvertes. Aucune donnée personnelle n'est collectée."),
        "zh":("受保护的模型访问","审核访问并运行","登录并运行比较","返回模型选择","申请访问","访问申请暂未开放。不收集个人数据。")}
    return texts.get(lang,texts["en"])[index]


RUN_STATE_COPY={
    "en":("Comparison running. Please wait; no further sign-in is needed for this run.","Start a new protected comparison"),
    "tr":("Karşılaştırma çalışıyor. Lütfen bekleyin; bu koşu için yeniden giriş gerekmiyor.","Yeni korumalı karşılaştırma başlat"),
    "ko":("비교 실행 중입니다. 이번 실행에서는 다시 로그인할 필요가 없습니다.","새 보호 비교 시작"),
    "fr":("Comparaison en cours. Aucune autre connexion n’est nécessaire pour cette exécution.","Lancer une nouvelle comparaison protégée"),
    "zh":("比较正在运行，本次无需再次登录。","开始新的受保护比较"),
}
def hosted_begin(lang):
    busy=RUN_STATE_COPY.get(lang,RUN_STATE_COPY["en"])[0]
    return gr.update(visible=False),gr.update(interactive=False),gr.update(interactive=False),gr.update(interactive=False),gr.update(interactive=False),gr.update(interactive=False),busy

def hosted_finish(lang,selected):
    active=bool(hosted_selected(selected))
    label=RUN_STATE_COPY.get(lang,RUN_STATE_COPY["en"])[1]
    return gr.update(visible=False),gr.update(interactive=True),gr.update(value=label,visible=active,interactive=active),gr.update(interactive=True),gr.update(interactive=True),gr.update(interactive=True)

def close_modal():
    return gr.update(visible=False),"","",False


def modal_prepare(size,selected,username,password,confirm,lang):
    return (*gateway_ui_prepare(size,selected,username,password,confirm,lang),gr.update(visible=False))


def t_batch(lang,count,local_count=3):
    copies={
        "en":("Selected local: {l} · Hosted: {n}. Estimated API calls: {c}. Personal daily cap: 60; provider capacity is separate. Select at most 10 hosted models per run; smaller remaining quota may stop the batch."),
        "tr":("Seçili yerel: {l} · Uzak: {n}. Tahmini API çağrısı: {c}. Kişisel günlük sınır: 60; sağlayıcı kapasitesi ayrıdır. Koşu başına en fazla 10 uzak model; kalan kota yetersizse koşu durur."),
        "ko":("로컬: {l} · 호스팅: {n}. 예상 API 호출: {c}. 개인 일일 한도: 60; 제공자 용량은 별도. 실행당 최대 10개 모델; 남은 할당량이 부족하면 중단됩니다."),
        "fr":("Locaux : {l} · Hébergés : {n}. Appels estimés : {c}. Limite personnelle quotidienne : 60 ; capacité fournisseur distincte. Maximum 10 modèles par exécution ; le quota restant peut interrompre le lot."),
        "zh":("本地：{l} · 托管：{n}。预计 API 调用：{c}。个人每日上限：60；提供者容量独立。每次最多 10 个托管模型；剩余额度不足则停止。")}
    return copies.get(lang,copies["en"]).format(l=local_count,n=count,c=count*6)


def group_buttons(group,choices,lang):
    names={"en":("Select all","Clear"),"tr":("Tümünü seç","Temizle"),"ko":("모두 선택","지우기"),"fr":("Tout sélectionner","Effacer"),"zh":("全选","清除")}
    a,b=names.get(lang,names["en"])
    with gr.Row():
        choose=gr.Button(a,size="sm",elem_classes=["bvl-action"])
        clear=gr.Button(b,size="sm",elem_classes=["bvl-action"])
    choose.click(lambda:choices,outputs=group,queue=False,api_name=False)
    clear.click(lambda:[],outputs=group,queue=False,api_name=False)


def run_suite(size,selected,lang,remote_bundle=None,capture=False):
    # Only approved local/hosted IDs enter exports; never route a custom prompt to the gateway.
    selected=[m for m in MODELS+remote_choices() if m in (selected or [])]
    if not selected:
        raise gr.Error(tr('choose',lang))
    if str(size) not in ("6","12","24"):
        raise gr.Error(tr("size",lang))
    remote=hosted_selected(selected)
    if remote and str(size)!="6":
        raise gr.Error(tr('hosted_six_only',lang))
    run_folder=Path(tempfile.mkdtemp(prefix='catalogue_suite_'))
    all_rows=[]; completed_rows=[]; reports=[]; comparison=[]; matrices=[]
    local_quota_exhausted=False
    for index,model_id in enumerate(selected,1):
        try:
            if model_id in MODELS:
                if local_quota_exhausted:
                    rows=[]
                    report={"status":"failed","model":model_id,"source":"local","error":"not_started_after_quota"}
                else:
                    if model_id not in loaded: raise RuntimeError(load_errors.get(model_id,'Model unavailable'))
                    rows,elapsed=infer_one(model_id,size)
                    report=analyse(model_id,rows,elapsed)
                    report["source"]="local"
            else:
                root_bundle=remote_bundle if isinstance(remote_bundle,dict) else {}
                bundle=root_bundle.get("results",{}).get(model_id,{}) if "results" in root_bundle else root_bundle
                valid_bundle=(bundle.get("models")==[model_id] and bundle.get("model")==model_id and bundle.get("case_count")==6)
                if not valid_bundle or bundle.get("status") not in ("complete","partial"):
                    reason=bundle.get("error",root_bundle.get("error","remote_not_validated"))
                    if not isinstance(reason,str) or not re.fullmatch(r"[a-z_]{1,80}",reason): reason="gateway_error"
                    report={"status":"failed","model":model_id,"source":"protected_gateway","error":reason}
                    rows=[]
                elif bundle["status"]=="partial":
                    # Retain received rows and safe audit; incomplete API runs have no aggregate score.
                    rows=bundle["rows"]
                    report={"status":"failed","model":model_id,"source":"protected_gateway","error":next((a["status"] for a in bundle["audit"] if isinstance(a,dict) and re.fullmatch(r"provider_http_[0-9]{3}|provider_call_failed",str(a.get("status","")))),"partial_response"),
                            "received":len(rows),"audit":bundle["audit"],"score":None}
                elif len(bundle.get("rows",[]))!=6:
                    rows=[]
                    report={"status":"failed","model":model_id,"source":"protected_gateway","error":"incomplete_response"}
                else:
                    rows=bundle["rows"]
                    report=analyse(model_id,rows,bundle["elapsed"])
                    report.update(source="protected_gateway",audit=bundle["audit"],max_tokens=12)
            if rows:
                all_rows.extend(rows)
                with (run_folder/f'model_{index:02d}.csv').open('w',encoding='utf-8-sig',newline='') as f:
                    w=csv.writer(f); w.writerow(['Model']+HEADERS); w.writerows(rows)
            if report["status"]=="complete":
                completed_rows.extend(rows)
                comparison.append([model_id,tr('complete',lang),report['n'],report['correct'],report['accuracy'],report['macro_f1'],report['missed_conflicts'],report['false_conflict_flags'],report['missed_reviews'],report['invalid_outputs'],report['seconds']])
                matrices.extend([[model_id,g]+[report['confusion_matrix'][g][p] for p in LABELS+['INVALID']] for g in LABELS])
            else:
                comparison.append([model_id,tr('failure',lang)+": "+report.get("error","failed"),report.get("received",0),None,None,None,None,None,None,None,None])
        except Exception as e:
            if type(e).__name__=="ZeroGPUQuotaExceeded":local_quota_exhausted=True
            report={'status':'failed','model':model_id,'error':type(e).__name__}
            comparison.append([model_id,tr('failure',lang)+': '+type(e).__name__,0,None,None,None,None,None,None,None,None])
        reports.append(report)
        prefix=f'checkpoint_{index:02d}'
        csv_path=run_folder/(prefix+'_cases.csv'); json_path=run_folder/(prefix+'_metrics.json')
        with csv_path.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f); w.writerow(['Model']+HEADERS); w.writerows(all_rows)
        pairs=pairwise(completed_rows)
        json_path.write_text(json.dumps({'dataset':DATASET_VERSION,'transformers':transformers.__version__,'torch':str(torch.__version__),'request_n':int(size),'selected_models':selected,'decoding':'greedy local; gateway temperature 0, max_tokens=12','provenance':provenance(),'pairwise_headers':AUDIT_HEADERS,'pairwise':pairs,'results':reports,'limitation':'Illustrative synthetic cases only; no claims of generalisation or human performance. Partial/failed model runs are not scored or included in pairwise statistics.'},ensure_ascii=False,indent=2),encoding='utf-8')
        summary_text=f'{tr("progress",lang)}: **{index}/{len(selected)}** · {tr("complete",lang)}: {sum(r["status"]=="complete" for r in reports)} · {tr("failure",lang)}: {sum(r["status"]=="failed" for r in reports)}'
        display_rows=[r[:5]+[tr(r[5],lang),tr(r[6],lang),r[7],tr(r[8],lang)] for r in all_rows]
        display_matrices=[[r[0],tr(r[1],lang)]+r[2:] for r in matrices]
        displayed=(summary_text,chart_html(reports,lang),comparison,display_rows,display_matrices,reports,str(csv_path),str(json_path),pairs)
        if capture:
            # Snapshot canonical rows/reports and immutable checkpoint file paths.
            # Copy lists so previous yielded states cannot mutate on later iterations.
            snapshot={"index":index,"total":len(selected),"reports":list(reports),"rows":list(all_rows),"matrices":list(matrices),"pairs":list(pairs),"csv":str(csv_path),"json":str(json_path)}
            yield (*displayed,snapshot)
        else:
            yield displayed

QUOTA_COPY = {
    "en": ("Usage limit reached", "Hugging Face's free GPU quota is exhausted. No new model result was produced. Wait until your GPU quota becomes available.", "The hosted API quota or rate limit was reached. No further requests will be attempted for this batch.", "Close", "Latest attempt failed; previous successful results and downloads are shown below, not a new score."),
    "tr": ("Kullanım kotası doldu", "Hugging Face ücretsiz GPU kotası doldu. Yeni model sonucu üretilmedi. GPU kotasının yeniden kullanılabilir olmasını bekleyin.", "API kotası veya istek sınırı doldu. Bu grupta yeni API çağrısı yapılmayacak.", "Kapat", "Son deneme başarısız oldu. Aşağıda önceki başarılı sonuçlar ve dosyalar gösteriliyor; yeni bir puan değildir."),
    "ko": ("사용 한도 도달", "Hugging Face 무료 GPU 할당량이 소진되어 새 모델 결과가 생성되지 않았습니다. 할당량이 회복될 때까지 기다려 주세요.", "호스팅 API 할당량 또는 요청 한도에 도달했습니다. 이 배치에서 추가 요청은 하지 않습니다.", "닫기", "최근 시도가 실패했습니다. 아래에는 이전 성공 결과 및 다운로드가 표시됩니다. 새 점수가 아닙니다."),
    "fr": ("Limite d’utilisation atteinte", "Le quota GPU gratuit de Hugging Face est épuisé. Aucun nouveau résultat n’a été produit. Attendez la disponibilité du quota.", "Le quota ou la limite de requêtes de l’API hébergée est atteint. Aucun autre appel dans ce lot.", "Fermer", "La dernière tentative a échoué. Les résultats et fichiers de la réussite précédente restent affichés ; ce n’est pas une nouvelle note."),
    "zh": ("使用额度已达上限", "Hugging Face 免费 GPU 配额已用尽，未生成新的模型结果。请等待额度恢复。", "托管 API 配额或请求频率已达上限。本批次不会再发起请求。", "关闭", "最近一次尝试失败。下方显示上一次成功的结果及下载文件，并非新的评分。"),
}
def quota_copy(lang):return QUOTA_COPY.get(lang,QUOTA_COPY["en"])
def quota_kind(reports):
    kinds=set()
    for r in reports or []:
        code=r.get("error","")
        if code=="ZeroGPUQuotaExceeded":kinds.add("gpu")
        if code in {"personal_daily_quota_reached","provider_safety_limit_reached","guest_quota_or_expiry"}:kinds.add(code)
        if code=="login_rate_limit":kinds.add("api")
        if code in {"quota_or_rate_limit","provider_http_429","daily_limit_reached","daily_quota_exceeded","quota_exceeded"}:kinds.add("api")
        for a in r.get("audit",[]) or []:
            if isinstance(a,dict) and (a.get("http_status")==429 or a.get("status") in {"provider_http_429","quota_or_rate_limit"} or a.get("error")=="quota_or_rate_limit"):kinds.add("api")
    return kinds

def quota_message(reports,lang):
    kinds=quota_kind(reports); words=quota_copy(lang)
    if not kinds:return ""
    return "## "+words[0]+"\n\n"+"\n\n".join([words[i] for k,i in (("gpu",1),("api",2)) if k in kinds]+[pc(lang)[i] for k,i in (("personal_daily_quota_reached",1),("provider_safety_limit_reached",2),("guest_quota_or_expiry",3)) if k in kinds])

def retain_completed(current,previous):
    # A wholly failed attempt must not overwrite a previous successful scientific result.
    # Do not relabel failed responses as successful and do not export old results as new.
    if any(r.get("status")=="complete" for r in current["reports"]):return current
    if previous and any(r.get("status")=="complete" for r in previous["reports"]):
        return {**previous,"latest_failed":current}
    return current

def suite_display(snapshot,lang):
    """Localize only a canonical snapshot. No model call, no re-scoring, no export rewrite."""
    t=lambda key:tr(key,lang)
    if not snapshot:
        return (t("empty"),"<p>"+t("chart_empty")+"</p>",[],[],[],[],None,None,[])
    reports=snapshot["reports"]
    summary=f'{t("progress")}: **{snapshot["index"]}/{snapshot["total"]}** · {t("complete")}: {sum(r["status"]=="complete" for r in reports)} · {t("failure")}: {sum(r["status"]=="failed" for r in reports)}'
    failure=snapshot.get("latest_failed")
    if failure:
        errors=", ".join(str(r.get("error","failed")) for r in failure["reports"])
        summary="**"+quota_copy(lang)[4]+"** ("+errors+")\n\n"+summary
    comparison=[]
    for r in reports:
        if r["status"]=="complete":
            comparison.append([r["model"],t("complete"),r["n"],r["correct"],r["accuracy"],r["macro_f1"],r["missed_conflicts"],r["false_conflict_flags"],r["missed_reviews"],r["invalid_outputs"],r["seconds"]])
        else:
            comparison.append([r["model"],t("failure")+": "+r.get("error","failed"),r.get("received",0),None,None,None,None,None,None,None,None])
    # Model identifiers, raw responses, fictional source strings and numeric data stay invariant.
    rows=[r[:2]+[t(r[2])]+r[3:5]+[t(r[5]),t(r[6]),r[7],t(r[8])] for r in snapshot["rows"]]
    matrices=[[r[0],t(r[1])]+r[2:] for r in snapshot["matrices"]]
    return summary,chart_html(reports,lang),comparison,rows,matrices,reports,snapshot["csv"],snapshot["json"],snapshot["pairs"]


def own_display(snapshot,lang):
    t=lambda key:tr(key,lang)
    if not snapshot:return t("empty"),[],[]
    rows=[]
    for m,pred,outcome,seconds,status in snapshot["results"]:
        status=t("complete") if status=="complete" else t("failure")+": "+status.split(":",1)[-1]
        rows.append([m,t(pred) if pred is not None else None,t(outcome) if outcome is not None else None,seconds,status])
    return t("reference_only")+": **"+t(snapshot["gold"])+"**",rows,snapshot["pairs"]


def run_suite_ui(size,selected,lang,remote_bundle=None,previous=None):
    for output in run_suite(size,selected,lang,remote_bundle,capture=True):
        current=output[-1]
        snapshot=retain_completed(current,previous)
        yield (*suite_display(snapshot,lang),snapshot)


def run_local_ui(size,local_selected,lang,previous=None):
    selected=[m for m in MODELS if m in (local_selected or [])]
    yield from run_suite_ui(size,selected,lang,previous=previous)


def guarded_suite(size,selected,lang,previous,remote_bundle=None):
    for out in run_suite_ui(size,selected,lang,remote_bundle,previous):
        snap=out[-1]; attempted=snap.get("latest_failed",snap)
        notice=quota_message(attempted["reports"],lang)
        # Wait for all selected results, then show the centered quota dialog.
        finished=attempted["index"]==attempted["total"]
        yield (*out,gr.update(visible=bool(notice) and finished),notice)

def guarded_local(size,local_selected,lang,previous):
    selected=[m for m in MODELS if m in (local_selected or [])]
    yield from guarded_suite(size,selected,lang,previous)



def run_custom_ui(at,ay,ap,bt,by,bp,selected,lang):
    output=run_custom(at,ay,ap,bt,by,bp,selected,lang,capture=True)
    snapshot=output[-1]
    return (*own_display(snapshot,lang),snapshot)

def guarded_custom(at,ay,ap,bt,by,bp,selected,lang):
    out=run_custom_ui(at,ay,ap,bt,by,bp,selected,lang)
    reports=[{"error":r[4].partition(":")[2]} for r in out[-1]["results"] if r[4].startswith("failure:")]
    notice=quota_message(reports,lang)
    return (*out,gr.update(visible=bool(notice)),notice)


assert custom_record('Fictional Oak Atlas','2024','120') == 'Fictional Oak Atlas; 2024; 120'
assert custom_record('', '', '') == '-; -; -'
assert reference('Fictional Oak Atlas; 2024; 120','Fictional Oak Atlas; 2024; 125') == 'CONFLICT'


PROVIDER_COPY = {'en': ('Model catalogue', 'The catalogue is read-only and needs no API key. Hosted comparison is available in the protected operator panel only when the gateway is configured, authenticated and quota-eligible. Catalogue presence does not guarantee account access or free quota.', 'Provider|Model / version|Capability|Availability|Configuration'), 'tr': ('Model kataloğu', 'Katalog salt okunurdur ve API anahtarı gerektirmez. Uzak karşılaştırma ancak ağ geçidi yapılandırılmış, operatör kimliği doğrulanmış ve kota uygunsa korumalı panelden yapılır. Katalogda görünmesi erişim veya ücretsiz kota garantisi değildir.', 'Sağlayıcı|Model / sürüm|Yetenek|Erişim durumu|Yapılandırma'), 'ko': ('모델 카탈로그', '카탈로그는 읽기 전용입니다. API 키가 필요 없습니다. 호스팅 비교는 인증된 보호 게이트웨이에서만 가능합니다. 계정 접근 및 무료 할당량은 보장되지 않습니다.', '제공자|모델 / 버전|기능|가용 상태|구성'), 'fr': ('Catalogue des modèles', 'Le catalogue est en lecture seule, sans clé API. La comparaison hébergée nécessite une passerelle protégée configurée, une authentification et un quota disponible ; l’accès gratuit n’est pas garanti.', 'Fournisseur|Modèle / version|Capacité|Disponibilité|Configuration'), 'zh': ('模型目录', '目录只读且无需 API 密钥。托管比较仅通过已配置、已认证且有额度的受保护网关进行。不保证帐户访问或免费额度。', '提供者|模型 / 版本|能力|可用状态|配置')}
for code, values in PROVIDER_COPY.items():
    TEXT[code].update(dict(zip(("provider_tab","provider_notice","provider_headers"),values)))


HOSTED_COPY = {'en': ['Hosted model comparison (protected)', 'Select up to ten hosted models (six calls each). All selected local and hosted models use the same six fixed fictional cases. Hosted execution requires the verified gateway, operator credentials and confirmation of available credits. Cloudflare models remain listed in the catalogue until quota and backend access are enabled. No API key is entered here.', 'Protected gateway configured. Hosted access still subject to authentication and quota.', 'Protected gateway is not configured yet. Hosted models can be selected but will not call a provider.', 'Operator username', 'Operator password', 'I have verified the available credits, provider terms and six-case request limit.', 'Local-only comparison: no hosted request.', 'Hosted six-case response received.', 'Hosted run incomplete: received rows retained, no aggregate score.', 'Hosted request stopped', 'Hosted comparison requires exactly six fixed cases.'], 'tr': ['Uzak model karşılaştırması (korumalı)', 'En fazla on uzak model seçilebilir (model başına altı çağrı). Seçilen tüm yerel ve uzak modeller aynı altı sabit kurmaca vakayı kullanır. Uzak çalıştırma için doğrulanmış ağ geçidi, operatör kimlik bilgileri ve kullanılabilir kota onayı gereklidir. Cloudflare modelleri kota ve sunucu erişimi etkinleştirilene kadar katalogda kalır. Buraya API anahtarı girilmez.', 'Korumalı ağ geçidi yapılandırıldı. Erişim kimlik doğrulaması ve kotaya bağlıdır.', 'Korumalı ağ geçidi henüz yapılandırılmadı. Uzak model seçilebilir ancak API çağrısı yapılmaz.', 'Operatör kullanıcı adı', 'Operatör parolası', 'Kullanılabilir kredileri, sağlayıcı koşullarını ve altı vaka çağrı sınırını doğruladım.', 'Yalnız yerel karşılaştırma: uzak çağrı yok.', 'Uzak modelin altı vaka yanıtı alındı.', 'Uzak koşu eksik: alınan satırlar saklandı, genel puan yok.', 'Uzak istek durduruldu', 'Uzak karşılaştırma tam altı sabit vaka gerektirir.'], 'ko': ['호스팅 모델 비교 (보호됨)', '최대 10개 호스팅 모델을 선택할 수 있습니다. 로컬 및 호스팅 모델은 같은 6개 가상 사례를 사용합니다. 보호 게이트웨이, 운영자 자격 증명 및 할당량 확인이 필요합니다. API 키를 입력하지 마세요.', '보호 게이트웨이가 구성되었습니다. 인증 및 할당량 확인이 필요합니다.', '게이트웨이가 구성되지 않았습니다. 외부 호출이 차단됩니다.', '운영자 사용자 이름', '운영자 비밀번호', '할당량 및 6개 사례 제한을 확인했습니다.', '로컬 비교만 실행합니다.', '6개 호스팅 응답을 받았습니다.', '호스팅 실행 불완전: 점수 없음.', '호스팅 요청 중단', '호스팅 비교에는 6개 사례가 필요합니다.'], 'fr': ['Comparaison hébergée (protégée)', 'Sélection possible de dix modèles hébergés maximum. Tous les modèles utilisent les six mêmes cas fictifs. Accès protégé, identifiants opérateur et confirmation du quota requis. Ne saisissez aucune clé API ici.', 'Passerelle protégée configurée ; authentification et quota requis.', 'Passerelle non configurée ; aucun appel externe.', 'Identifiant opérateur', 'Mot de passe opérateur', 'Je confirme le quota et la limite de six cas.', 'Comparaison locale uniquement.', 'Six réponses hébergées reçues.', 'Exécution incomplète : pas de score agrégé.', 'Requête hébergée interrompue', 'La comparaison hébergée exige exactement six cas.'], 'zh': ['托管模型比较（受保护）', '最多选择十个托管模型。所有模型使用相同六个固定虚构案例。需要受保护网关、操作员凭据和额度确认。请勿在此输入 API 密钥。', '已配置受保护网关；仍需认证和额度确认。', '网关未配置；不会进行外部调用。', '操作员用户名', '操作员密码', '我确认额度和六个案例调用限制。', '仅本地比较。', '已收到六个托管响应。', '托管运行不完整：无总分。', '托管请求已停止', '托管比较需要六个案例。']}
for code, vals in HOSTED_COPY.items():
    TEXT[code].update(dict(zip(('hosted_title', 'hosted_notice', 'hosted_configured', 'hosted_unconfigured', 'hosted_user', 'hosted_password', 'hosted_confirm', 'hosted_no_selection', 'hosted_complete', 'hosted_partial', 'hosted_failure', 'hosted_six_only'),vals)))

ACADEMIC_CSS = """
.lab-provider {border:1px solid #d1d5db !important; border-radius:10px !important;}
.lab-provider > button {font-weight:650 !important;}
.lab-budget {border-left:4px solid #a31f34;padding:8px 14px;background:rgba(163,31,52,.045);}
.lab-run {background:#a31f34 !important;color:#fff !important;border-color:#a31f34 !important;}
.lab-run:disabled {opacity:.55;cursor:not-allowed;}
.lab-run:focus-visible,.lab-provider button:focus-visible {outline:2px solid #a31f34;outline-offset:3px;}
.lab-modal-overlay {position:fixed !important;inset:0 !important;width:100vw !important;height:100dvh !important;max-height:100dvh !important;z-index:9999 !important;
background:rgba(17,24,39,.68) !important;align-items:center !important;justify-content:center !important;padding:16px !important;box-sizing:border-box !important;overflow:auto !important;overscroll-behavior:contain;}
.lab-modal-card {width:min(640px,100%) !important;max-height:calc(100dvh - 32px) !important;overflow:auto !important;
flex:none !important;background:var(--body-background-fill) !important;border:1px solid var(--border-color-primary) !important;box-shadow:0 20px 60px rgba(0,0,0,.3) !important;border-radius:14px !important;padding:24px !important;gap:12px !important;transform:translateY(clamp(-64px,-6vh,-28px));overscroll-behavior:contain;}
@media(max-width:550px){.lab-modal-card{padding:15px !important;transform:none;}.lab-modal-overlay{padding:8px !important;}}
"""
ACADEMIC_CSS += "\n" + Path(__file__).with_name("academic_design.css").read_text(encoding="utf-8")

BVL_HERO = {
 "en": ("When should an AI decision be challenged?", "Compare AI classifications against a reproducible, independent reference.", "Fictional cases", "Local demo models", "Catalogue entries (not all tested)", "Method & limitations", "Public source"),
 "tr": ("Bir yapay zekâ kararına ne zaman itiraz edilmeli?", "Yapay zekâ sınıflandırmalarını yeniden üretilebilir, bağımsız bir referansla karşılaştırın.", "Kurgusal vaka", "Yerel demo modeli", "Katalog kaydı (tümü test edilmedi)", "Yöntem ve sınırlılıklar", "Kamuya açık kaynak"),
 "ko": ("AI의 판단에 언제 이의를 제기해야 할까요?", "재현 가능한 독립 기준과 AI 분류 결과를 비교하세요.", "가상 사례", "로컬 데모 모델", "카탈로그 항목 (모두 테스트된 것은 아님)", "방법 및 한계", "공개 소스"),
 "fr": ("Quand faut-il remettre en question une décision de l’IA ?", "Comparez les classifications de l’IA à une référence indépendante et reproductible.", "Cas fictifs", "Modèles de démonstration locaux", "Entrées du catalogue (pas toutes testées)", "Méthode et limites", "Code source public"),
 "zh": ("何时应当质疑人工智能的判断？", "将 AI 的分类结果与可复现的独立参考标准进行比较。", "虚构案例", "本地演示模型", "目录条目（并非均已测试）", "方法与局限", "公开源代码")
}
def bvl_hero(lang):
    from html import escape
    question,description,cases,models,catalog,method,source=map(escape,BVL_HERO.get(lang,BVL_HERO["en"]))
    return f'<section class="bvl-feature"><h2>{question}</h2><p>{description}</p><div class="bvl-facts"><div><strong>{len(CASES)}</strong><span>{cases}</span></div><div><strong>{len(MODELS)}</strong><span>{models}</span></div><div><strong>{len(CATALOG)}</strong><span>{catalog}</span></div></div><div class="bvl-links"><span>{method} ↓</span><a href="https://github.com/cagdasinalaof/bibliographic-verification-lab" target="_blank" rel="noopener noreferrer">{source} ↗</a></div></section>'


ACADEMIC_CSS += "\n" + Path(__file__).with_name("evidence_network.css").read_text(encoding="utf-8")

ACADEMIC_CSS += "\n" + Path(__file__).with_name("bvl-logo.css").read_text(encoding="utf-8")

ACADEMIC_CSS += "\n" + Path(__file__).with_name("bvl-credit.css").read_text(encoding="utf-8")

# Layout corrections: shared rails, responsive account cards and one native tab strip.
ACADEMIC_CSS += """
.gradio-container .bvl-shell,
.gradio-container .bvl-shell .html-container,
.gradio-container .bvl-shell.html-container {
  width:100%!important; max-width:100%!important; min-width:0!important;
  padding:0!important; box-sizing:border-box!important;
}
.gradio-container .bvl-shell :is(.bvl-masthead,.bvn-feature,.bvl-feature) {
  width:100%!important; max-width:100%!important; margin:0!important; box-sizing:border-box!important;
}
.gradio-container .bvl-topline {
  display:grid!important; grid-template-columns:minmax(0,1.55fr) minmax(0,1fr);
  align-items:stretch!important; width:100%!important; min-width:0!important;
  max-width:100%!important; gap:14px!important; margin:0!important; box-sizing:border-box!important;
}
.gradio-container .bvl-language-column,
.gradio-container #bvl-account {
  min-width:0!important; width:100%!important; max-width:100%!important;
  align-self:stretch!important; margin:0!important; box-sizing:border-box!important;
}
.gradio-container .bvl-language-column > .bvl-language {flex:1 1 auto!important;}
.gradio-container .bvl-language .wrap {flex-wrap:wrap!important; gap:6px!important;}
.gradio-container .bvl-language .wrap label {padding:7px 10px!important; flex:0 0 auto!important;}
.gradio-container .bvl-language .wrap label span {white-space:nowrap!important;}
.gradio-container #bvl-account {
  padding:12px 15px!important; gap:8px!important; background:var(--bvl-paper)!important;
  border:1px solid var(--bvl-line)!important; border-radius:8px!important;
  justify-content:center!important;
}
.gradio-container #bvl-account .bvl-account-status {overflow-wrap:anywhere; min-width:0!important; line-height:1.5;}
.gradio-container #bvl-account .bvl-account-status p {margin:0!important;}
.gradio-container #bvl-account .bvl-account-actions {
  display:flex!important; flex-wrap:wrap!important; flex-direction:row!important;
  align-items:center!important; align-content:center!important; justify-content:flex-start!important;
  width:100%!important; gap:8px!important; min-width:0!important; max-width:100%!important;
}
.gradio-container #bvl-account .bvl-account-actions button {
  display:flex!important; align-items:center!important; justify-content:center!important; align-self:stretch!important;
  flex:0 0 auto!important; min-width:112px!important; max-width:100%!important;
  white-space:nowrap!important; overflow-wrap:normal!important; min-height:40px!important; height:40px!important;
  padding:7px 14px!important; box-sizing:border-box!important; text-align:center; line-height:1.35!important;
}
.gradio-container #bvl-account .bvl-account-message:empty {display:none!important;}
.gradio-container .bvl-nav {width:100%!important; max-width:100%!important; margin:0!important;}
.gradio-container .bvl-nav > .tab-wrapper {
  height:auto!important; padding:6px 10px!important; margin:0!important;
  border-bottom:1px solid var(--bvl-line); box-sizing:border-box!important;
}
.gradio-container .bvl-nav > .tab-wrapper > [role="tablist"] {
  display:flex!important; flex-wrap:wrap!important; gap:5px!important;
  height:auto!important; max-width:100%!important; overflow:visible!important;
  background:none!important; box-sizing:border-box!important;
}
.gradio-container .bvl-nav > .tab-wrapper > [role="tablist"]::after {display:none!important;}
.gradio-container .bvl-nav > .tab-wrapper > [role="tablist"] > button {
  flex:1 1 auto!important; max-width:100%!important; min-width:0!important;
  height:auto!important; min-height:46px!important; padding:10px 14px!important;
  white-space:normal!important; overflow:visible!important; text-overflow:clip!important;
  overflow-wrap:anywhere; justify-content:center; text-align:center; line-height:1.35;
  border-radius:6px!important; box-sizing:border-box!important;
}
.gradio-container .bvl-nav > .tab-wrapper > [role="tablist"] > button[aria-selected="true"] {
  background:var(--bvl-accent-tint)!important; color:var(--bvl-ink)!important; font-weight:700!important;
}
.gradio-container .bvl-nav > .bvl-panel {
  box-sizing:border-box!important; min-width:0!important; max-width:100%!important;
  padding:clamp(12px,1.4vw,22px)!important; gap:12px!important;
}
.gradio-container .bvl-hosted-copy {
  box-sizing:border-box!important; padding:14px 18px!important; min-width:0!important; max-width:100%!important;
  border-radius:8px!important; background:var(--bvl-bg)!important; border:1px solid var(--bvl-line)!important;
}
.gradio-container .bvl-hosted-copy h3 {margin-top:0!important; line-height:1.4;}
.gradio-container .bvl-hosted-copy p {overflow-wrap:anywhere; line-height:1.65;}
.gradio-container .bvl-hosted-config {
  box-sizing:border-box!important; padding:10px 18px!important; min-width:0!important; max-width:100%!important;
  border-radius:8px!important; background:var(--bvl-bg)!important; border:1px solid var(--bvl-line)!important;
}

/* Equal-height account and language panels in both signed-in and signed-out states. */
.gradio-container .bvl-language-column {
  display:flex!important; flex-direction:column!important; justify-content:center!important;
  align-self:stretch!important; height:auto!important;
  padding:12px 15px!important; gap:8px!important; background:var(--bvl-paper)!important;
  border:1px solid var(--bvl-line)!important; border-radius:8px!important;
}
.gradio-container .bvl-language-column > .form {
  display:flex!important; flex-direction:column!important; justify-content:center!important;
  min-width:0!important; width:100%!important; background:transparent!important;
  border:0!important; gap:0!important; box-shadow:none!important;
}
.gradio-container .bvl-language-column .bvl-language {
  flex:1 1 auto!important; padding:0!important; border:0!important;
  background:transparent!important; box-shadow:none!important;
}
.gradio-container #bvl-account .bvl-account-actions button {
  background:var(--bvl-bg)!important; color:var(--bvl-ink)!important;
  border:1px solid var(--bvl-line)!important; border-radius:7px!important;
}
.gradio-container #bvl-account .bvl-account-actions #bvl-login-btn,
.gradio-container #bvl-login-submit {
  background:#f4c84b!important; color:#17212d!important;
  border:1px solid #be930c!important; border-radius:7px!important;
  font-weight:750!important; min-height:48px!important;
}
.gradio-container #bvl-account .bvl-account-actions #bvl-login-btn { min-height:40px!important; }
.gradio-container #bvl-account .bvl-account-actions #bvl-login-btn:hover:enabled,
.gradio-container #bvl-login-submit:hover:enabled {background:#ffd969!important;}
.gradio-container #bvl-account .bvl-account-actions button:disabled {
  opacity:.62!important; cursor:not-allowed!important;
}
.gradio-container #bvl-account .bvl-account-actions #bvl-login-btn:disabled {
  background:#b39a56!important;color:#17212d!important;border-color:#b39a56!important;
}
@media(max-width:1100px){
  .gradio-container .bvl-topline {grid-template-columns:minmax(0,1fr)!important; gap:10px!important;}
}
@media(max-width:900px){
  .gradio-container .bvl-nav > .tab-wrapper > [role="tablist"] > button {flex:0 1 auto!important;}
}
@media(max-width:560px){
  .gradio-container #bvl-account .bvl-account-actions button {
    flex:0 1 auto!important; min-width:104px!important; height:auto!important; white-space:normal!important; overflow-wrap:anywhere!important;
  }
}
@media(max-width:480px){
  .gradio-container .bvl-nav > .tab-wrapper {padding:6px!important;}
  .gradio-container .bvl-nav > .tab-wrapper > [role="tablist"] > button {flex:1 1 135px!important; padding:8px 9px!important;}
  .gradio-container .bvl-nav > .bvl-panel {padding:10px!important;}
  .gradio-container .bvl-hosted-copy,.gradio-container .bvl-hosted-config {padding:12px!important;}
}
"""


# Authenticated session UI. The browser only receives public metadata; the bearer lives in
# server-side gr.State, never in the HTML or download/report payloads.
import base64 as _b64
from datetime import datetime, timezone
from gateway_client import _http_transport, GatewayError
# Separate personal application quota from provider limits; keep error bodies private.
from gateway_client import NoRedirect, MAX_RESPONSE, TIMEOUT
import gateway_client as _gateway
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener
import socket
QUOTA_CODES={"personal_daily_quota_reached","provider_safety_limit_reached","guest_quota_or_expiry","login_rate_limit"}
_gateway.STOP_CODES.update(QUOTA_CODES)
def quota_transport(url,payload,auth):
    try:
        request=Request(url,data=json.dumps(payload,separators=(",",":")).encode("utf-8"),headers={"Authorization":auth,"Content-Type":"application/json","Accept":"application/json","Cache-Control":"no-store","User-Agent":"BibliographicVerificationLab/1.0 (+https://huggingface.co/spaces/cagdasinal/bibliographic-verification-demo)"},method="POST")
        with build_opener(NoRedirect()).open(request,timeout=TIMEOUT) as response:
            raw=response.read(MAX_RESPONSE+1)
            if len(raw)>MAX_RESPONSE:raise GatewayError("oversize_response")
            return json.loads(raw)
    except HTTPError as e:
        code=None
        try:
            j=json.loads(e.read(1024));v=j.get("error")
            if e.code==429 and v in QUOTA_CODES:code=v
            elif e.code==404 and v=="model_endpoint_unavailable":code=v
        except Exception:pass
        raise GatewayError(code or {400:"invalid_request",401:"authentication_failed",402:"payment_required",403:"access_denied",404:"gateway_unavailable",408:"timeout",409:"run_conflict",429:"quota_or_rate_limit"}.get(e.code,"gateway_unavailable" if e.code>=500 else "http_error")) from None
    except (TimeoutError,socket.timeout):raise GatewayError("timeout") from None
    except (URLError,OSError):raise GatewayError("network_failure") from None
    except (UnicodeError,ValueError):raise GatewayError("invalid_response") from None
PERSONAL_COPY={
"en":("Daily personal calls remaining","Your personal daily limit of 60 API calls has been reached; resets at 00:00 UTC.","The shared Cloudflare cost-protection limit was reached; your personal quota is separate.","Temporary account allowance or expiry reached.","These NVIDIA Gemma endpoints returned 404 and are disabled until availability is verified."),
"tr":("Günlük kalan çağrı","Hesabınıza ait günlük 60 API çağrısı sınırına ulaşıldı; 00.00 UTC'de yenilenir.","Cloudflare ortak harcama koruma sınırına ulaşıldı; kişisel kotanız ayrıdır.","Geçici hesabın izin verilen çağrı veya süre sınırına ulaşıldı.","Bu NVIDIA Gemma uç noktaları 404 döndürdü; erişim doğrulanana kadar çalıştırma kapalıdır."),
"ko":("일일 남은 개인 호출","개인 일일 API 호출 60회 한도에 도달했습니다. 00:00 UTC에 재설정됩니다.","Cloudflare 공동 비용 보호 한도에 도달했습니다. 개인 할당량과 별개입니다.","임시 계정의 호출 또는 기간 한도에 도달했습니다.","이 NVIDIA Gemma 엔드포인트는 404를 반환하여 접근이 확인될 때까지 비활성화됩니다."),
"fr":("Appels personnels restants","Votre limite personnelle de 60 appels API est atteinte ; réinitialisation à 00 h UTC.","La limite de protection des coûts Cloudflare est atteinte ; votre quota personnel est distinct.","Limite d’appels ou durée du compte temporaire atteinte.","Ces endpoints NVIDIA Gemma ont renvoyé 404 et sont désactivés jusqu’à vérification."),
"zh":("每日个人剩余调用","已达到个人每日 60 次 API 调用限制，00:00 UTC 重置。","已达到 Cloudflare 共享费用保护限额；个人配额独立。","临时账户调用或有效期限制已达。","这些 NVIDIA Gemma 端点返回 404，在确认可用性前已停用。")}
def pc(lang):return PERSONAL_COPY.get(lang,PERSONAL_COPY["en"])
UNAVAILABLE_NVIDIA={"NVIDIA NIM:google/gemma-3-4b-it","NVIDIA NIM:google/gemma-3-12b-it"}

CF_UNAVAILABLE=set(["Cloudflare Workers AI:@cf/deepseek-ai/deepseek-r1-distill-qwen-32b","Cloudflare Workers AI:@cf/google/gemma-3-12b-it","Cloudflare Workers AI:@cf/meta/llama-2-7b-chat-fp16","Cloudflare Workers AI:@cf/meta/llama-3-8b-instruct","Cloudflare Workers AI:@cf/meta/llama-3-8b-instruct-awq","Cloudflare Workers AI:@cf/meta/llama-3.1-70b-instruct-fp8-fast","Cloudflare Workers AI:@cf/meta/llama-3.1-8b-instruct","Cloudflare Workers AI:@cf/meta/llama-3.1-8b-instruct-awq","Cloudflare Workers AI:@cf/meta/llama-3.1-8b-instruct-fp8","Cloudflare Workers AI:@cf/meta/llama-3.1-8b-instruct-fp8-fast","Cloudflare Workers AI:@cf/meta/llama-3.2-1b-instruct","Cloudflare Workers AI:@cf/meta/llama-3.2-3b-instruct","Cloudflare Workers AI:@cf/mistral/mistral-7b-instruct-v0.1","Cloudflare Workers AI:@cf/moonshotai/kimi-k2.5","Cloudflare Workers AI:@cf/nvidia/nemotron-3-120b-a12b","Cloudflare Workers AI:@cf/qwen/qwen3-30b-a3b-fp8","Cloudflare Workers AI:@cf/qwen/qwq-32b"])
CF_COPY={
"en":("Cloudflare's current catalogue no longer lists these 17 older candidates; retained as unavailable catalogue entries.","Model withdrawn or absent from live provider catalogue; no API call made."),
"tr":("Cloudflare'ın güncel kataloğunda 17 eski aday artık yer almıyor; katalogda erişilemez olarak tutuluyor.","Model yayından kaldırıldı veya güncel sağlayıcı kataloğunda yok; API çağrısı yapılmadı."),
"ko":("Cloudflare 현재 카탈로그에서 이전 후보 17개를 더 이상 제공하지 않습니다. 사용할 수 없는 항목으로 표시됩니다.","모델이 종료되었거나 현재 제공자 카탈로그에 없습니다. API 호출 없음."),
"fr":("Le catalogue Cloudflare actuel ne propose plus 17 anciens candidats ; ils restent visibles comme indisponibles.","Modèle retiré ou absent du catalogue actuel ; aucun appel API."),
"zh":("Cloudflare 当前目录已不再列出 17 个原有候选模型；目录中标记为不可用。","模型已停用或不在当前服务商目录中；未发起 API 调用。")}
def cfc(lang):return CF_COPY.get(lang,CF_COPY["en"])

SESSION_COPY={
"en":("Account","Sign in","Sign out","Signed out","Signed in","Session expires","Sign-in failed","Session ended","Session activity","Refresh records","Login, logout, model and usage counts are recorded for service operation. Visitor analytics remain optional; full IP addresses are not stored here.","Sign in first or enter credentials below. Confirm credits before running."),
"tr":("Hesap","Giriş yap","Çıkış yap","Oturum kapalı","Giriş zamanı","Oturum bitişi","Giriş başarısız","Oturum kapatıldı","Oturum kayıtları","Kayıtları yenile","Hizmetin işletimi için giriş, çıkış, model ve kullanım adetleri kaydedilir. Ziyaretçi analizi isteğe bağlıdır; burada tam IP saklanmaz.","Önce giriş yapın veya aşağıya kimlik bilgilerini girin. Çalıştırmadan önce kota onayı verin."),
"ko":("계정","로그인","로그아웃","로그아웃 상태","로그인 시간","세션 만료","로그인 실패","세션 종료","세션 기록","기록 새로고침","서비스 운영을 위해 로그인, 로그아웃, 모델 및 사용 횟수를 기록합니다. 방문 분석은 선택 사항이며 전체 IP는 저장하지 않습니다.","로그인하거나 아래에 자격 증명을 입력하세요. 실행 전에 할당량을 확인하세요."),
"fr":("Compte","Connexion","Déconnexion","Déconnecté","Connexion à","Expiration","Échec de connexion","Session terminée","Journal des sessions","Actualiser","Les connexions, déconnexions, modèles et nombres d’utilisations sont journalisés pour le service. L’analyse reste facultative ; aucune IP complète n’est conservée ici.","Connectez-vous ou saisissez vos identifiants ci-dessous. Confirmez le quota avant l’exécution."),
"zh":("账户","登录","退出登录","未登录","登录时间","会话过期","登录失败","会话已结束","会话记录","刷新记录","为服务运行记录登录、退出、模型和使用次数。访客分析为可选项；此处不保存完整 IP。","请先登录或在下方输入凭据，并在运行前确认额度。")}
def sc(lang): return SESSION_COPY.get(lang,SESSION_COPY["en"])
def valid_session(value):
    return isinstance(value,dict) and isinstance(value.get("token"),str) and re.fullmatch(r"[a-f0-9]{64}",value["token"]) and isinstance(value.get("expires"),str) and value["expires"]>datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00","Z")
def session_request(path, authorization):
    target=configured_url()
    if not target: raise GatewayError("gateway_not_configured")
    return quota_transport(target.rsplit("/compare",1)[0]+"/session/"+path,{},authorization)
def session_login(user,password):
    if not isinstance(user,str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}",user) or not isinstance(password,str) or not 8<=len(password)<=120 or any(c in password for c in "\r\n\x00"):
        raise GatewayError("operator_credentials_invalid")
    data=session_request("login","Basic "+_b64.b64encode((user+":"+password).encode()).decode())
    if not valid_session(data) or data.get("username")!=user or not isinstance(data.get("signed_in"),str): raise GatewayError("invalid_response")
    return {k:data[k] for k in ("username","signed_in","expires","token","remaining_daily_calls")}
def session_logout(state):
    if isinstance(state,dict) and state.get("token"):
        session_request("logout","Bearer "+state["token"])
def session_delete(state):
    try: session_logout(state)
    except Exception: pass
def session_info(state,lang):
    c=sc(lang)
    if not valid_session(state): return "🔒 **"+c[0]+":** "+c[3]
    return "👤 **"+state["username"]+"** · "+c[4]+": "+state["signed_in"].replace("T"," ")[:16]+" UTC  \n"+c[5]+": "+state["expires"].replace("T"," ")[:16]+" UTC  \n"+pc(lang)[0]+": **"+str(state.get("remaining_daily_calls","—"))+"/60**"
def header_update(state,lang):
    c=sc(lang); active=bool(valid_session(state))
    if active:
        try:
            fresh=session_request("status","Bearer "+state["token"])
            state={**state,"remaining_daily_calls":fresh.get("remaining_daily_calls","—")}
        except Exception:state={**state,"remaining_daily_calls":"—"}
    return (session_info(state,lang),gr.update(value=c[1],interactive=not active),gr.update(value=c[2],interactive=active),gr.update(visible=active and state.get("username")=="admin",value=ac(lang)["nav"]),gr.update(value=ac(lang)["refresh"]))
def header_login(user,password,state,lang):
    try:
        if valid_session(state): raise GatewayError("already_signed_in")
        new=session_login(user,password)
        return (new,"","",gr.update(visible=False),"",*header_update(new,lang))
    except Exception:
        return (state,"","",gr.update(visible=True),sc(lang)[6],*header_update(state,lang))
def header_logout(state,lang):
    try:
        session_logout(state)
    except GatewayError as exc:
        if str(exc)!="authentication_failed": return (state,sc(lang)[6],*header_update(state,lang),gr.update(visible=False),[])
    except Exception:
        return (state,sc(lang)[6],*header_update(state,lang),gr.update(visible=False),[])
    return (None,sc(lang)[7],*header_update(None,lang),gr.update(visible=False),[])
def session_records(state,lang):
    if not valid_session(state) or state.get("username")!="admin":return gr.update(visible=False),[]
    try:
        data=session_request("records","Bearer "+state["token"])
        return gr.update(visible=True),{"sessions":data.get("sessions",[]),"runs":data.get("runs",[])}
    except Exception:return gr.update(visible=True),{"error":sc(lang)[6]}
def session_local(state):
    if valid_session(state):
        try:session_request("local","Bearer "+state["token"])
        except Exception:pass
    return gr.update(interactive=False)
def session_modal_open(state,lang):
    active=bool(valid_session(state))
    messages={
        "en":("Confirm protected comparison","Run comparison","You are signed in. Confirm the available credits to proceed."),
        "tr":("Korumalı karşılaştırma onayı","Karşılaştırmayı çalıştır","Oturumunuz açık. Devam etmek için kullanılabilir kotayı onaylayın."),
        "ko":("보호 비교 확인","비교 실행","로그인되어 있습니다. 실행 전 할당량을 확인하세요."),
        "fr":("Confirmer la comparaison protégée","Lancer la comparaison","Vous êtes connecté. Confirmez le quota disponible pour continuer."),
        "zh":("确认受保护的比较","运行比较","您已登录。请确认可用额度后继续。")}
    title,submit,notice=messages.get(lang,messages["en"]) if active else (modal_text(lang,0),modal_text(lang,2),tr("hosted_notice",lang)+" "+sc(lang)[10]+" "+sc(lang)[11])
    return gr.update(visible=True),gr.update(visible=not active),gr.update(visible=not active),"## "+title,gr.update(value=submit),notice
def session_modal_prepare(size,selected,user,password,confirm,lang,state):
    active=state if valid_session(state) else None
    def wrap(result, active):
        status=result.get("status")
        msg=tr("hosted_complete" if status=="complete" else "hosted_partial" if status=="partial" else "hosted_failure",lang)
        if status not in ("complete","partial"):msg+=" ("+result.get("error","gateway_error")+")"
        return result,"","",False,msg,gr.update(visible=False),active,*header_update(active,lang)
    if confirm is not True:return wrap({"status":"failed","models":hosted_selected(selected),"error":"credit_confirmation_required"},active)
    try:
        if not active:active=session_login(user,password)
        token=active["token"]
        # Reuse all existing allowlists, fixed-six validation, quota-stop and response validation.
        # The transport replaces Basic with server-issued Bearer; no actual password persists.
        result=submit_many(size,selected,active["username"],token,confirm,transport=lambda url,payload,_unused:quota_transport(url,payload,"Bearer "+token))
        if result.get("error")=="authentication_failed": active=None
        return wrap(result,active)
    except Exception:
        return wrap({"status":"failed","models":hosted_selected(selected),"error":"authentication_failed"},active)

ACADEMIC_CSS += """
.gradio-container .bvl-admin-panel {width:100%!important; min-width:0!important; max-width:100%!important; box-sizing:border-box!important; gap:16px!important;}
.gradio-container #bvl-admin-page .bvl-admin-toolbar {
  display:flex!important; flex-wrap:wrap!important; justify-content:flex-end!important; align-items:stretch!important;
  width:100%!important; min-width:0!important; max-width:100%!important; margin:0!important;
  padding:12px 18px!important; gap:12px!important; box-sizing:border-box!important;
  background:var(--bvl-paper)!important; border:1px solid var(--bvl-line)!important; border-radius:10px!important;
}
.gradio-container #bvl-admin-page .bvl-admin-toolbar button {
  display:flex!important; flex:0 0 280px!important; align-items:center!important; justify-content:center!important; align-self:stretch!important;
  min-width:min(100%,280px)!important; max-width:100%!important; min-height:52px!important; height:auto!important; padding:12px 20px!important;
  white-space:nowrap!important; overflow-wrap:normal!important; text-overflow:clip!important;
  line-height:1.35!important; font-weight:700!important; text-align:center; box-sizing:border-box!important;
  background:var(--bvl-bg)!important; color:var(--bvl-ink)!important; border:1px solid var(--bvl-line)!important; border-radius:8px!important;
}
.gradio-container #bvl-admin-page .bvl-admin-toolbar button:hover:enabled {background:var(--bvl-accent-tint)!important; border-color:var(--bvl-accent)!important;}
.gradio-container #bvl-admin-page .bvl-admin-toolbar button.primary {
  background:var(--bvl-accent)!important; color:#fff!important; border-color:var(--bvl-accent)!important;
}
.gradio-container #bvl-admin-page .bvl-admin-toolbar button.primary:hover:enabled {background:var(--bvl-accent-hover)!important;}
.gradio-container .bvl-admin-dashboard {display:grid; grid-template-columns:minmax(0,1fr); width:100%; min-width:0; gap:16px; color:var(--bvl-ink); box-sizing:border-box;}
.gradio-container .bvl-admin-heading,.gradio-container .bvl-admin-section,.gradio-container .bvl-admin-metrics article {background:var(--bvl-paper); border:1px solid var(--bvl-line); border-radius:10px; min-width:0; box-sizing:border-box;}
.gradio-container .bvl-admin-heading {padding:clamp(20px,3vw,34px); border-top:5px solid var(--bvl-accent);}
.gradio-container .bvl-admin-heading h1 {font-size:clamp(1.5rem,3vw,2.1rem)!important; color:var(--bvl-ink)!important; margin:8px 0 10px!important; line-height:1.25;}
.gradio-container .bvl-admin-heading p {margin:5px 0!important; color:var(--bvl-muted); line-height:1.6;}
.gradio-container .bvl-admin-heading span {font-weight:700; font-size:.82rem; color:var(--bvl-ink);}
.gradio-container .bvl-admin-heading small {display:inline-block; margin-top:10px; color:var(--bvl-muted);}
.gradio-container .bvl-admin-metrics {display:grid; gap:12px; grid-template-columns:repeat(auto-fit,minmax(min(100%,170px),1fr));}
.gradio-container .bvl-admin-metrics article {display:flex; flex-direction:column; padding:15px 18px; gap:8px; border-top:3px solid var(--bvl-accent);}
.gradio-container .bvl-admin-metrics strong {font-size:clamp(1.45rem,2vw,1.95rem); font-variant-numeric:tabular-nums; line-height:1.2; overflow-wrap:anywhere;}
.gradio-container .bvl-admin-metrics span {font-size:.91rem; line-height:1.4; color:var(--bvl-muted); font-weight:600;}
.gradio-container .bvl-admin-section {padding:clamp(12px,2vw,22px); min-width:0; max-width:100%; }
.gradio-container .bvl-admin-section h2 {font-size:1.14rem!important; line-height:1.4!important; margin:0 0 8px!important; color:var(--bvl-ink);}
.gradio-container .bvl-admin-count {font-size:.82rem; color:var(--bvl-muted); margin:0 0 12px!important;}
.gradio-container .bvl-admin-scroll {width:100%; min-width:0; overflow:auto; max-height:480px; border:1px solid var(--bvl-line); border-radius:7px;}
.gradio-container .bvl-admin-scroll table {width:100%; min-width:max-content; border-collapse:collapse; margin:0!important;}
.gradio-container .bvl-admin-scroll th,.gradio-container .bvl-admin-scroll td {padding:10px 12px!important; border:0; border-bottom:1px solid var(--bvl-line); text-align:start; line-height:1.5; font-size:.84rem; white-space:nowrap;}
.gradio-container .bvl-admin-scroll th {position:sticky; top:0; z-index:1; background:var(--bvl-bg); color:var(--bvl-ink); font-weight:700;}
.gradio-container .bvl-admin-scroll td {color:var(--bvl-ink); max-width:400px; overflow-wrap:anywhere; white-space:normal;}
.gradio-container .bvl-admin-scroll tbody tr:nth-child(even) {background:var(--bvl-bg);}
.gradio-container .bvl-admin-scroll .bvl-admin-empty {text-align:center; color:var(--bvl-muted); padding:24px!important;}
.gradio-container .bvl-admin-privacy p {line-height:1.65; color:var(--bvl-muted);}
.gradio-container .bvl-admin-sr {position:absolute; width:1px; height:1px; padding:0; margin:-1px; overflow:hidden; clip:rect(0,0,0,0); white-space:nowrap; border:0;}
@media(max-width:680px){
  .gradio-container #bvl-admin-page .bvl-admin-toolbar {padding:10px 12px!important;}
  .gradio-container #bvl-admin-page .bvl-admin-toolbar button {flex:1 1 100%!important; min-width:0!important; white-space:normal!important; overflow-wrap:anywhere!important;}
}
@media(max-width:620px){.gradio-container .bvl-admin-metrics {grid-template-columns:repeat(2,minmax(0,1fr));}.gradio-container .bvl-admin-metrics article {padding:12px;}}
"""

# Dedicated administrative view: server-authenticated, read-only and deliberately data-minimizing.
ADMIN_COPY = {
"en": {
 "nav":"Admin dashboard","back":"Return to laboratory","refresh":"Refresh dashboard","title":"Administration & operational activity","subtitle":"Account management overview · operational records · privacy",
 "intro":"Only an authenticated administrator may open this view. Rows are bounded recent records; totals are service-reported. Times are UTC.",
 "metrics":["Total users","Active users","Active sessions","Recorded sessions","API calls today","Remote runs","Local runs","Cloudflare cost guard"],
 "users":"Users, roles & quotas","sessions":"Session activity","events":"Model query log","privacy":"Privacy & retention","empty":"No recorded entries","unavailable":"Dashboard temporarily unavailable. Refresh to retry.","denied":"Administrator access is required.","unknown":"Not collected","role_admin":"Administrator","role_guest":"Guest","active":"Active","inactive":"Inactive","expired":"Expired","logout":"Signed out",
 "user_cols":["Username","Role","Account status","Expires (UTC)","Calls used today","Remaining today","Daily limit","Lifetime allowance remaining"],
 "session_cols":["Username","Role","Started (UTC)","Ended (UTC)","Expires (UTC)","Last activity (UTC)","Observed duration","End reason","Country","Pseudonymous network ID (not IP)","Remote runs","Local runs"],
 "event_cols":["Username","Model","Provider","Status","Time (UTC)","API calls (reserved)"],
 "privacy_retain":"Operational session and run retention (days)","privacy_network":"Full IP addresses and precise locations are not recorded in this dashboard. Named sessions do not collect or link country or network identity. Separate consent-based visitor aggregates are not linked to accounts; no IP or country is inferred from the gateway.",
 "privacy_quotas":"Personal quotas are separate from the shared Cloudflare cost-protection guard. Temporary-account lifetime allowance is also enforced. No passwords, API keys or session tokens are displayed.","quota_day":"Quota day (UTC)","read_only":"Read-only operational overview"
},
"tr": {
 "nav":"Yönetim paneli","back":"Laboratuvara dön","refresh":"Paneli yenile","title":"Yönetim ve işletim faaliyetleri","subtitle":"Hesap yönetimi özeti · işletim kayıtları · gizlilik",
 "intro":"Bu sayfayı yalnız kimliği doğrulanmış yönetici açabilir. Satırlar sınırlı sayıdaki son kayıtlardır; toplamlar hizmet tarafından bildirilir. Saatler UTC'dir.",
 "metrics":["Toplam kullanıcı","Aktif kullanıcı","Açık oturum","Kayıtlı oturum","Bugünkü API çağrısı","Uzak çalıştırma","Yerel çalıştırma","Cloudflare harcama koruması"],
 "users":"Kullanıcılar, roller ve kotalar","sessions":"Oturum faaliyetleri","events":"Model sorgu kayıtları","privacy":"Gizlilik ve saklama süresi","empty":"Kayıt bulunamadı","unavailable":"Yönetim paneline geçici olarak ulaşılamıyor. Yenileyerek tekrar deneyin.","denied":"Yönetici erişimi gerekiyor.","unknown":"Toplanmıyor","role_admin":"Yönetici","role_guest":"Misafir","active":"Aktif","inactive":"Pasif","expired":"Süresi doldu","logout":"Çıkış yaptı",
 "user_cols":["Kullanıcı adı","Rol","Hesap durumu","Bitiş (UTC)","Bugün kullanılan çağrı","Bugün kalan çağrı","Günlük sınır","Toplam kalan kullanım hakkı"],
 "session_cols":["Kullanıcı adı","Rol","Giriş (UTC)","Çıkış (UTC)","Bitiş (UTC)","Son etkinlik (UTC)","Gözlenen süre","Bitiş nedeni","Ülke","Takma ağ kimliği (IP değil)","Uzak koşu","Yerel koşu"],
 "event_cols":["Kullanıcı adı","Model","Sağlayıcı","Durum","Zaman (UTC)","API çağrısı (ayrılan)"],
 "privacy_retain":"Oturum ve çalıştırma kayıtlarının saklama süresi (gün)","privacy_network":"Bu panelde tam IP adresi ve kesin konum kaydedilmez. Kullanıcı oturumlarına ülke veya ağ kimliği bağlanmaz. Ayrı rızaya dayalı ziyaretçi istatistikleri hesaplarla eşleştirilmez; ağ geçidinden IP veya ülke tahmin edilmez.",
 "privacy_quotas":"Kişisel kotalar Cloudflare ortak harcama korumasından ayrıdır. Geçici hesapların toplam kullanım hakkı da korunur. Parolalar, API anahtarları ve oturum belirteçleri gösterilmez.","quota_day":"Kota günü (UTC)","read_only":"Salt okunur işletim özeti"
},
"ko": {
 "nav":"관리자 대시보드","back":"실험실로 돌아가기","refresh":"대시보드 새로고침","title":"관리 및 운영 활동","subtitle":"계정 관리 개요 · 운영 기록 · 개인정보 보호",
 "intro":"인증된 관리자만 이 화면을 열 수 있습니다. 표는 제한된 최근 기록이며 합계는 서비스가 보고한 값입니다. 시간은 UTC입니다.",
 "metrics":["전체 사용자","활성 사용자","활성 세션","기록된 세션","오늘 API 호출","원격 실행","로컬 실행","Cloudflare 비용 보호"],
 "users":"사용자, 역할 및 할당량","sessions":"세션 활동","events":"모델 쿼리 로그","privacy":"개인정보 및 보존 기간","empty":"기록 없음","unavailable":"대시보드를 일시적으로 사용할 수 없습니다. 새로고침하여 다시 시도하세요.","denied":"관리자 권한이 필요합니다.","unknown":"수집 안 함","role_admin":"관리자","role_guest":"게스트","active":"활성","inactive":"비활성","expired":"만료됨","logout":"로그아웃",
 "user_cols":["사용자 이름","역할","계정 상태","만료 (UTC)","오늘 사용","오늘 남음","일일 한도","전체 남은 허용량"],
 "session_cols":["사용자 이름","역할","시작 (UTC)","종료 (UTC)","만료 (UTC)","최근 활동 (UTC)","관측된 시간","종료 사유","국가","가명 네트워크 ID (IP 아님)","원격 실행","로컬 실행"],
 "event_cols":["사용자 이름","모델","제공자","상태","시간 (UTC)","예약 API 호출"],
 "privacy_retain":"운영 세션 및 실행 기록 보존 (일)","privacy_network":"이 화면에는 전체 IP 주소나 정확한 위치가 기록되지 않으며 사용자 세션에 국가 또는 네트워크 ID를 연결하지 않습니다. 별도의 동의 기반 방문 집계는 계정과 연결되지 않습니다. 게이트웨이에서 IP 또는 국가를 추론하지 않습니다.",
 "privacy_quotas":"개인 할당량은 Cloudflare 공동 비용 보호와 별개입니다. 임시 계정의 전체 허용량도 적용됩니다. 비밀번호, API 키 또는 세션 토큰은 표시하지 않습니다.","quota_day":"할당량 기준일 (UTC)","read_only":"읽기 전용 운영 개요"
},
"fr": {
 "nav":"Tableau d’administration","back":"Retour au laboratoire","refresh":"Actualiser le tableau","title":"Administration et activité opérationnelle","subtitle":"Vue des comptes · journaux opérationnels · confidentialité",
 "intro":"Seul un administrateur authentifié peut ouvrir cette vue. Les tableaux montrent un nombre limité de lignes récentes ; les totaux sont fournis par le service. Les heures sont en UTC.",
 "metrics":["Utilisateurs au total","Utilisateurs actifs","Sessions actives","Sessions enregistrées","Appels API aujourd’hui","Exécutions distantes","Exécutions locales","Protection des coûts Cloudflare"],
 "users":"Utilisateurs, rôles et quotas","sessions":"Activité des sessions","events":"Journal des requêtes modèles","privacy":"Confidentialité et conservation","empty":"Aucune entrée enregistrée","unavailable":"Tableau temporairement indisponible. Actualisez pour réessayer.","denied":"Un accès administrateur est requis.","unknown":"Non collecté","role_admin":"Administrateur","role_guest":"Invité","active":"Actif","inactive":"Inactif","expired":"Expiré","logout":"Déconnecté",
 "user_cols":["Identifiant","Rôle","État du compte","Expiration (UTC)","Appels utilisés aujourd’hui","Restant aujourd’hui","Limite quotidienne","Allocation globale restante"],
 "session_cols":["Identifiant","Rôle","Début (UTC)","Fin (UTC)","Expiration (UTC)","Dernière activité (UTC)","Durée observée","Motif de fin","Pays","ID réseau pseudonyme (pas d’IP)","Exécutions distantes","Exécutions locales"],
 "event_cols":["Identifiant","Modèle","Fournisseur","État","Heure (UTC)","Appels API (réservés)"],
 "privacy_retain":"Conservation des sessions et exécutions opérationnelles (jours)","privacy_network":"Les adresses IP complètes et la localisation précise ne sont pas enregistrées ici. Les sessions nominatives ne collectent ni ne lient le pays ou l’identité réseau. Les agrégats distincts des visites fondés sur le consentement ne sont pas liés aux comptes ; aucune IP ou pays n’est déduit de la passerelle.",
 "privacy_quotas":"Les quotas personnels sont distincts de la protection commune des coûts Cloudflare. La limite globale des comptes temporaires est également appliquée. Aucun mot de passe, clé API ou jeton de session n’est affiché.","quota_day":"Jour du quota (UTC)","read_only":"Aperçu opérationnel en lecture seule"
},
"zh": {
 "nav":"管理面板","back":"返回实验室","refresh":"刷新面板","title":"管理与运营活动","subtitle":"账户管理概览 · 运营记录 · 隐私",
 "intro":"仅经过身份验证的管理员可以打开此页面。表格显示数量有限的最近记录，统计总数由服务提供。时间均为 UTC。",
 "metrics":["用户总数","活跃用户","活跃会话","已记录会话","今日 API 调用","远程运行","本地运行","Cloudflare 费用保护"],
 "users":"用户、角色及配额","sessions":"会话活动","events":"模型查询日志","privacy":"隐私与保留期限","empty":"暂无记录","unavailable":"面板暂时不可用，请刷新重试。","denied":"需要管理员权限。","unknown":"未收集","role_admin":"管理员","role_guest":"访客","active":"活跃","inactive":"不活跃","expired":"已过期","logout":"已退出",
 "user_cols":["用户名","角色","账户状态","到期时间 (UTC)","今日已使用","今日剩余","每日上限","总剩余额度"],
 "session_cols":["用户名","角色","开始 (UTC)","结束 (UTC)","到期 (UTC)","最后活动 (UTC)","观察到的时长","结束原因","国家","假名网络标识 (不是 IP)","远程运行","本地运行"],
 "event_cols":["用户名","模型","提供商","状态","时间 (UTC)","API 调用 (预留)"],
 "privacy_retain":"运营会话与运行记录保留期限（天）","privacy_network":"此面板不记录完整 IP 地址或精确位置。实名会话不记录或关联国家和网络身份。单独的同意访问汇总数据不与账户关联；不会从网关推断 IP 或国家。",
 "privacy_quotas":"个人配额与 Cloudflare 共享费用保护独立；临时账户累计额度也会执行。不显示密码、API 密钥或会话令牌。","quota_day":"配额日期 (UTC)","read_only":"只读运营概览"
}}

# Aggregate traffic is deliberately separate from named-user session records.
ANALYTICS_ADMIN_COPY={
"en":("Optional visitor analytics (aggregate)","Visits in 30 days","Average observed visit","Recent rotating network count","Country/region","Device type","Visits","These consent-based aggregates are not linked to accounts. Network identifiers rotate daily: the recent distinct network count is not a count of people. No raw IP, account linkage or precise location is shown.","Analytics unavailable; no values inferred."),
"tr":("İsteğe bağlı ziyaretçi analitiği (toplu)","30 günlük ziyaret","Gözlenen ortalama ziyaret süresi","Yakın dönemin değişken ağ sayısı","Ülke/bölge","Cihaz türü","Ziyaret","Bu rızaya dayalı toplu istatistikler kullanıcı hesaplarıyla eşleştirilmez. Ağ tanımlayıcıları günlük yenilenir; yakın dönemin benzersiz ağ sayısı kişi sayısı değildir. Ham IP, hesap bağlantısı veya kesin konum gösterilmez.","Analitik kullanılamıyor; değer tahmin edilmedi."),
"ko":("선택적 방문 분석 (집계)","30일 방문","평균 관측 방문 시간","최근 순환 네트워크 수","국가/지역","기기 유형","방문","동의 기반 집계는 계정과 연결되지 않습니다. 네트워크 식별자는 매일 순환되므로 최근 고유 네트워크 수는 사람 수가 아닙니다. 원본 IP, 계정 연결 또는 정확한 위치는 표시하지 않습니다.","분석을 사용할 수 없으며 추정값을 표시하지 않습니다."),
"fr":("Analyse facultative des visites (agrégée)","Visites sur 30 jours","Durée observée moyenne","Réseaux récents à identifiant tournant","Pays/région","Type d’appareil","Visites","Ces agrégats fondés sur le consentement ne sont pas liés aux comptes. Les identifiants réseau changent chaque jour ; le nombre récent de réseaux distincts n’est pas un nombre de personnes. Aucune IP brute, liaison de compte ou localisation précise n’est affichée.","Analyse indisponible ; aucune valeur n'est déduite."),
"zh":("可选访问分析（汇总）","30 天访问次数","观察到的平均访问时长","近期轮换网络标识数","国家/地区","设备类型","访问次数","这些基于同意的汇总数据不与账户关联。网络标识每天轮换；近期不同网络标识数量并非人数。不显示原始 IP、账户关联或精确位置。","分析不可用，不推断数值。")}
def ac(lang):
    return ADMIN_COPY.get(lang,ADMIN_COPY["en"])

def admin_session(state):
    return valid_session(state) and state.get("username")=="admin"

def _admin_display(data,lang):
    from html import escape
    c=ac(lang)
    def safe(value,limit=160):
        if not isinstance(value,(str,int,float,bool)):return "—"
        return escape(str(value)[:limit],quote=True)
    def number(value):
        return value if isinstance(value,int) and not isinstance(value,bool) and value>=0 else "—"
    def role(value):
        return c["role_admin"] if value=="admin" else c["role_guest"] if value=="guest" else value
    def status(value):
        return c["active"] if value is True else c["inactive"] if value is False else "—"
    def date(value):
        return value.replace("T"," ").replace("Z","")[:19] if isinstance(value,str) and re.match(r"^\d{4}-\d{2}-\d{2}",value) else "—"
    def duration(value):
        if number(value)=="—":return "—"
        return f"{value//3600:02d}:{value%3600//60:02d}:{value%60:02d}"
    def country(value):
        return value if isinstance(value,str) and re.fullmatch(r"[A-Z]{2}",value) else c["unknown"]
    def network(value):
        # Accept only a pseudonymous hex ID; never expose a raw IP or arbitrary metadata.
        return value if isinstance(value,str) and re.fullmatch(r"[a-fA-F0-9]{16,128}",value) else c["unknown"]
    def reason(value):
        return c["logout"] if value=="logout" else c["expired"] if value=="expired" else value
    def rows(key):
        value=data.get(key,[])
        return [x for x in value[:250] if isinstance(x,dict)] if isinstance(value,list) else []
    def table(title,columns,body):
        head="".join(f'<th scope="col">{safe(x)}</th>' for x in columns)
        records="".join("<tr>"+"".join(f"<td>{safe(x,180)}</td>" for x in row)+"</tr>" for row in body)
        if not records:records=f'<tr><td class="bvl-admin-empty" colspan="{len(columns)}">{safe(c["empty"])}</td></tr>'
        return f'<section class="bvl-admin-section"><h2>{safe(title)}</h2><p class="bvl-admin-count">{len(body)}</p><div class="bvl-admin-scroll" tabindex="0" role="region" aria-label="{safe(title)}"><table><caption class="bvl-admin-sr">{safe(title)}</caption><thead><tr>{head}</tr></thead><tbody>{records}</tbody></table></div></section>'
    s=data.get("summary") if isinstance(data.get("summary"),dict) else {}
    p=data.get("privacy") if isinstance(data.get("privacy"),dict) else {}
    metrics=[number(s.get(k)) for k in ("total_users","active_users","active_sessions","total_sessions","today_calls","total_runs","local_runs")]
    metrics.append(f'{number(s.get("cloudflare_guard_used"))}/{number(s.get("cloudflare_guard_limit"))}')
    cards="".join(f'<article><strong>{safe(v)}</strong><span>{safe(label)}</span></article>' for label,v in zip(c["metrics"],metrics))
    users=[[x.get("username"),role(x.get("role")),status(x.get("active")),date(x.get("expires_at")),number(x.get("used_calls")),number(x.get("remaining")),number(x.get("quota")),number(x.get("lifetime_remaining"))] for x in rows("users")]
    sessions=[[x.get("username"),role(x.get("role")),date(x.get("started_at")),date(x.get("ended_at")),date(x.get("expires_at")),date(x.get("last_seen")),duration(x.get("duration_seconds")),reason(x.get("end_reason")),country(x.get("country")),network(x.get("network_hash")),number(x.get("query_count")),number(x.get("local_runs"))] for x in rows("sessions")]
    events=[[x.get("username"),x.get("model"),x.get("provider"),x.get("status"),date(x.get("at")),number(x.get("case_count"))] for x in rows("events")]
    z=ANALYTICS_ADMIN_COPY.get(lang,ANALYTICS_ADMIN_COPY["en"])
    analytics=data.get("analytics") if isinstance(data.get("analytics"),dict) else {}
    # Show aggregate-only fields. Session tables above intentionally do not consume analytics data.
    if analytics.get("available") is True:
        agg=[number(analytics.get("visits_30d")),duration(analytics.get("avg_seconds")),number(analytics.get("distinct_recent_networks"))]
        analytics_cards="".join(f'<article><strong>{safe(v)}</strong><span>{safe(label)}</span></article>' for label,v in zip(z[1:4],agg))
        def aggregate_rows(key,value_key,is_country=False):
            value=analytics.get(key,[])
            if not isinstance(value,list):return []
            return [[country(x.get(value_key)) if is_country else x.get(value_key),number(x.get("visits"))] for x in value[:100] if isinstance(x,dict)]
        analytics_html=f'<section class="bvl-admin-section bvl-admin-privacy"><h2>{safe(z[0])}</h2><p>{safe(z[7])}</p><div class="bvl-admin-metrics">{analytics_cards}</div></section>'+table(z[4],[z[4],z[6]],aggregate_rows("countries","country",True))+table(z[5],[z[5],z[6]],aggregate_rows("devices","device"))
    else:
        analytics_html=f'<section class="bvl-admin-section bvl-admin-privacy"><h2>{safe(z[0])}</h2><p>{safe(z[7])}</p><p>{safe(z[8])}</p></section>'
    quota_day=date(p.get("quota_day"))
    return f'''<main class="bvl-admin-dashboard" aria-label="{safe(c["nav"])}">
<header class="bvl-admin-heading"><span>{safe(c["read_only"])}</span><h1>{safe(c["title"])}</h1><p>{safe(c["subtitle"])}</p><p>{safe(c["intro"])}</p><small>{safe(c["quota_day"])}: {safe(quota_day)}</small></header>
<div class="bvl-admin-metrics">{cards}</div>
{table(c["users"],c["user_cols"],users)}
{table(c["sessions"],c["session_cols"],sessions)}
{table(c["events"],c["event_cols"],events)}
{analytics_html}
<section class="bvl-admin-section bvl-admin-privacy"><h2>{safe(c["privacy"])}</h2><p><strong>{safe(c["privacy_retain"])}:</strong> {safe(number(p.get("retention_days")))}</p><p>{safe(c["privacy_network"])}</p><p>{safe(c["privacy_quotas"])}</p></section>
</main>'''

def admin_close():
    # Clear immediately on exit or logout; no dashboard content is kept in gr.State.
    return False,gr.update(visible=False),gr.update(visible=True),""

def admin_view(state,lang):
    if not admin_session(state):return admin_close()
    try:
        data=session_request("admin-dashboard","Bearer "+state["token"])
        if not isinstance(data,dict) or "summary" not in data:raise GatewayError("invalid_response")
        content=_admin_display(data,lang)
    except Exception as exc:
        if str(exc) in ("authentication_failed","access_denied"):return admin_close()
        from html import escape
        content='<div class="bvl-admin-dashboard"><section class="bvl-admin-section"><h2>'+escape(ac(lang)["title"])+'</h2><p role="alert">'+escape(ac(lang)["unavailable"])+'</p></section></div>'
    return True,gr.update(visible=True),gr.update(visible=False),content

def admin_locale(state,lang,opened):
    return admin_view(state,lang) if opened else admin_close()

def admin_guard(state,opened):
    # Admin view is re-authorized periodically; an expired/revoked/unreachable session clears private data.
    if not opened:return (gr.skip(),)*4
    if not admin_session(state):return admin_close()
    try:
        data=session_request("status","Bearer "+state["token"])
        if not isinstance(data,dict) or data.get("username")!="admin":return admin_close()
    except Exception:return admin_close()
    return (gr.skip(),)*4

def admin_logout(state,lang):
    logged_out=header_logout(state,lang)
    return (*logged_out[:-2],*admin_close())


with gr.Blocks(title='Bibliographic Verification Lab',analytics_enabled=False) as app:
    gr.HTML(logo_masthead(),elem_classes=["bvl-shell"])
    session_state=gr.State(value=None,time_to_live=1800,delete_callback=session_delete)
    with gr.Row(elem_classes=["bvl-topline"]):
        with gr.Column(scale=3,min_width=0,elem_classes=["bvl-language-column"]):
            language=gr.Radio(choices=[tuple(row) for row in LANGUAGES],value='en',label='Language / Dil / 언어 / Langue / 语言',interactive=True,elem_classes=['bvl-language'])
        with gr.Column(scale=2,min_width=0,elem_id="bvl-account"):
            account_status=gr.Markdown(session_info(None,"en"),elem_classes=["bvl-account-status"])
            with gr.Row(elem_classes=["bvl-account-actions"]):
                login_btn=gr.Button(sc("en")[1],elem_id="bvl-login-btn")
                logout_btn=gr.Button(sc("en")[2],interactive=False)
                records_btn=gr.Button(ac("en")["nav"],visible=False,elem_id="bvl-admin-btn")
            account_message=gr.Markdown("",elem_classes=["bvl-account-message"])
    with gr.Column(visible=False,elem_classes=["bvl-box"]) as login_panel:
        login_notice=gr.Markdown(sc("en")[10])
        login_user=gr.Textbox(label=tr("hosted_user","en"),max_lines=1)
        login_password=gr.Textbox(label=tr("hosted_password","en"),type="password",max_lines=1)
        with gr.Row():
            login_submit=gr.Button(sc("en")[1],variant="primary",elem_id="bvl-login-submit")
            login_cancel=gr.Button(modal_text("en",3))
    admin_page_state=gr.State(value=False)
    with gr.Column(visible=False,elem_classes=["bvl-admin-panel"],elem_id="bvl-admin-page") as records_panel:
        with gr.Row(elem_classes=["bvl-admin-toolbar"]):
            back_to_lab=gr.Button(ac("en")["back"])
            refresh_records=gr.Button(ac("en")["refresh"],variant="primary")
        records_data=gr.HTML("",elem_classes=["bvl-shell"])
    account_outputs=[account_status,login_btn,logout_btn,records_btn,refresh_records]
    login_btn.click(lambda:gr.update(visible=True),outputs=login_panel,queue=False,api_name=False)
    login_cancel.click(lambda:(gr.update(visible=False),"",""),outputs=[login_panel,login_user,login_password],queue=False,api_name=False)
    login_submit.click(header_login,inputs=[login_user,login_password,session_state,language],outputs=[session_state,login_user,login_password,login_panel,account_message,*account_outputs],queue=False,api_name=False)
    language.change(lambda state,lang:(*header_update(state,lang),sc(lang)[10],gr.update(value=sc(lang)[1]),gr.update(value=modal_text(lang,3)),gr.update(label=tr("hosted_user",lang)),gr.update(label=tr("hosted_password",lang))),inputs=[session_state,language],outputs=[*account_outputs,login_notice,login_submit,login_cancel,login_user,login_password],queue=False,api_name=False)
    timer=gr.Timer(30)
    timer.tick(header_update,inputs=[session_state,language],outputs=account_outputs,queue=False,api_name=False)
    models=gr.State(value=MODELS)
    suite_state=gr.State(value=None)
    own_state=gr.State(value=None)
    remote_state=gr.State(value=None)
    with gr.Column(visible=True,elem_classes=["bvl-public-page"],elem_id="bvl-public-page") as public_panel:
        @gr.render(inputs=[language,suite_state,own_state,models],triggers=[app.load,language.change])
        def interface(lang,last_suite,last_own,selection):
            saved_suite=suite_display(last_suite,lang)
            saved_own=own_display(last_own,lang)
            selection=selection if isinstance(selection,list) else list(MODELS)
            remote_count=len(hosted_selected(selection))
            permitted=bool(selection) and remote_count<=MAX_HOSTED_MODELS
            t=lambda key: tr(key,lang)
            gr.HTML(consent_html(lang),elem_classes=["bvl-shell"])
            gr.HTML(evidence_network_html(lang,t('title'),t('intro')),elem_classes=["bvl-shell"])
            gr.HTML(bvl_hero(lang),elem_classes=["bvl-shell"])
            with gr.Column(visible=False,elem_classes=["lab-modal-overlay"],elem_id="bvl-quota-overlay") as quota_modal:
                with gr.Column(elem_classes=["lab-modal-card"],elem_id="bvl-quota-dialog"):
                    quota_text=gr.Markdown("")
                    quota_close=gr.Button(quota_copy(lang)[3],variant="primary",elem_classes=["lab-run"])
            quota_close.click(lambda:gr.update(visible=False),outputs=quota_modal,queue=False,api_name=False)
            # Recreate the Tabs parent on language render; keeping its key retains stale tab registrations.
            with gr.Tabs(selected=0,overflow_behavior="wrap",elem_classes=["bvl-nav"]):
                with gr.Tab(t('comparison'),id=0,elem_classes=["bvl-panel"]):
                    gr.Markdown(t('how'),elem_classes=['bvl-note'])
                    nv_choices=[m for m in remote_choices() if m.startswith("NVIDIA NIM:") and m not in UNAVAILABLE_NVIDIA]
                    cf_choices=[m for m in remote_choices() if m.startswith("Cloudflare Workers AI:") and m not in CF_UNAVAILABLE]
                    hf_choices=[m.model for m in CATALOG if m.provider=="Hugging Face Inference Providers"]
                    with gr.Accordion("Hugging Face local · "+str(len(MODELS)),open=True,elem_classes=["lab-provider"]):
                        local_models=gr.CheckboxGroup(choices=MODELS,value=[m for m in MODELS if m in selection],label=t('registry'),interactive=True,key='local-models')
                        group_buttons(local_models,MODELS,lang)
                    with gr.Accordion("NVIDIA NIM · "+str(len(nv_choices)),open=False,elem_classes=["lab-provider"]):
                        nvidia_models=gr.CheckboxGroup(choices=nv_choices,value=[m for m in nv_choices if m in selection],label=t('registry'),interactive=True,key='nv-models')
                        group_buttons(nvidia_models,nv_choices,lang)
                        gr.Markdown(pc(lang)[4]+" (google/gemma-3-4b-it, google/gemma-3-12b-it)",elem_classes=["bvl-note"])
                    with gr.Accordion("Cloudflare Workers AI · "+str(len(cf_choices)),open=False,elem_classes=["lab-provider"]):
                        cf_models=gr.CheckboxGroup(choices=cf_choices,value=[m for m in cf_choices if m in selection],label=t('registry'),interactive=bool(cf_choices),key='cf-models')
                        if cf_choices: group_buttons(cf_models,cf_choices,lang)
                        gr.Markdown(cfc(lang)[0],elem_classes=["bvl-note"])
                    with gr.Accordion("Hugging Face hosted API · "+str(len(hf_choices))+" · Not configured",open=False,elem_classes=["lab-provider"]):
                        gr.CheckboxGroup(choices=hf_choices,value=[],label="Not configured / Yapılandırılmadı",interactive=False)
                    size=gr.Radio(choices=['6','12','24'],value='6',label=t('size'),interactive=not remote_count,key='case-size')
                    gr.Markdown("### "+t("hosted_title")+"\n\n"+t("hosted_notice"),elem_classes=["bvl-hosted-copy"])
                    gr.Markdown(t("hosted_configured") if configured_url() else t("hosted_unconfigured"),elem_classes=["bvl-hosted-config"])
                    with gr.Column(visible=False,elem_classes=["lab-modal-overlay"],elem_id="lab-access-overlay") as hosted_auth:
                        with gr.Column(elem_classes=["lab-modal-card"],elem_id="lab-access-dialog"):
                            modal_title=gr.Markdown("## "+modal_text(lang,0))
                            modal_notice=gr.Markdown(t("hosted_notice")+" "+sc(lang)[10]+" "+sc(lang)[11])
                            modal_budget=gr.Markdown(t_batch(lang,remote_count,len([m for m in selection if m in MODELS])),elem_classes=["lab-budget"])
                            username=gr.Textbox(label=t("hosted_user"),max_lines=1)
                            password=gr.Textbox(label=t("hosted_password"),type="password",max_lines=1)
                            credits=gr.Checkbox(label=t("hosted_confirm"),value=False)
                            modal_submit=gr.Button(modal_text(lang,2),variant="primary",elem_classes=["lab-run"])
                            with gr.Row():
                                modal_close=gr.Button(modal_text(lang,3),elem_id="lab-access-close")
                                form_label, form_notice, form_link = access_form(lang)
                                request_access=gr.Button(form_label, link=form_link, link_target="_blank", interactive=bool(form_link), elem_classes=["bvl-action"])
                            gr.Markdown(form_notice)
                    batch_status=gr.Markdown(t_batch(lang,remote_count,len([m for m in selection if m in MODELS])),elem_classes=["lab-budget"])
                    hosted_status=gr.Markdown("",elem_classes=["bvl-status"])
                    button=gr.Button(t('run'),variant='primary',elem_classes=['lab-run'],visible=not remote_count,interactive=permitted,key='run-local')
                    open_access=gr.Button(modal_text(lang,1),variant='primary',visible=bool(remote_count),interactive=permitted,elem_classes=['lab-run'],elem_id="lab-open-access",key="run-remote")
                    summary=gr.Markdown(saved_suite[0],elem_classes=['bvl-status'],key='suite-summary',preserved_by_key=[])
                    chart=gr.HTML(value=saved_suite[1],elem_classes=['bvl-chart'],key='suite-chart',preserved_by_key=[])
                    comparison=gr.Dataframe(value=saved_suite[2],headers=[t(k) for k in ['Model','Status','N','Correct','Accuracy','Macro F1','Missed conflicts','False conflict flags','Missed reviews','Invalid','Seconds']],interactive=False,elem_classes=["bvl-table"],key="suite-comparison",preserved_by_key=[])
                    table=gr.Dataframe(value=saved_suite[3],headers=[t(k) for k in ['Model']+HEADERS],interactive=False,elem_classes=["bvl-table"],key="suite-cases",preserved_by_key=[])
                    gr.Markdown('### '+t('matrix'),elem_classes=['bvl-section'])
                    matrix=gr.Dataframe(value=saved_suite[4],headers=[t(k) for k in ['Model','Reference','MATCH','REVIEW','CONFLICT','INVALID']],interactive=False,elem_classes=["bvl-table"],key="suite-matrix",preserved_by_key=[])
                    with gr.Row():
                        csv_file=gr.File(value=saved_suite[6],label=t('csv'),interactive=False,key='suite-csv',preserved_by_key=[])
                        json_file=gr.File(value=saved_suite[7],label=t('json'),interactive=False,key='suite-json',preserved_by_key=[])
                    metrics=gr.JSON(value=saved_suite[5],label=t('metrics'),elem_classes=['bvl-json'],key='suite-metrics',preserved_by_key=[])
                    gr.Markdown('### '+t('audit')+'\n\n'+t('audit_note'),elem_classes=['bvl-section'])
                    audit=gr.Dataframe(value=saved_suite[8],headers=[t(k) for k in AUDIT_HEADERS],interactive=False,elem_classes=["bvl-table"],key="suite-audit",preserved_by_key=[])
                    for selection in (local_models,nvidia_models,cf_models):
                        selection.change(gateway_ui_selection,inputs=[local_models,nvidia_models,cf_models,size,language,models],
                                         outputs=[models,hosted_auth,size,username,password,credits,batch_status,button,open_access,modal_budget],queue=False,api_name=False)
                    open_access.click(session_modal_open,inputs=[session_state,language],outputs=[hosted_auth,username,password,modal_title,modal_submit,modal_notice],queue=False,api_name=False)
                    modal_close.click(close_modal,outputs=[hosted_auth,username,password,credits],queue=False,api_name=False)
                    local_start=button.click(session_local,inputs=session_state,outputs=language,queue=False,api_name=False)
                    local_run=local_start.then(guarded_local,inputs=[size,local_models,language,suite_state],outputs=[summary,chart,comparison,table,matrix,metrics,csv_file,json_file,audit,suite_state,quota_modal,quota_text],concurrency_limit=1,api_name=False)
                    local_run.then(lambda:gr.update(interactive=True),outputs=language,queue=False,api_name=False)
                    hosted_lock=modal_submit.click(hosted_begin,inputs=language,outputs=[hosted_auth,language,open_access,local_models,nvidia_models,cf_models,hosted_status],queue=False,api_name=False)
                    protected_submit=hosted_lock.then(session_modal_prepare,inputs=[size,models,username,password,credits,language,session_state],
                        outputs=[remote_state,username,password,credits,hosted_status,hosted_auth,session_state,*account_outputs],queue=False,api_name=False)
                    # Queue the original GPU work separately; only sanitised remote rows enter State.
                    hosted_run=protected_submit.then(guarded_suite,inputs=[size,models,language,suite_state,remote_state],
                        outputs=[summary,chart,comparison,table,matrix,metrics,csv_file,json_file,audit,suite_state,quota_modal,quota_text],concurrency_limit=1,api_name=False)
                    hosted_run.then(hosted_finish,inputs=[language,models],outputs=[hosted_auth,language,open_access,local_models,nvidia_models,cf_models],queue=False,api_name=False)
                with gr.Tab(t('own'),id=3,elem_classes=["bvl-panel"]):
                    gr.Markdown(t('own_note'),elem_classes=['bvl-note'])
                    with gr.Row():
                        with gr.Column(elem_classes=["bvl-box"]):
                            gr.Markdown('### '+t('Candidate'))
                            at=gr.Textbox(value='Fictional Oak Atlas',label=t('book_title'),max_lines=1,interactive=True,key="own-at")
                            ay=gr.Textbox(value='2024',label=t('year'),max_lines=1,interactive=True,key="own-ay")
                            ap=gr.Textbox(value='120',label=t('pages'),max_lines=1,interactive=True,key="own-ap")
                        with gr.Column(elem_classes=["bvl-box"]):
                            gr.Markdown('### '+t('Evidence'))
                            bt=gr.Textbox(value='Fictional Oak Atlas',label=t('book_title'),max_lines=1,interactive=True,key="own-bt")
                            by=gr.Textbox(value='2024',label=t('year'),max_lines=1,interactive=True,key="own-by")
                            bp=gr.Textbox(value='125',label=t('pages'),max_lines=1,interactive=True,key="own-bp")
                    own_models=gr.CheckboxGroup(choices=MODELS,value=MODELS,label=t('registry'),interactive=True,key='own-models')
                    own_button=gr.Button(t('own_run'),variant='primary',elem_classes=['lab-run'])
                    own_ref=gr.Markdown(saved_own[0],elem_classes=['bvl-status'],key='own-ref',preserved_by_key=[])
                    own_results=gr.Dataframe(value=saved_own[1],headers=[t(k) for k in ['Model','Prediction','Outcome','Seconds','Status']],interactive=False,elem_classes=["bvl-table"],key="own-results",preserved_by_key=[])
                    gr.Markdown('### '+t('audit'),elem_classes=['bvl-section'])
                    own_audit=gr.Dataframe(value=saved_own[2],headers=[t(k) for k in AUDIT_HEADERS],interactive=False,elem_classes=["bvl-table"],key="own-audit",preserved_by_key=[])
                    own_start=own_button.click(session_local,inputs=session_state,outputs=language,queue=False,api_name=False)
                    own_run=own_start.then(guarded_custom,[at,ay,ap,bt,by,bp,own_models,language],[own_ref,own_results,own_audit,own_state,quota_modal,quota_text],concurrency_limit=1,api_name=False)
                    own_run.then(lambda:gr.update(interactive=True),outputs=language,queue=False,api_name=False)
                with gr.Tab(t('dataset'),id=1,elem_classes=["bvl-panel"]):
                    gr.Markdown('### '+t('rule')+'\n'+t('rule_explanation')+'\n\n'+RULE,elem_classes=['bvl-note','bvl-section'])
                    gr.Dataframe(value=[list(r[:4])+[t(r[4])] for r in CASES],headers=[t(k) for k in HEADERS[:5]],interactive=False,elem_classes=["bvl-table"])
                with gr.Tab(t('limits'),id=2,elem_classes=["bvl-panel"]):
                    gr.Markdown(t('scope'),elem_classes=['bvl-note'])
                    gr.JSON(value={'loaded_models':list(loaded),'load_failures':load_errors,'dataset':DATASET_VERSION},label=t('startup'),elem_classes=["bvl-json"])
                    gr.JSON(value=provenance(),label=t('provenance'),elem_classes=["bvl-json"])
                with gr.Tab(t('provider_tab'),id=4,elem_classes=["bvl-panel"]):
                    gr.Markdown(t('provider_notice'),elem_classes=['bvl-note'])
                    all_rows=public_rows(loaded,lang)
                    for row in all_rows:
                        if row[0]+":"+row[1] in UNAVAILABLE_NVIDIA:row[3]=pc(lang)[4]
                        elif row[0]+":"+row[1] in CF_UNAVAILABLE:row[3]=cfc(lang)[1]
                    with gr.Tabs():
                        for provider in dict.fromkeys(row[0] for row in all_rows):
                            with gr.Tab(provider):
                                gr.Dataframe(value=[row for row in all_rows if row[0]==provider],headers=t('provider_headers').split('|'),interactive=False,elem_classes=["bvl-table"])
            gr.HTML(credit_html(lang),elem_classes=["bvl-credit-fallback"])
    admin_outputs=[admin_page_state,records_panel,public_panel,records_data]
    logout_btn.click(admin_logout,inputs=[session_state,language],outputs=[session_state,account_message,*account_outputs,*admin_outputs],queue=True,concurrency_id="bvl-admin-view",concurrency_limit=1,api_name=False)
    for control in (records_btn,refresh_records):
        control.click(admin_view,inputs=[session_state,language],outputs=admin_outputs,queue=True,concurrency_id="bvl-admin-view",concurrency_limit=1,api_name=False)
    back_to_lab.click(admin_close,outputs=admin_outputs,queue=True,concurrency_id="bvl-admin-view",concurrency_limit=1,api_name=False)
    language.change(lambda lang:gr.update(value=ac(lang)["back"]),inputs=language,outputs=back_to_lab,queue=False,api_name=False)
    language.change(admin_locale,inputs=[session_state,language,admin_page_state],outputs=admin_outputs,queue=True,concurrency_id="bvl-admin-view",concurrency_limit=1,api_name=False)
    timer.tick(admin_guard,inputs=[session_state,admin_page_state],outputs=admin_outputs,queue=True,concurrency_id="bvl-admin-view",concurrency_limit=1,api_name=False)
    app.load(fn=None,inputs=language,outputs=None,js=credit_js(),queue=False,api_name=False)
    language.change(fn=None,inputs=language,outputs=None,js=credit_js(),queue=False,api_name=False)
app.queue(max_size=8).launch(css=ACADEMIC_CSS+"\n"+Path(__file__).with_name("analytics_consent.css").read_text(encoding="utf-8"),head=consent_head())
