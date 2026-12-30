import csv
import json
import re
import tempfile
import time
import unicodedata
from collections import Counter
from pathlib import Path
from bvl_credit import credit_html
from bvl_brand import logo_masthead
from evidence_network import evidence_network_html
from bvl_globe import globe_head
from analytics_consent import consent_html, consent_head
from public_discovery import discovery_app_kwargs, discovery_head
import gradio as gr
import spaces
import torch
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
from benchmark_core import MODELS, DATASET_VERSION, LABELS, HEADERS, CASES, RULE, reference, analyse, pairwise, AUDIT_HEADERS
from benchmark_v2 import science_ui
from provider_catalog import public_rows, CATALOG
from gateway_client import remote_choices, hosted_selected, configured_url, submit_remote, submit_many, MAX_HOSTED_MODELS

# Separate demonstration set: fictional titles; no private research examples.

def sanitize_model_text(value):
    """Keep observable model text, but do not persist common credential forms."""
    if not isinstance(value,str): return value
    patterns = (
        r"(?i)\b(?:bearer|basic)\s+[A-Za-z0-9_+/=.-]{12,}",
        r"\b(?:hf_|gh[pousr]_|github_pat_|sk-|nvapi-|AIza|AKIA|ASIA)[A-Za-z0-9_+./=-]{16,}",
        r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}",
    )
    for pattern in patterns: value=re.sub(pattern,"[redacted credential]",value)
    return value

def sanitize_model_result(value):
    if isinstance(value,str): return sanitize_model_text(value)
    if isinstance(value,list): return [sanitize_model_result(v) for v in value]
    if isinstance(value,dict): return {k:sanitize_model_result(v) for k,v in value.items()}
    return value

def csv_safe_cell(value):
    """Neutralise spreadsheet formula starters, including compatibility lookalikes."""
    if not isinstance(value,str): return value
    value=sanitize_model_text(value)
    check=unicodedata.normalize("NFKC",value)
    check=check.lstrip("".join(ch for ch in check if ch.isspace() or unicodedata.category(ch)[0] in ("C","Z")))
    return "'"+value if check.startswith(("=","+","-","@")) else value

def csv_safe_rows(rows):
    return [[csv_safe_cell(cell) for cell in row] for row in rows]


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
        load_errors[model_id] = type(e).__name__[:80]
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
            rows.append([model_id,ident,category,a,b,gold,label,sanitize_model_text(raw.strip()),'Correct' if label==gold else 'Incorrect'])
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
    def verified_shape(value):
        return value if isinstance(value,str) and re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}",value) else None
    return {'dataset_version':DATASET_VERSION,'rule_sha256':hashlib.sha256(RULE.encode()).hexdigest(),
            'app_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'source_commit':None,'model_revision_status':'runtime_reported_not_pinned',
            'model_revisions':{m:verified_shape(getattr(llm.config,'_commit_hash',None)) for m,(_,llm) in loaded.items()},
            'tokenizer_revisions':{m:verified_shape(getattr(tokenizer,'init_kwargs',{}).get('_commit_hash')) for m,(tokenizer,_) in loaded.items()},
            'hosted_model_revision_status':'unknown_unless_provider_explicitly_reports_immutable_revision',
            'max_new_tokens':12,'decoding':'greedy','transformers':transformers.__version__,'torch':str(torch.__version__)}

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
    from benchmark_v2 import validate_fresh_legacy_rows, fresh_legacy_diagnostics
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
            validate_fresh_legacy_rows(pred,model,case,complete=True)
            r=pred[0]
            rows.append(r)
            results.append([model,t(r[6]),t(r[8]),round(elapsed,3),t('complete')])
            canonical.append([model,r[6],r[8],round(elapsed,3),"complete"])
        except Exception as e:
            results.append([model,None,None,None,t('failure')+': '+type(e).__name__])
            canonical.append([model,None,None,None,'failure:'+type(e).__name__])
    displayed=(t('reference_only')+': **'+t(gold)+'**',results,pairwise(rows))
    if capture:
        science=fresh_legacy_diagnostics(rows,[{"model":r[0],"status":"complete" if r[4]=="complete" else "failed"} for r in canonical],case)
        return (*displayed,{'gold':gold,'results':canonical,'pairs':pairwise(rows),'scientific_v2':science})
    return displayed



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
    from benchmark_v2 import validate_fresh_legacy_rows, fresh_legacy_diagnostics
    from datetime import datetime, timezone
    import hashlib, uuid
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
    run_time=datetime.now(timezone.utc)
    run_id="bvl-"+run_time.strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex[:12]
    expected_cases=CASES[:int(size)]
    dataset_hash=hashlib.sha256(json.dumps(expected_cases,ensure_ascii=False,separators=(",",":")).encode("utf-8")).hexdigest()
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
                    rows=sanitize_model_result(bundle["rows"])
                    report={"status":"failed","model":model_id,"source":"protected_gateway","error":next((a["status"] for a in sanitize_model_result(bundle["audit"]) if isinstance(a,dict) and re.fullmatch(r"provider_http_[0-9]{3}|provider_call_failed",str(a.get("status","")))),"partial_response"),
                            "received":len(rows),"audit":sanitize_model_result(bundle["audit"]),"score":None}
                elif len(bundle.get("rows",[]))!=6:
                    rows=[]
                    report={"status":"failed","model":model_id,"source":"protected_gateway","error":"incomplete_response"}
                else:
                    rows=sanitize_model_result(bundle["rows"])
                    report=analyse(model_id,rows,bundle["elapsed"])
                    report.update(source="protected_gateway",audit=sanitize_model_result(bundle["audit"]),max_tokens=12)
            validate_fresh_legacy_rows(rows,model_id,expected_cases,complete=report["status"]=="complete")
            if rows:
                all_rows.extend(rows)
                with (run_folder/f'model_{index:02d}.csv').open('w',encoding='utf-8-sig',newline='') as f:
                    w=csv.writer(f); w.writerow(['Model']+HEADERS); w.writerows(csv_safe_rows(rows))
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
            w=csv.writer(f); w.writerow(['Model']+HEADERS); w.writerows(csv_safe_rows(all_rows))
        pairs=pairwise(completed_rows)
        science=fresh_legacy_diagnostics(completed_rows,reports,expected_cases)
        json_path.write_text(json.dumps({'run_id':run_id,'run_started_utc':run_time.isoformat().replace("+00:00","Z"),'dataset_sha256':dataset_hash,'dataset':DATASET_VERSION,'transformers':transformers.__version__,'torch':str(torch.__version__),'request_n':int(size),'selected_models':selected,'decoding':'greedy local; gateway temperature 0, max_tokens=12','provenance':provenance(),'pairwise_headers':AUDIT_HEADERS,'pairwise':pairs,'pairwise_legacy_note':'Historical/legacy field uses the original comparison convention; authoritative new-run validity-filtered diagnostics are under scientific_v2.','scientific_v2':science,'results':reports,'limitation':'Illustrative synthetic cases only; no claims of generalisation or human performance. Partial/failed model runs are not scored or included in pairwise statistics.'},ensure_ascii=False,indent=2),encoding='utf-8')
        summary_text=f'{tr("progress",lang)}: **{index}/{len(selected)}** · {tr("complete",lang)}: {sum(r["status"]=="complete" for r in reports)} · {tr("failure",lang)}: {sum(r["status"]=="failed" for r in reports)}'
        display_rows=[r[:5]+[tr(r[5],lang),tr(r[6],lang),r[7],tr(r[8],lang)] for r in all_rows]
        display_matrices=[[r[0],tr(r[1],lang)]+r[2:] for r in matrices]
        displayed=(summary_text,chart_html(reports,lang),comparison,display_rows,display_matrices,reports,str(csv_path),str(json_path),pairs)
        if capture:
            # Snapshot canonical rows/reports and immutable checkpoint file paths.
            # Copy lists so previous yielded states cannot mutate on later iterations.
            snapshot={"index":index,"total":len(selected),"reports":list(reports),"rows":list(all_rows),"matrices":list(matrices),"pairs":list(pairs),"scientific_v2":science,"csv":str(csv_path),"json":str(json_path)}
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
    from benchmark_v2 import v2_pair_table, science_ui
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
    science=snapshot.get("scientific_v2")
    title,note,_=science_ui(lang)
    if science:
        summary+="\n\n**"+title+"**. "+note
    # Never put legacy agreement values under the new validity-filtered headings.
    diagnostic={"legacy_model_reports":reports,"scientific_v2":science} if science else reports
    return summary,chart_html(reports,lang),comparison,rows,matrices,diagnostic,snapshot["csv"],snapshot["json"],v2_pair_table(science)


def own_display(snapshot,lang):
    from benchmark_v2 import v2_pair_table, science_ui
    t=lambda key:tr(key,lang)
    if not snapshot:return t("empty"),[],[]
    rows=[]
    for m,pred,outcome,seconds,status in snapshot["results"]:
        status=t("complete") if status=="complete" else t("failure")+": "+status.split(":",1)[-1]
        rows.append([m,t(pred) if pred is not None else None,t(outcome) if outcome is not None else None,seconds,status])
    science=snapshot.get("scientific_v2")
    title,note,_=science_ui(lang)
    summary=t("reference_only")+": **"+t(snapshot["gold"])+"**"
    if science:summary+="\n\n**"+title+"**. "+note
    return summary,rows,v2_pair_table(science)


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
        request=Request(url,data=json.dumps(payload,separators=(",",":"),ensure_ascii=False).encode("utf-8"),headers={"Authorization":auth,"Content-Type":"application/json","Accept":"application/json","Cache-Control":"no-store","User-Agent":"BibliographicVerificationLab/1.0 (+https://huggingface.co/spaces/cagdasinal/bibliographic-verification-demo)"},method="POST")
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
LOGOUT_UNCONFIRMED = {
    "en":"Signed out here. Server revocation could not be confirmed; the old session may remain valid until expiry.",
    "tr":"Buradaki oturum kapatıldı. Sunucuda iptal doğrulanamadı; eski oturum süresi dolana kadar geçerli olabilir.",
    "ko":"이 화면에서 로그아웃했습니다. 서버 세션 취소는 확인되지 않았으며 만료 때까지 유효할 수 있습니다.",
    "fr":"Déconnecté ici. La révocation serveur n’a pas pu être confirmée ; l’ancienne session peut rester valide jusqu’à expiration.",
    "zh":"已在此退出登录。服务器撤销未能确认，旧会话可能在到期前仍然有效。",
}
def header_logout(state,lang):
    confirmed=True
    try:
        session_logout(state)
    except GatewayError as exc:
        confirmed=str(exc)=="authentication_failed"
    except Exception:
        confirmed=False
    # Explicit logout always clears this session and its private DOM, even offline.
    message=sc(lang)[7] if confirmed else LOGOUT_UNCONFIRMED.get(lang,LOGOUT_UNCONFIRMED["en"])
    return (None,message,*header_update(None,lang),gr.update(visible=False),[])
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
  min-width:min(100%,300px)!important; max-width:100%!important; min-height:52px!important; height:auto!important; padding:12px 20px!important;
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


# Public project pages: static, read-only material; never derived from visitor inputs.
# Historical records are curated at release time from already-public or verified synthetic
# records. Persist by reviewing and committing future official synthetic exports to this
# source. Personal/custom records, private blind data, session ids, keys and telemetry
# are intentionally excluded. No provider requests occur when viewing these pages.
PROJECT_PAGES = {
 "en": {"about":"About the project","results":"Research results","back":"Back to laboratory","title":"Dynamic Decision Authority Between Humans and Artificial Intelligence",
 "questions":("Research question","Why this project?","How the laboratory works","Research phases","Expected outputs and contribution","Scope and responsible research"),
 "body":("When should an AI system decide, defer to a human, or flag a human decision for review? Confidence is not authority. Two systems may agree and still be wrong; a decision needs independent evidence, consideration of uncertainty, and an appropriate authority threshold.",
 "The project aims to establish a measurable framework for shared decision authority. It separates the probability of correctness from permission to act, accounting for incomplete evidence, error and waiting costs, reversibility, and the capacity of human and AI reviewers. Neither side is assumed infallible.",
 "The public Bibliographic Verification Lab uses fictional catalogue metadata. Models classify candidate/evidence pairs as MATCH, REVIEW or CONFLICT. An independently defined deterministic reference is used to measure errors, missed conflicts, unnecessary flags and agreement. This small demonstration illustrates the method; it does not prove that the complete authority framework works.",
 "Phase 1 (planned for January–February 2027): model-only evaluation on a larger, independently labelled synthetic dataset, repeated and version-pinned trials. Later phase (planned for June–July 2027, conditional on funding and appropriate independent ethics review): human–AI evaluation with voluntary participants, informed consent and protected data. We will compare independent agreement, joint error and correction before proposing decision-authority rules.",
 "We plan to release reproducible protocols, source code, appropriately shareable synthetic datasets, and aggregate findings including negative results, and to prepare an academic article for independent review. Publication and funding are not guaranteed. The intended contribution is better understanding of when an additional independent check or human review is warranted, not a claim of model superiority.",
 "Independent research by Çağdaş İNAL. The demo is educational and restricted to fictional metadata; it does not collect human-subject research data and makes no real-world safety or decision-automation claim. Human-subject research will begin only after appropriate approvals and safeguards."),
 "rtitle":"Archived research results","rintro":"Previously observed, verified synthetic smoke tests — saved in this release. Viewing them does not run a model or consume credits. These are small feasibility observations, not rankings or evidence of generalisation.",
 "rcols":("Date","Provider / model","Cases","Valid labels","Correct","Invalid"),"pair":"Separate 24-case repeat: Qwen and SmolLM2 agreed in 19 cases; both were correct in 8 and both wrong in 13, including 11 identical wrong labels. Qwen alone was correct in 3. This is a separate repeat, not the run above.","rnote":"Only approved official synthetic runs are archived. New results can be added through reviewed release exports; visitor tests and personal or blind research data are never automatically published. Invalid labels count as incorrect; unavailable or failed API requests are not assigned accuracy. Historical counts are preserved under the original convention. Constant-label predictions can explain agreement, so these counts do not establish shared reasoning. The new-run V2 diagnostics use valid-only agreement.",
 "detail":"Verified six-case provider records (public synthetic set)","dcols":("Provider","Case","Reference","Prediction","Correct"),"yes":"Yes","no":"No","source":"Public source and protocol","fund":"Support the research","csv":"Download archived CSV","json":"Download archived JSON"},
 "tr": {"about":"Proje hakkında","results":"Araştırma sonuçları","back":"Laboratuvara dön","title":"İnsan ve Yapay Zekâ Arasında Dinamik Karar Yetkisi Modeli",
 "questions":("Araştırma sorusu","Bu projeyi neden yapıyoruz?","Laboratuvar nasıl çalışıyor?","Araştırma fazları","Beklenen çıktılar ve katkı","Kapsam ve sorumlu araştırma"),
 "body":("Bir yapay zekâ sistemi ne zaman karar vermeli, kararı insana devretmeli veya insan kararının yeniden incelenmesini istemeli? Güven düzeyi karar yetkisi değildir. İki sistem aynı fikirde olup aynı hatayı yapabilir; karar için bağımsız kanıt, belirsizlik ve uygun yetki eşiği gerekir.",
 "Projenin amacı, ortak karar yetkisini ölçülebilir bir çerçeveye oturtmaktır. Doğruluk olasılığını eylem yetkisinden ayırır; eksik kanıtı, hata ve bekleme maliyetlerini, geri alınabilirliği, insan ve yapay zekâ inceleyicilerinin kapasitesini hesaba katar. Hiçbir tarafı yanılmaz kabul etmeyiz.",
 "Bibliyografik Doğrulama Laboratuvarı, kurgusal kitap katalog bilgileri kullanır. Modeller aday ve kanıt çiftlerini MATCH (eşleşme), REVIEW (inceleme) veya CONFLICT (çelişki) olarak sınıflandırır. Bağımsız, belirlenimci referansla hataları, gözden kaçan çelişkileri, gereksiz uyarıları ve model uzlaşısını ölçeriz. Küçük demo yöntemi gösterir; karar yetkisi modelinin çalıştığını kanıtlamaz.",
 "Faz 1 (Ocak–Şubat 2027 planı): daha geniş, bağımsız etiketlenmiş sentetik veri setinde yalnızca yapay zekâ modelleriyle, tekrarlı ve sürümleri sabitlenmiş testler. Sonraki faz (Haziran–Temmuz 2027 planı, fon ve uygun bağımsız etik inceleme şartıyla): gönüllü katılımcılar, bilgilendirilmiş onam ve veri korumasıyla insan–AI çalışması. Bağımsız uzlaşı, ortak hata ve düzeltmeyi ölçüp ardından karar yetkisi kurallarını önermeyi hedefliyoruz.",
 "Yeniden üretilebilir protokoller, kaynak kod, paylaşılabilir sentetik veri setleri ve olumsuz bulgular dahil toplu sonuçlar yayımlamayı, bağımsız değerlendirmeye sunulacak akademik makale hazırlamayı planlıyoruz. Yayın ve fon garantisi yoktur. Beklenen katkı, bağımsız kontrol ve insan incelemesinin ne zaman gerekli olabileceğini anlamaktır; model üstünlüğü iddiası değildir.",
 "Bağımsız araştırmacı: Çağdaş İNAL. Demo eğitim amaçlıdır, kurgusal metadata ile sınırlıdır; insan katılımcı verisi toplamaz ve gerçek dünya güvenliği ya da karar otomasyonu iddiası taşımaz. İnsanlı çalışma ancak uygun onaylar ve korumalar sağlandıktan sonra başlar."),
 "rtitle":"Arşivlenmiş araştırma sonuçları","rintro":"Daha önce doğrulanmış sentetik ön testler bu sürümde saklanmaktadır. Görüntülemek model çalıştırmaz veya kredi harcamaz. Bu küçük uygulanabilirlik gözlemleri bir sıralama veya genelleme kanıtı değildir.",
 "rcols":("Tarih","Sağlayıcı / model","Vaka","Geçerli etiket","Doğru","Geçersiz"),"pair":"Ayrı 24 vakalık tekrar: Qwen ve SmolLM2 19 vakada aynı etiketi verdi; 8 vakada ikisi de doğru, 13 vakada ikisi de yanlış (11 aynı yanlış etiket). 3 vakada yalnızca Qwen doğruydu. Bu ayrı bir testtir.","rnote":"Yalnızca onaylı resmî sentetik testler arşivlenir. Yeni sonuçlar incelenen sürüm dışa aktarımlarıyla eklenebilir; ziyaretçi testleri, kişisel ve kör araştırma verileri asla otomatik yayımlanmaz. Geçersiz etiketler yanlış sayılır; erişilemeyen veya başarısız API çağrılarına doğruluk puanı atanmaz. Tarihsel sayılar eski ölçüm yöntemiyle korunur. Tek bir etiketi sürekli seçmek uzlaşıyı açıklayabilir; bu sayılar ortak muhakemeyi kanıtlamaz. Yeni V2 testlerinde yalnız geçerli etiket uzlaşısı ölçülür.",
 "detail":"Doğrulanmış altı vakalık sağlayıcı kayıtları (kamuya açık sentetik set)","dcols":("Sağlayıcı","Vaka","Referans","Tahmin","Doğru"),"yes":"Evet","no":"Hayır","source":"Kamuya açık kaynak ve protokol","fund":"Araştırmaya destek ver","csv":"Arşiv CSV indir","json":"Arşiv JSON indir"},
 "ko": {"about":"프로젝트 소개","results":"연구 결과","back":"실험실로 돌아가기","title":"인간과 인공지능 사이의 동적 의사결정 권한",
 "questions":("연구 질문","연구의 필요성","실험실의 작동 방식","연구 단계","예상 성과와 기여","연구 범위와 책임"),
 "body":("AI는 언제 결정을 내리고, 인간에게 결정을 넘기거나, 인간의 판단을 재검토하도록 요청해야 할까요? 확신은 권한과 같지 않습니다. 두 시스템이 일치하더라도 둘 다 틀릴 수 있어 독립적 증거와 불확실성, 적절한 권한 기준이 필요합니다.",
 "이 연구는 공동 의사결정 권한을 측정 가능한 체계로 만들고자 합니다. 정답 가능성과 행동 권한을 구분하고, 불완전한 증거, 오류 및 대기 비용, 가역성, 인간과 AI 검토자의 역량을 고려합니다. 어느 쪽도 항상 옳다고 가정하지 않습니다.",
 "공개 서지 검증 실험실은 가상 도서 목록 메타데이터를 사용합니다. 모델은 후보와 증거 쌍을 MATCH(일치), REVIEW(검토), CONFLICT(충돌)로 분류합니다. 독립적으로 정의된 결정론적 기준으로 오류, 누락된 충돌, 불필요한 경고와 일치를 측정합니다. 이 작은 시연은 방법을 보여줄 뿐 권한 체계의 유효성을 증명하지 않습니다.",
 "1단계(2027년 1~2월 예정): 독립적으로 라벨링한 더 큰 합성 데이터셋에서 모델만을 반복 시험하며 버전을 고정합니다. 이후 단계(2027년 6~7월 예정, 자금과 적절한 독립 윤리 심사 조건): 자발적 참여, 설명에 근거한 동의, 데이터 보호를 통한 인간–AI 연구를 진행합니다. 독립적 일치, 공동 오류와 수정 결과를 비교한 뒤 권한 규칙을 제안할 계획입니다.",
 "재현 가능한 프로토콜, 소스 코드, 공유 가능한 합성 데이터셋, 부정적 결과를 포함한 집계 결과를 공개하고 독립 심사를 위한 학술 논문을 작성할 계획입니다. 출판과 지원은 보장되지 않습니다. 독립적 검증이나 인간의 검토가 필요한 시점을 이해하는 것이 목표이며 모델 우월성을 주장하지 않습니다.",
 "독립 연구자 Çağdaş İNAL. 시연은 교육 목적의 가상 메타데이터로 제한되며 인간 연구 데이터를 수집하지 않고 실제 안전성이나 의사결정 자동화를 주장하지 않습니다. 참여자 연구는 적절한 승인과 보호 조치가 마련된 뒤에만 시작됩니다."),
 "rtitle":"보관된 연구 결과","rintro":"이전에 검증한 합성 예비 시험 결과입니다. 열람 시 모델을 호출하거나 크레딧을 사용하지 않습니다. 소규모 타당성 관찰이며 순위나 일반화의 근거가 아닙니다.",
 "rcols":("날짜","제공자 / 모델","사례","유효 라벨","정답","무효"),"pair":"별도의 24개 사례 반복 시험: Qwen과 SmolLM2는 19개에서 일치했고, 둘 다 정답 8개, 둘 다 오답 13개(같은 오답 11개), Qwen만 정답 3개였습니다. 위 시험과는 별개입니다.","rnote":"승인된 공식 합성 시험만 보관합니다. 새 결과는 검토된 릴리스 내보내기를 통해 추가하며 방문자 시험, 개인정보, 비공개 블라인드 연구 데이터는 자동 공개되지 않습니다. 무효 라벨은 오답이며 사용할 수 없거나 실패한 API 호출에는 정확도를 부여하지 않습니다. 과거 수치는 기존 방식으로 보존됩니다. 한 라벨만 반복하는 예측도 일치를 설명할 수 있으므로 이 수치가 공동 추론을 입증하지는 않습니다. 새 V2 실행은 유효 라벨 간 일치만 측정합니다.",
 "detail":"검증된 제공자 6개 사례 기록(공개 합성 세트)","dcols":("제공자","사례","기준","예측","정답"),"yes":"예","no":"아니요","source":"공개 소스 및 프로토콜","fund":"연구 지원하기","csv":"보관 CSV 다운로드","json":"보관 JSON 다운로드"},
 "fr": {"about":"À propos du projet","results":"Résultats de recherche","back":"Retour au laboratoire","title":"Autorité décisionnelle dynamique entre l’humain et l’intelligence artificielle",
 "questions":("Question de recherche","Pourquoi ce projet ?","Fonctionnement du laboratoire","Phases de recherche","Résultats attendus et contribution","Périmètre et recherche responsable"),
 "body":("Quand un système d’IA doit-il décider, déléguer la décision à une personne ou signaler une décision humaine à réexaminer ? La confiance n’est pas l’autorité. Deux systèmes peuvent être d’accord et se tromper : des preuves indépendantes, l’incertitude et un seuil d’autorité approprié sont essentiels.",
 "Le projet vise un cadre mesurable d’autorité décisionnelle partagée. Il distingue la probabilité d’avoir raison du droit d’agir, en tenant compte des preuves incomplètes, des coûts d’erreur et d’attente, de la réversibilité et des capacités des évaluateurs humains et de l’IA. Aucun n’est présumé infaillible.",
 "Le laboratoire public de vérification bibliographique utilise des métadonnées fictives. Les modèles classent les paires candidat/preuve en MATCH (concordance), REVIEW (réexamen) ou CONFLICT (conflit). Une référence déterministe indépendante mesure les erreurs, conflits manqués, alertes inutiles et accords. La démonstration illustre la méthode sans valider le cadre complet.",
 "Phase 1 (prévue janvier–février 2027) : évaluation des seuls modèles sur un ensemble synthétique plus large et étiqueté indépendamment, avec essais répétés et versions figées. Phase ultérieure (prévue juin–juillet 2027, sous réserve de financement et d’une évaluation éthique indépendante appropriée) : étude humain–IA avec participation volontaire, consentement éclairé et données protégées. Nous comparerons accords indépendants, erreurs conjointes et corrections avant de proposer des règles d’autorité.",
 "Nous prévoyons de diffuser les protocoles reproductibles, le code source, les données synthétiques partageables et les résultats agrégés, y compris négatifs, puis de préparer un article académique pour évaluation indépendante. Publication et financement ne sont pas garantis. La contribution recherchée est de comprendre quand une vérification indépendante ou humaine s’impose, sans prétendre à la supériorité d’un modèle.",
 "Recherche indépendante : Çağdaş İNAL. Cette démonstration éducative se limite aux métadonnées fictives ; elle ne collecte pas de données de participants et ne garantit ni sécurité réelle ni automatisation décisionnelle. Toute étude avec des participants commencera uniquement après les autorisations et protections nécessaires."),
 "rtitle":"Résultats de recherche archivés","rintro":"Essais synthétiques préliminaires vérifiés, conservés dans cette version. Les consulter ne déclenche aucune inférence ni consommation de crédits. Ces observations de faisabilité ne constituent ni classement ni preuve de généralisation.",
 "rcols":("Date","Fournisseur / modèle","Cas","Étiquettes valides","Correctes","Invalides"),"pair":"Répétition distincte sur 24 cas : Qwen et SmolLM2 se sont accordés sur 19 cas ; tous deux corrects sur 8, tous deux incorrects sur 13 (dont 11 erreurs identiques), Qwen seul correct sur 3. Il s’agit d’un autre essai.","rnote":"Seuls les essais synthétiques officiels approuvés sont archivés. De nouveaux résultats peuvent être ajoutés après contrôle des exports de version ; aucun essai visiteur, aucune donnée personnelle ou étude en aveugle n’est publié automatiquement. Une étiquette invalide est incorrecte ; aucun score n’est attribué aux appels API indisponibles ou échoués. Les chiffres historiques restent ceux du protocole précédent. Une prédiction constante peut expliquer l’accord ; ces chiffres ne démontrent pas un raisonnement partagé. Les nouveaux diagnostics V2 ne comptent que les accords valides.",
 "detail":"Relevés vérifiés de six cas par fournisseur (ensemble synthétique public)","dcols":("Fournisseur","Cas","Référence","Prédiction","Correcte"),"yes":"Oui","no":"Non","source":"Code et protocole publics","fund":"Soutenir la recherche","csv":"Télécharger le CSV","json":"Télécharger le JSON"},
 "zh": {"about":"关于项目","results":"研究结果","back":"返回实验室","title":"人类与人工智能之间的动态决策权限",
 "questions":("研究问题","为什么开展此项目？","实验室如何运行","研究阶段","预期成果与贡献","范围与负责任研究"),
 "body":("人工智能何时应作出决策、将决策交由人类，或提示复核人类的判断？置信度不等于权限。两个系统可能意见一致却同时出错，因此需要独立证据、考虑不确定性并设定适当的权限阈值。",
 "本项目旨在建立可测量的共享决策权限框架。它将正确的概率与行动权限分开，考虑证据不完整、错误与等待成本、可逆性以及人类和人工智能审核者的能力，且不假定任何一方绝对正确。",
 "公开的书目验证实验室使用虚构图书目录元数据，模型将候选与证据对分类为 MATCH（一致）、REVIEW（复核）、CONFLICT（冲突）。以独立定义的确定性参考标准测量错误、遗漏冲突、不必要的预警及一致性。这个小型演示仅展示方法，并不证明完整权限框架有效。",
 "第一阶段（计划2027年1月至2月）：在更大且独立标注的合成数据集上进行仅限模型的评估，重复试验并固定版本。后续阶段（计划2027年6月至7月，取决于资金及适当的独立伦理审查）：在自愿参与、知情同意及数据保护条件下开展人机研究。我们计划先比较独立一致性、共同错误与纠正，再提出决策权限规则。",
 "我们计划公开可复现的协议、源代码、适合共享的合成数据集以及包含负面发现的汇总结果，并准备提交独立评审的学术论文。发表及资金均不保证。预期贡献是理解何时需要独立核验或人工复核，而非宣称某个模型更优。",
 "独立研究者 Çağdaş İNAL。本演示用于教育且仅限虚构元数据，不收集人类受试者研究数据，不主张现实安全性或决策自动化。参与者研究仅在具备适当审批和保护措施后开始。"),
 "rtitle":"已归档研究结果","rintro":"本版本保存了此前已验证的合成初步测试。浏览不执行模型或消耗额度。这些是小规模可行性观察，并非排名或普遍性证据。",
 "rcols":("日期","提供商 / 模型","案例","有效标签","正确","无效"),"pair":"独立的24案例重复测试：Qwen 与 SmolLM2 在19例给出相同标签；两者均正确8例、均错误13例（其中11例相同错误标签），仅Qwen正确3例。该测试与上表不同。","rnote":"仅归档经批准的正式合成测试。新结果可通过审核后的版本导出添加；访客测试、个人信息或盲测研究数据绝不会自动公开。无效标签视为错误；不可用或失败的 API 请求不计算准确率。 历史计数保留旧版口径。恒定标签预测也可解释一致，因此这些计数不能证明共同推理。新运行 V2 诊断仅统计有效标签之间的一致。",
 "detail":"经验证的提供商六案例记录（公开合成集）","dcols":("提供商","案例","参考","预测","正确"),"yes":"是","no":"否","source":"公开代码及协议","fund":"支持研究","csv":"下载归档 CSV","json":"下载归档 JSON"}
}
# Fixed release archive. Local aggregate evidence: public README observed run.
ARCHIVED_RUNS = [
 ("2026-12-26","Hugging Face local","Qwen/Qwen2.5-1.5B-Instruct",24,None,11,None),
 ("2026-12-26","Hugging Face local","HuggingFaceTB/SmolLM2-1.7B-Instruct",24,None,8,None),
 ("2026-12-26","Hugging Face local","TinyLlama/TinyLlama-1.1B-Chat-v1.0",24,0,0,24),
 ("2026-12-26","Cloudflare Workers AI","@cf/ibm-granite/granite-4.0-h-micro",6,6,3,0),
 ("2026-12-26","NVIDIA NIM","nvidia/nemotron-3.5-lightning-30b-a3b",6,0,0,6)
]
ARCHIVED_CASES = [
 ("Cloudflare Workers AI","D01","MATCH","MATCH",True),("Cloudflare Workers AI","D02","REVIEW","MATCH",False),
 ("Cloudflare Workers AI","D03","CONFLICT","MATCH",False),("Cloudflare Workers AI","D04","MATCH","MATCH",True),
 ("Cloudflare Workers AI","D05","REVIEW","CONFLICT",False),("Cloudflare Workers AI","D06","CONFLICT","CONFLICT",True),
 ("NVIDIA NIM","D01","MATCH","INVALID",False),("NVIDIA NIM","D02","REVIEW","INVALID",False),
 ("NVIDIA NIM","D03","CONFLICT","INVALID",False),("NVIDIA NIM","D04","MATCH","INVALID",False),
 ("NVIDIA NIM","D05","REVIEW","INVALID",False),("NVIDIA NIM","D06","CONFLICT","INVALID",False)
]
ARCHIVED_REPEAT = {"date":"2026-12-26","case_count":24,"models":["Qwen/Qwen2.5-1.5B-Instruct","HuggingFaceTB/SmolLM2-1.7B-Instruct"],"agreement":19,"both_correct":8,"both_wrong":13,"identical_wrong":11,"qwen_only_correct":3}
DATASET_COPY = {
 "en":("Cases & datasets","Local dataset manager","Import CSV or Excel (.xlsx), add your own fictional cases, or load 150 sample cases. Up to 150 distinct records are held in this browser session; download to retain them. Raw files stay in your browser; validated records are sent only when you explicitly save them to your account. Do not use personal or confidential information. No model calls or credits are used here.","Import CSV / Excel","Load 150 sample cases","Download blank CSV template","Download cases CSV","Download reference labels separately","Add manual case","Case ID","Candidate title","Candidate year","Candidate pages","Evidence title","Evidence year","Evidence pages","Reference","Remove","Clear all","Records","Selected case","Copy selected case","To test a selected case, open the existing fictional-record tab and paste the copied fields manually. Model runs remain subject to normal authentication, per-user and provider quotas; no batch runs are automatic. Reference labels are kept separate from prompts.","File or record rejected","Use an empty manager before loading samples.","Dataset updated","Case copied","Only the first worksheet is imported; headers must match the template. Blank cells or a dash indicate missing evidence. Formula cells and duplicate IDs or record pairs are rejected.","Missing or invalid field"),
 "tr":("Vaka ve veri setleri","Yerel veri seti yöneticisi","CSV veya Excel (.xlsx) içe aktarın, kendi kurmaca vakalarınızı ekleyin veya 150 örnek vaka yükleyin. En fazla 150 farklı kayıt bu tarayıcı oturumunda tutulur; kalıcı saklamak için indirin. Ham dosyalar tarayıcınızdan çıkmaz; doğrulanmış kayıtlar yalnızca hesabınıza kaydetmeyi seçtiğinizde gönderilir. Kişisel veya gizli bilgi kullanmayın. Bu bölüm model çalıştırmaz ve kredi harcamaz.","CSV / Excel içe aktar","150 örnek vaka yükle","Boş CSV şablonunu indir","Vakaları CSV indir","Referans etiketlerini ayrı indir","Manuel vaka ekle","Vaka kimliği","Aday başlık","Aday yıl","Aday sayfa","Kanıt başlık","Kanıt yıl","Kanıt sayfa","Referans","Sil","Tümünü temizle","Kayıt","Seçili vaka","Seçili vakayı kopyala","Seçili vakayı test etmek için mevcut kurmaca kayıt sekmesine dönün ve kopyalanan alanları elle girin. Model çalıştırmaları normal yetkilendirme, kişisel ve sağlayıcı kotalarına tabidir; otomatik toplu test yapılmaz. Referans etiketleri istemlerden ayrı tutulur.","Dosya veya kayıt reddedildi","Örnekleri yüklemeden önce yöneticiyi boşaltın.","Veri seti güncellendi","Vaka kopyalandı","Yalnızca ilk Excel çalışma sayfası alınır; başlıklar şablonla aynı olmalıdır. Boş hücreler veya kısa çizgi eksik bilgi demektir. Formüller, tekrarlanan kimlik veya kayıt çiftleri reddedilir.","Eksik veya geçersiz alan"),
 "ko":("사례 및 데이터셋","로컬 데이터셋 관리자","CSV 또는 Excel(.xlsx)을 가져오거나 가상 사례를 추가하거나 150개 예시를 불러오세요. 최대 150개 고유 기록을 이 브라우저 세션에 보관하며, 보존하려면 다운로드하세요. 원본 파일은 브라우저에만 남으며, 검증된 기록은 계정에 저장을 선택할 때만 전송됩니다. 개인정보나 기밀 정보를 사용하지 마세요. 모델 호출이나 크레딧 소비가 없습니다.","CSV / Excel 가져오기","예시 150개 불러오기","빈 CSV 양식 다운로드","사례 CSV 다운로드","참조 라벨 별도 다운로드","수동 사례 추가","사례 ID","후보 제목","후보 연도","후보 페이지 수","증거 제목","증거 연도","증거 페이지 수","참조","삭제","모두 지우기","기록","선택한 사례","선택한 사례 복사","선택 사례를 시험하려면 기존 가상 기록 탭에서 복사한 항목을 직접 입력하세요. 모델 실행에는 기존 인증, 사용자 및 제공자 할당량이 적용되며 자동 일괄 실행은 없습니다. 참조 라벨은 프롬프트와 분리됩니다.","파일 또는 기록 거부","예시를 불러오기 전에 관리자를 비우세요.","데이터셋 업데이트 완료","사례 복사 완료","첫 번째 워크시트만 가져옵니다. 헤더는 양식과 일치해야 합니다. 빈 셀 또는 하이픈은 누락을 의미합니다. 수식, 중복 ID 및 기록 쌍은 거부됩니다.","누락 또는 잘못된 항목"),
 "fr":("Cas et jeux de données","Gestionnaire local de données","Importez un CSV ou un fichier Excel (.xlsx), ajoutez des cas fictifs, ou chargez 150 exemples. Jusqu’à 150 notices distinctes sont conservées dans cette session ; téléchargez-les pour les garder. Les fichiers bruts restent dans votre navigateur ; les notices validées ne sont envoyées que si vous choisissez de les enregistrer dans votre compte. Aucune donnée personnelle ou confidentielle. Aucun appel de modèle ni crédit consommé.","Importer CSV / Excel","Charger 150 exemples","Télécharger le modèle CSV vierge","Télécharger les cas CSV","Télécharger les références séparément","Ajouter un cas","ID du cas","Titre candidat","Année candidat","Pages candidat","Titre preuve","Année preuve","Pages preuve","Référence","Supprimer","Tout effacer","Notices","Cas sélectionné","Copier le cas sélectionné","Pour tester un cas, revenez à l’onglet de notice fictive et saisissez les champs copiés. Les exécutions respectent l’authentification et les quotas utilisateur et fournisseur ; aucun lot automatique. Les références sont séparées des requêtes.","Fichier ou notice rejeté","Videz le gestionnaire avant de charger les exemples.","Jeu de données actualisé","Cas copié","Seule la première feuille est importée ; les en-têtes doivent correspondre au modèle. Une cellule vide ou un tiret signifie une absence. Formules, identifiants ou paires dupliqués sont rejetés.","Champ absent ou invalide"),
 "zh":("案例与数据集","本地数据集管理器","导入 CSV 或 Excel（.xlsx）、添加虚构案例，或加载150个示例。本浏览器会话最多保留150条不同记录；请下载以长期保存。原始文件不离开浏览器；仅在您明确保存到账户时才发送经验证的记录。请勿输入个人或机密信息。本页面不调用模型或消耗额度。","导入 CSV / Excel","加载150个示例","下载空白 CSV 模板","下载案例 CSV","单独下载参考标签","手动添加案例","案例编号","候选标题","候选年份","候选页数","证据标题","证据年份","证据页数","参考","删除","全部清除","记录","已选案例","复制选定案例","测试选定案例时，请返回现有虚构记录标签并手动输入已复制字段。模型执行仍受现有认证、个人及提供商额度限制，不会自动批量运行。参考标签与提示词分离。","文件或记录被拒绝","加载示例前请清空管理器。","数据集已更新","案例已复制","只导入第一个工作表；表头必须与模板一致。空单元格或短横线表示缺失。公式、重复编号或记录对会被拒绝。","缺失或无效字段")
}
DATASET_STORAGE_COPY={'en': ('Save private dataset', 'Load my dataset', 'Delete saved dataset', 'I confirm these are only fictional catalogue records and contain no personal or confidential data. Saving replaces my previous saved dataset.', 'Confirm fictional-only data before saving.', 'Load will replace local unsaved records. Continue?', 'Delete the saved dataset from your account?', 'Working…', 'Private dataset saved.', 'Private dataset loaded.', 'Saved dataset deleted.', 'Unable to access saved data. Sign in again or retry.'), 'tr': ('Özel veri setini kaydet', 'Veri setimi yükle', 'Kayıtlı veri setini sil', 'Yalnızca kurgusal katalog kayıtları kullanıldığını, kişisel/gizli veri bulunmadığını onaylıyorum. Kaydetmek önceki kayıtlı veri setimin yerine geçer.', 'Kaydetmeden önce yalnızca kurgusal veriyi onaylayın.', 'Yükleme kaydedilmemiş yerel kayıtların yerini alacaktır. Devam edilsin mi?', 'Hesabınızdaki kayıtlı veri seti silinsin mi?', 'İşleniyor…', 'Özel veri seti kaydedildi.', 'Özel veri seti yüklendi.', 'Kayıtlı veri seti silindi.', 'Kayıtlı veriye erişilemedi. Tekrar giriş yapın veya yeniden deneyin.'), 'ko': ('비공개 데이터셋 저장', '내 데이터셋 불러오기', '저장 데이터셋 삭제', '가상 목록 기록만 사용하며 개인·기밀 정보가 없음을 확인합니다. 저장하면 기존 저장 데이터셋을 대체합니다.', '저장 전에 가상 데이터임을 확인하세요.', '불러오면 저장하지 않은 로컬 기록을 대체합니다. 계속할까요?', '계정의 저장 데이터셋을 삭제할까요?', '처리 중…', '비공개 데이터셋 저장 완료.', '비공개 데이터셋 불러오기 완료.', '저장 데이터셋 삭제 완료.', '저장 데이터에 접근하지 못했습니다. 다시 로그인하거나 재시도하세요.'), 'fr': ('Enregistrer le jeu privé', 'Charger mon jeu de données', 'Supprimer le jeu enregistré', 'Je confirme que ces notices sont fictives et ne contiennent aucune donnée personnelle ou confidentielle. L’enregistrement remplace mon jeu précédent.', 'Confirmez le caractère fictif avant l’enregistrement.', 'Le chargement remplacera les données locales non enregistrées. Continuer ?', 'Supprimer le jeu enregistré de votre compte ?', 'Traitement…', 'Jeu privé enregistré.', 'Jeu privé chargé.', 'Jeu enregistré supprimé.', 'Accès aux données impossible. Reconnectez-vous ou réessayez.'), 'zh': ('保存私人数据集', '加载我的数据集', '删除已保存数据集', '我确认仅包含虚构目录记录，无个人或机密信息。保存会替换之前的数据集。', '保存前请确认数据为虚构。', '加载会替换本地未保存的记录。继续吗？', '删除账户内已保存的数据集？', '处理中…', '私人数据集已保存。', '私人数据集已加载。', '已保存数据集已删除。', '无法访问已保存数据。请重新登录或重试。')}
DATASET_FIELDS=("id","candidate_title","candidate_year","candidate_pages","evidence_title","evidence_year","evidence_pages")
def dataset_manager_html(lang,member_key):
    from html import escape
    c=DATASET_COPY.get(lang,DATASET_COPY["en"])
    e=lambda x:escape(str(x),quote=True)
    sc=DATASET_STORAGE_COPY.get(lang,DATASET_STORAGE_COPY["en"])
    attrs=" ".join('data-'+k+'="'+e(c[i])+'"' for k,i in (("error",23),("empty",24),("updated",25),("copied",26),("remove",17),("reference",16),("records",19),("invalid",28)))
    attrs+=' '+" ".join('data-'+k+'="'+e(sc[i])+'"' for k,i in (("synthetic-required",4),("confirm-load",5),("confirm-delete",6),("waiting",7),("saved",8),("loaded",9),("deleted",10),("storage-error",11)))
    fields=''.join('<label>'+e(c[i+9])+'<input type="text" name="'+k+'" maxlength="'+("50" if i==0 else "200" if i in (1,4) else "12")+'" placeholder="'+e(k)+'"></label>' for i,k in enumerate(DATASET_FIELDS))
    actions='<div class="bvl-project-links"><label class="bvl-dataset-upload">'+e(c[3])+'<input type="file" accept=".csv,.xlsx" data-ds-file></label>'+''.join('<button type="button" data-ds-action="'+act+'">'+e(c[i])+'</button>' for act,i in (("samples",4),("template",5),("export",6),("references",7),("clear",18)))+'</div>'
    storage='<div class="bvl-dataset-storage"><label><input type="checkbox" data-ds-synthetic> '+e(sc[3])+'</label><div class="bvl-project-links">'+''.join('<button type="button" data-ds-action="'+a+'">'+e(sc[i])+'</button>' for a,i in (("persist-save",0),("persist-load",1),("persist-delete",2)))+'</div></div>'
    return '<div class="bvl-dataset" data-member-view="'+e(member_key)+'" '+attrs+'><p>'+e(c[2])+'</p><p>'+e(c[27])+'</p>'+actions+storage+'<fieldset><legend>'+e(c[8])+'</legend><div class="bvl-dataset-form">'+fields+'</div><button type="button" data-ds-action="add">'+e(c[8])+'</button></fieldset><div class="bvl-dataset-status" role="status" aria-live="polite"></div><p data-ds-count></p><div class="bvl-archive-scroll" tabindex="0"><table><thead><tr>'+''.join('<th scope="col">'+e(x)+'</th>' for x in c[9:17])+ '<th scope="col">'+e(c[17])+'</th></tr></thead><tbody data-ds-body></tbody></table></div><label>'+e(c[20])+'<select data-ds-select></select></label><button type="button" data-ds-action="copy">'+e(c[21])+'</button><p>'+e(c[22])+'</p></div>'

def dataset_manager_js():
    return '() => {\n if(document.documentElement.dataset.bvlDatasetManager===\'1\') return [];\n document.documentElement.dataset.bvlDatasetManager=\'1\';\n const headers=[\'id\',\'candidate_title\',\'candidate_year\',\'candidate_pages\',\'evidence_title\',\'evidence_year\',\'evidence_pages\'];\n const foldMap={"\\u00b5": "\\u03bc", "\\u00df": "ss", "\\u0149": "\\u02bcn", "\\u017f": "s", "\\u01f0": "j\\u030c", "\\u0345": "\\u03b9", "\\u0390": "\\u03b9\\u0308\\u0301", "\\u03b0": "\\u03c5\\u0308\\u0301", "\\u03c2": "\\u03c3", "\\u03d0": "\\u03b2", "\\u03d1": "\\u03b8", "\\u03d5": "\\u03c6", "\\u03d6": "\\u03c0", "\\u03f0": "\\u03ba", "\\u03f1": "\\u03c1", "\\u03f5": "\\u03b5", "\\u0587": "\\u0565\\u0582", "\\u13a0": "\\u13a0", "\\u13a1": "\\u13a1", "\\u13a2": "\\u13a2", "\\u13a3": "\\u13a3", "\\u13a4": "\\u13a4", "\\u13a5": "\\u13a5", "\\u13a6": "\\u13a6", "\\u13a7": "\\u13a7", "\\u13a8": "\\u13a8", "\\u13a9": "\\u13a9", "\\u13aa": "\\u13aa", "\\u13ab": "\\u13ab", "\\u13ac": "\\u13ac", "\\u13ad": "\\u13ad", "\\u13ae": "\\u13ae", "\\u13af": "\\u13af", "\\u13b0": "\\u13b0", "\\u13b1": "\\u13b1", "\\u13b2": "\\u13b2", "\\u13b3": "\\u13b3", "\\u13b4": "\\u13b4", "\\u13b5": "\\u13b5", "\\u13b6": "\\u13b6", "\\u13b7": "\\u13b7", "\\u13b8": "\\u13b8", "\\u13b9": "\\u13b9", "\\u13ba": "\\u13ba", "\\u13bb": "\\u13bb", "\\u13bc": "\\u13bc", "\\u13bd": "\\u13bd", "\\u13be": "\\u13be", "\\u13bf": "\\u13bf", "\\u13c0": "\\u13c0", "\\u13c1": "\\u13c1", "\\u13c2": "\\u13c2", "\\u13c3": "\\u13c3", "\\u13c4": "\\u13c4", "\\u13c5": "\\u13c5", "\\u13c6": "\\u13c6", "\\u13c7": "\\u13c7", "\\u13c8": "\\u13c8", "\\u13c9": "\\u13c9", "\\u13ca": "\\u13ca", "\\u13cb": "\\u13cb", "\\u13cc": "\\u13cc", "\\u13cd": "\\u13cd", "\\u13ce": "\\u13ce", "\\u13cf": "\\u13cf", "\\u13d0": "\\u13d0", "\\u13d1": "\\u13d1", "\\u13d2": "\\u13d2", "\\u13d3": "\\u13d3", "\\u13d4": "\\u13d4", "\\u13d5": "\\u13d5", "\\u13d6": "\\u13d6", "\\u13d7": "\\u13d7", "\\u13d8": "\\u13d8", "\\u13d9": "\\u13d9", "\\u13da": "\\u13da", "\\u13db": "\\u13db", "\\u13dc": "\\u13dc", "\\u13dd": "\\u13dd", "\\u13de": "\\u13de", "\\u13df": "\\u13df", "\\u13e0": "\\u13e0", "\\u13e1": "\\u13e1", "\\u13e2": "\\u13e2", "\\u13e3": "\\u13e3", "\\u13e4": "\\u13e4", "\\u13e5": "\\u13e5", "\\u13e6": "\\u13e6", "\\u13e7": "\\u13e7", "\\u13e8": "\\u13e8", "\\u13e9": "\\u13e9", "\\u13ea": "\\u13ea", "\\u13eb": "\\u13eb", "\\u13ec": "\\u13ec", "\\u13ed": "\\u13ed", "\\u13ee": "\\u13ee", "\\u13ef": "\\u13ef", "\\u13f0": "\\u13f0", "\\u13f1": "\\u13f1", "\\u13f2": "\\u13f2", "\\u13f3": "\\u13f3", "\\u13f4": "\\u13f4", "\\u13f5": "\\u13f5", "\\u13f8": "\\u13f0", "\\u13f9": "\\u13f1", "\\u13fa": "\\u13f2", "\\u13fb": "\\u13f3", "\\u13fc": "\\u13f4", "\\u13fd": "\\u13f5", "\\u1c80": "\\u0432", "\\u1c81": "\\u0434", "\\u1c82": "\\u043e", "\\u1c83": "\\u0441", "\\u1c84": "\\u0442", "\\u1c85": "\\u0442", "\\u1c86": "\\u044a", "\\u1c87": "\\u0463", "\\u1c88": "\\ua64b", "\\u1e96": "h\\u0331", "\\u1e97": "t\\u0308", "\\u1e98": "w\\u030a", "\\u1e99": "y\\u030a", "\\u1e9a": "a\\u02be", "\\u1e9b": "\\u1e61", "\\u1e9e": "ss", "\\u1f50": "\\u03c5\\u0313", "\\u1f52": "\\u03c5\\u0313\\u0300", "\\u1f54": "\\u03c5\\u0313\\u0301", "\\u1f56": "\\u03c5\\u0313\\u0342", "\\u1f80": "\\u1f00\\u03b9", "\\u1f81": "\\u1f01\\u03b9", "\\u1f82": "\\u1f02\\u03b9", "\\u1f83": "\\u1f03\\u03b9", "\\u1f84": "\\u1f04\\u03b9", "\\u1f85": "\\u1f05\\u03b9", "\\u1f86": "\\u1f06\\u03b9", "\\u1f87": "\\u1f07\\u03b9", "\\u1f88": "\\u1f00\\u03b9", "\\u1f89": "\\u1f01\\u03b9", "\\u1f8a": "\\u1f02\\u03b9", "\\u1f8b": "\\u1f03\\u03b9", "\\u1f8c": "\\u1f04\\u03b9", "\\u1f8d": "\\u1f05\\u03b9", "\\u1f8e": "\\u1f06\\u03b9", "\\u1f8f": "\\u1f07\\u03b9", "\\u1f90": "\\u1f20\\u03b9", "\\u1f91": "\\u1f21\\u03b9", "\\u1f92": "\\u1f22\\u03b9", "\\u1f93": "\\u1f23\\u03b9", "\\u1f94": "\\u1f24\\u03b9", "\\u1f95": "\\u1f25\\u03b9", "\\u1f96": "\\u1f26\\u03b9", "\\u1f97": "\\u1f27\\u03b9", "\\u1f98": "\\u1f20\\u03b9", "\\u1f99": "\\u1f21\\u03b9", "\\u1f9a": "\\u1f22\\u03b9", "\\u1f9b": "\\u1f23\\u03b9", "\\u1f9c": "\\u1f24\\u03b9", "\\u1f9d": "\\u1f25\\u03b9", "\\u1f9e": "\\u1f26\\u03b9", "\\u1f9f": "\\u1f27\\u03b9", "\\u1fa0": "\\u1f60\\u03b9", "\\u1fa1": "\\u1f61\\u03b9", "\\u1fa2": "\\u1f62\\u03b9", "\\u1fa3": "\\u1f63\\u03b9", "\\u1fa4": "\\u1f64\\u03b9", "\\u1fa5": "\\u1f65\\u03b9", "\\u1fa6": "\\u1f66\\u03b9", "\\u1fa7": "\\u1f67\\u03b9", "\\u1fa8": "\\u1f60\\u03b9", "\\u1fa9": "\\u1f61\\u03b9", "\\u1faa": "\\u1f62\\u03b9", "\\u1fab": "\\u1f63\\u03b9", "\\u1fac": "\\u1f64\\u03b9", "\\u1fad": "\\u1f65\\u03b9", "\\u1fae": "\\u1f66\\u03b9", "\\u1faf": "\\u1f67\\u03b9", "\\u1fb2": "\\u1f70\\u03b9", "\\u1fb3": "\\u03b1\\u03b9", "\\u1fb4": "\\u03ac\\u03b9", "\\u1fb6": "\\u03b1\\u0342", "\\u1fb7": "\\u03b1\\u0342\\u03b9", "\\u1fbc": "\\u03b1\\u03b9", "\\u1fbe": "\\u03b9", "\\u1fc2": "\\u1f74\\u03b9", "\\u1fc3": "\\u03b7\\u03b9", "\\u1fc4": "\\u03ae\\u03b9", "\\u1fc6": "\\u03b7\\u0342", "\\u1fc7": "\\u03b7\\u0342\\u03b9", "\\u1fcc": "\\u03b7\\u03b9", "\\u1fd2": "\\u03b9\\u0308\\u0300", "\\u1fd3": "\\u03b9\\u0308\\u0301", "\\u1fd6": "\\u03b9\\u0342", "\\u1fd7": "\\u03b9\\u0308\\u0342", "\\u1fe2": "\\u03c5\\u0308\\u0300", "\\u1fe3": "\\u03c5\\u0308\\u0301", "\\u1fe4": "\\u03c1\\u0313", "\\u1fe6": "\\u03c5\\u0342", "\\u1fe7": "\\u03c5\\u0308\\u0342", "\\u1ff2": "\\u1f7c\\u03b9", "\\u1ff3": "\\u03c9\\u03b9", "\\u1ff4": "\\u03ce\\u03b9", "\\u1ff6": "\\u03c9\\u0342", "\\u1ff7": "\\u03c9\\u0342\\u03b9", "\\u1ffc": "\\u03c9\\u03b9", "\\uab70": "\\u13a0", "\\uab71": "\\u13a1", "\\uab72": "\\u13a2", "\\uab73": "\\u13a3", "\\uab74": "\\u13a4", "\\uab75": "\\u13a5", "\\uab76": "\\u13a6", "\\uab77": "\\u13a7", "\\uab78": "\\u13a8", "\\uab79": "\\u13a9", "\\uab7a": "\\u13aa", "\\uab7b": "\\u13ab", "\\uab7c": "\\u13ac", "\\uab7d": "\\u13ad", "\\uab7e": "\\u13ae", "\\uab7f": "\\u13af", "\\uab80": "\\u13b0", "\\uab81": "\\u13b1", "\\uab82": "\\u13b2", "\\uab83": "\\u13b3", "\\uab84": "\\u13b4", "\\uab85": "\\u13b5", "\\uab86": "\\u13b6", "\\uab87": "\\u13b7", "\\uab88": "\\u13b8", "\\uab89": "\\u13b9", "\\uab8a": "\\u13ba", "\\uab8b": "\\u13bb", "\\uab8c": "\\u13bc", "\\uab8d": "\\u13bd", "\\uab8e": "\\u13be", "\\uab8f": "\\u13bf", "\\uab90": "\\u13c0", "\\uab91": "\\u13c1", "\\uab92": "\\u13c2", "\\uab93": "\\u13c3", "\\uab94": "\\u13c4", "\\uab95": "\\u13c5", "\\uab96": "\\u13c6", "\\uab97": "\\u13c7", "\\uab98": "\\u13c8", "\\uab99": "\\u13c9", "\\uab9a": "\\u13ca", "\\uab9b": "\\u13cb", "\\uab9c": "\\u13cc", "\\uab9d": "\\u13cd", "\\uab9e": "\\u13ce", "\\uab9f": "\\u13cf", "\\uaba0": "\\u13d0", "\\uaba1": "\\u13d1", "\\uaba2": "\\u13d2", "\\uaba3": "\\u13d3", "\\uaba4": "\\u13d4", "\\uaba5": "\\u13d5", "\\uaba6": "\\u13d6", "\\uaba7": "\\u13d7", "\\uaba8": "\\u13d8", "\\uaba9": "\\u13d9", "\\uabaa": "\\u13da", "\\uabab": "\\u13db", "\\uabac": "\\u13dc", "\\uabad": "\\u13dd", "\\uabae": "\\u13de", "\\uabaf": "\\u13df", "\\uabb0": "\\u13e0", "\\uabb1": "\\u13e1", "\\uabb2": "\\u13e2", "\\uabb3": "\\u13e3", "\\uabb4": "\\u13e4", "\\uabb5": "\\u13e5", "\\uabb6": "\\u13e6", "\\uabb7": "\\u13e7", "\\uabb8": "\\u13e8", "\\uabb9": "\\u13e9", "\\uabba": "\\u13ea", "\\uabbb": "\\u13eb", "\\uabbc": "\\u13ec", "\\uabbd": "\\u13ed", "\\uabbe": "\\u13ee", "\\uabbf": "\\u13ef", "\\ufb00": "ff", "\\ufb01": "fi", "\\ufb02": "fl", "\\ufb03": "ffi", "\\ufb04": "ffl", "\\ufb05": "st", "\\ufb06": "st", "\\ufb13": "\\u0574\\u0576", "\\ufb14": "\\u0574\\u0565", "\\ufb15": "\\u0574\\u056b", "\\ufb16": "\\u057e\\u0576", "\\ufb17": "\\u0574\\u056d"};\n const whitespace=/[\\u0009-\\u000d\\u001c-\\u0020\\u0085\\u00a0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000]+/g;\n const fold=s=>Array.from(s.replace(whitespace,\' \').trim(),ch=>foldMap[ch]??ch.toLowerCase()).join(\'\');\n const label=row=>{const canon=(v,i)=>v===\'-\'?null:(i===1||i===4)?fold(v):BigInt(v).toString();const a=row.slice(1,4).map((v,i)=>canon(v,i+1)),b=row.slice(4).map((v,i)=>canon(v,i+4));return a.some((v,i)=>v!==null&&b[i]!==null&&v!==b[i])?\'CONFLICT\':a.concat(b).includes(null)?\'REVIEW\':\'MATCH\'};\n const pairKey=row=>JSON.stringify(row.slice(1).map((v,i)=>v===\'-\'?null:i%3===0?fold(v):BigInt(v).toString()));\n let records=[],owner=null,selected=\'\',lastView=null;\n const manager=()=>document.querySelector(\'.bvl-dataset[data-member-view]\');\n const reset=()=>{records=[];selected=\'\';owner=null;lastView=null};\n const current=()=>{\n   const m=manager();\n   if(!m){\n     const suspended=document.querySelector(\'[data-member-suspended]\');\n     if(!suspended || suspended.dataset.memberSuspended!==owner)reset();\n     lastView=null;\n     return null;\n   }\n   if(m.dataset.memberView!==owner){reset();owner=m.dataset.memberView;}\n   return m;\n };\n // Clear on explicit logout/expiry/change; keep only in session closure when verification is unavailable.\n // Never render the retained draft until the exact same session is re-authorized.\n new MutationObserver(()=>{const m=current();if(m&&m!==lastView){lastView=m;render(m);}}).observe(document.documentElement,{childList:true,subtree:true});\n const csvSafe=x=>{const v=String(x??\'\');const key=v.normalize(\'NFKC\').replace(/^[\\p{White_Space}\\p{Cc}\\p{Cf}]+/u,\'\');return /^[=+@-]/.test(key)?"\'"+v:v};\n const csvQuote=x=>\'"\'+csvSafe(x).replace(/"/g,\'""\')+\'"\';\n const csv=(head,rows)=>[head,...rows].map(r=>r.map(csvQuote).join(\',\')).join(\'\\r\\n\');\n function download(text,name,kind=\'text/csv;charset=utf-8\'){\n  const url=URL.createObjectURL(new Blob([text],{type:kind}));const a=document.createElement(\'a\');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);\n }\n const status=(m,key,detail=\'\')=>{m.querySelector(\'.bvl-dataset-status\').textContent=(m.dataset[key]??\'\')+(detail?\': \'+detail:\'\')};\n function render(m){\n  if(!m||m!==current())return;\n  m.querySelector(\'[data-ds-count]\').textContent=m.dataset.records+\': \'+records.length+\'/150\';\n  const body=m.querySelector(\'[data-ds-body]\');body.replaceChildren();\n  const select=m.querySelector(\'[data-ds-select]\');select.replaceChildren();\n  records.forEach(row=>{\n   const tr=document.createElement(\'tr\');\n   [...row,label(row)].forEach(v=>{const td=document.createElement(\'td\');td.textContent=v;tr.append(td)});\n   const td=document.createElement(\'td\'),btn=document.createElement(\'button\');btn.type=\'button\';btn.dataset.dsAction=\'remove\';btn.dataset.id=row[0];btn.textContent=m.dataset.remove;td.append(btn);tr.append(td);body.append(tr);\n   const node=document.createElement(\'option\');node.value=row[0];node.textContent=row[0];select.append(node);\n  });\n  if(records.some(r=>r[0]===selected))select.value=selected;else selected=records[0]?.[0]??\'\';\n }\n function normalize(row){\n  if(row.length!==7)throw Error(\'7 columns required\');\n  return row.map((raw,i)=>{\n   let v=String(raw??\'\').trim();\n   if(i===0){if(!/^[A-Za-z0-9][A-Za-z0-9_.-]{0,49}$/.test(v))throw Error(\'id\');return v}\n   if(!v||v===\'-\')return \'-\';\n   if(/^[=+@-]/.test(v)||/[\\u0000-\\u001f\\u007f]/.test(v))throw Error(headers[i]);\n   if(i===1||i===4){if(v.length>200||v.includes(\';\')||/\\bhttps?:\\/\\//i.test(v))throw Error(headers[i]);for(const token of v.split(/\\s+/)){const parts=token.split(\'@\');for(let j=1;j<parts.length;j++){const left=parts[j-1],right=parts[j],dot=right.indexOf(\'.\',1);if(dot!==-1&&/[A-Za-z0-9_]/.test(left)&&/[A-Za-z0-9_]/.test(right.slice(dot+1)))throw Error(headers[i]);}}return v}\n   if(!/^[0-9]{1,12}$/.test(v))throw Error(headers[i]);return v;\n  });\n }\n function addRows(rows,replace=false){\n  if(!Array.isArray(rows)||rows.length===0)throw Error(\'empty\');\n  const checked=rows.map(normalize);const merged=(replace?[]:records).concat(checked);\n  if(merged.length>150)throw Error(\'150 maximum\');\n  const ids=new Set(),pairs=new Set();\n  for(const row of merged){const id=row[0],pair=pairKey(row);if(ids.has(id)||pairs.has(pair))throw Error(\'duplicate: \'+id);ids.add(id);pairs.add(pair)}\n  records=merged;\n }\n function parseCSV(input){\n  const raw=input.replace(/^\\ufeff/,\'\');\n  let rows=[],row=[],field=\'\',quote=false,afterQuote=false;\n  function push(){row.push(field);field=\'\';afterQuote=false;}\n  function newline(){push();if(row.some(x=>x!==\'\'))rows.push(row);row=[];if(rows.length>151)throw Error(\'150 maximum\')}\n  for(let i=0;i<raw.length;i++){\n   const ch=raw[i];\n   if(quote){if(ch===\'"\'){if(raw[i+1]===\'"\'){field+=\'"\';i++}else{quote=false;afterQuote=true}}else field+=ch;continue}\n   if(ch===\'"\'){if(field||afterQuote)throw Error(\'CSV quoting\');quote=true;continue}\n   if(ch===\',\'){push();continue}\n   if(ch===\'\\r\'||ch===\'\\n\'){if(ch===\'\\r\'&&raw[i+1]===\'\\n\')i++;newline();continue}\n   if(afterQuote)throw Error(\'CSV quoting\');field+=ch;\n  }\n  if(quote)throw Error(\'CSV quoting\');if(field||row.length||afterQuote)newline();return rows;\n }\n function validateHeader(rows){\n  if(!rows.length||rows[0].length!==headers.length||!headers.every((h,i)=>String(rows[0][i]).trim()===h))throw Error(headers.join(\',\'));\n  return rows.slice(1);\n }\n // Minimal, bounded Excel Open XML reader. No macros or executable formulas.\n async function parseXlsx(file){\n  const bytes=new Uint8Array(await file.arrayBuffer()),v=new DataView(bytes.buffer);\n  const u16=i=>v.getUint16(i,true),u32=i=>v.getUint32(i,true);\n  let end=-1;for(let i=bytes.length-22;i>=Math.max(0,bytes.length-65557);i--)if(u32(i)===0x06054b50){end=i;break}\n  if(end<0||u16(end+4)||u16(end+6)||u16(end+8)!==u16(end+10))throw Error(\'XLSX archive\');\n  const num=u16(end+10);let off=u32(end+16);if(num>250)throw Error(\'XLSX entries\');\n  const entries=new Map(),dec=new TextDecoder(\'utf-8\',{fatal:true});\n  for(let n=0;n<num;n++){\n   if(off+46>bytes.length||u32(off)!==0x02014b50)throw Error(\'XLSX central directory\');\n   const flags=u16(off+8),method=u16(off+10),size=u32(off+20),out=u32(off+24),nl=u16(off+28),el=u16(off+30),cl=u16(off+32),local=u32(off+42);\n   const name=dec.decode(bytes.slice(off+46,off+46+nl));off+=46+nl+el+cl;\n   if(flags&1||entries.has(name)||name.includes(\'..\')||size>1048576||out>2097152||![0,8].includes(method))throw Error(\'XLSX unsafe archive\');\n   entries.set(name,{method,size,out,local});\n  }\n  async function xml(name,required=true){\n   const e=entries.get(name);if(!e){if(required)throw Error(name);return null}\n   if(e.local+30>bytes.length||u32(e.local)!==0x04034b50)throw Error(\'XLSX local directory\');\n   const start=e.local+30+u16(e.local+26)+u16(e.local+28);\n   if(start+e.size>bytes.length)throw Error(\'XLSX bounds\');\n   let data=bytes.slice(start,start+e.size);\n   if(e.method===8){\n    const reader=new Blob([data]).stream().pipeThrough(new DecompressionStream(\'deflate-raw\')).getReader();\n    const chunks=[];let total=0;\n    while(true){const part=await reader.read();if(part.done)break;total+=part.value.length;if(total>2097152||total>e.out){await reader.cancel();throw Error(\'XLSX inflate limit\')}chunks.push(part.value)}\n    data=new Uint8Array(total);let pos=0;for(const chunk of chunks){data.set(chunk,pos);pos+=chunk.length}\n   }\n   if(data.length!==e.out)throw Error(\'XLSX size\');\n   const text=dec.decode(data);if(/<!DOCTYPE|<!ENTITY/i.test(text))throw Error(\'XLSX XML\');\n   const doc=new DOMParser().parseFromString(text,\'application/xml\');if(doc.querySelector(\'parsererror\'))throw Error(\'XLSX XML\');return doc;\n  }\n  const nodes=(doc,name)=>Array.from(doc.getElementsByTagNameNS(\'*\',name));\n  const workbook=await xml(\'xl/workbook.xml\'),rels=await xml(\'xl/_rels/workbook.xml.rels\');\n  if(entries.has(\'xl/vbaProject.bin\'))throw Error(\'macros\');\n  const sheet=nodes(workbook,\'sheet\')[0];if(!sheet)throw Error(\'empty worksheet\');\n  const rid=sheet.getAttributeNS(\'http://schemas.openxmlformats.org/officeDocument/2006/relationships\',\'id\')??sheet.getAttribute(\'r:id\');\n  const rel=nodes(rels,\'Relationship\').find(r=>r.getAttribute(\'Id\')===rid);\n  const target=rel?.getAttribute(\'Target\');if(!target||rel.getAttribute(\'TargetMode\')===\'External\'||target.includes(\'..\'))throw Error(\'worksheet\');\n  const path=(target.startsWith(\'/\'))?target.slice(1):\'xl/\'+target;\n  if(!/^xl\\/worksheets\\/[A-Za-z0-9_.-]+\\.xml$/.test(path))throw Error(\'worksheet path\');\n  const doc=await xml(path),sst=await xml(\'xl/sharedStrings.xml\',false);\n  const shared=sst?nodes(sst,\'si\').map(si=>nodes(si,\'t\').map(t=>t.textContent??\'\').join(\'\')):[];\n  const out=[];\n  for(const row of nodes(doc,\'row\')){\n   const vals=Array(7).fill(\'\');let present=false;\n   for(const c of nodes(row,\'c\')){\n    const ref=c.getAttribute(\'r\')??\'\',match=/^([A-Z]+)([0-9]+)$/.exec(ref);if(!match)throw Error(\'cell address\');\n    let col=0;for(const ch of match[1])col=col*26+ch.charCodeAt(0)-64;\n    const typ=c.getAttribute(\'t\')??\'n\',value=nodes(c,\'v\')[0]?.textContent??\'\';\n    if(nodes(c,\'f\').length||typ===\'e\'||typ===\'b\'||typ===\'d\')throw Error(\'formula/unsupported cell\');\n    let s=value;if(typ===\'s\'){const idx=Number(value);if(!Number.isInteger(idx)||shared[idx]===undefined)throw Error(\'shared string\');s=shared[idx]}\n    else if(typ===\'inlineStr\')s=nodes(c,\'t\').map(t=>t.textContent??\'\').join(\'\');\n    else if(![\'n\',\'str\'].includes(typ))throw Error(\'cell type\');\n    if(col>7){if(s)throw Error(\'7 columns required\');continue}\n    vals[col-1]=s;present=present||!!s;\n   }\n   if(present){out.push(vals);if(out.length>151)throw Error(\'150 maximum\')}\n  }\n  return out;\n }\n function sendStorage(m,action,payload){\n  const box=document.querySelector(\'#bvl-ds-bridge-in textarea,#bvl-ds-bridge-in input\');\n  const control=document.querySelector(\'#bvl-ds-bridge-trigger button,button#bvl-ds-bridge-trigger\');\n  if(!box||!control){status(m,\'storageError\');return;}\n  const setter=Object.getOwnPropertyDescriptor(box instanceof HTMLTextAreaElement?HTMLTextAreaElement.prototype:HTMLInputElement.prototype,\'value\')?.set;\n  if(!setter){status(m,\'storageError\');return}\n  setter.call(box,JSON.stringify({action,...payload}));box.dispatchEvent(new Event(\'input\',{bubbles:true}));\n  setTimeout(()=>{if(current()===m)control.click()},0);\n  status(m,\'waiting\');\n }\n document.addEventListener(\'bvl-dataset-storage-result\',e=>{\n  const m=current();const data=e.detail;\n  if(!m||!data||data.member_view!==owner)return;\n  if(!data.ok){status(m,\'storageError\');return}\n  try{\n   if(data.action===\'load\'){\n     if(!Array.isArray(data.records))throw Error(\'records\');if(data.records.length)addRows(data.records,true);else records=[];render(m);status(m,\'loaded\');\n   } else if(data.action===\'save\'){status(m,\'saved\');}\n   else if(data.action===\'delete\'){status(m,\'deleted\');}\n  }catch(err){status(m,\'storageError\')}\n });\n document.addEventListener(\'change\',async e=>{\n  const hit=e.target;if(!(hit instanceof Element))return;\n  const m=current();if(!m||!m.contains(hit))return;\n  if(hit.matches(\'[data-ds-select]\')){selected=hit.value;return}\n  if(!hit.matches(\'[data-ds-file]\'))return;\n  const file=hit.files?.[0];if(!file)return;\n  const capturedOwner=owner;\n  try{\n    if(file.size>1048576)throw Error(\'1 MB maximum\');\n    const rows=/\\.xlsx$/i.test(file.name)?await parseXlsx(file):/\\.csv$/i.test(file.name)?parseCSV(await file.text()):null;\n    if(!rows)throw Error(\'CSV / XLSX only\');const active=current();if(!active||owner!==capturedOwner)return;\n    addRows(validateHeader(rows));render(active);status(active,\'updated\');\n  }catch(err){if(current()===m)status(m,\'error\',err.message)}finally{hit.value=\'\'}\n });\n document.addEventListener(\'click\',async e=>{\n  const hit=e.target instanceof Element?e.target.closest(\'[data-ds-action],[data-project-page="dataset"]\'):null;if(!hit)return;\n  const m=current();if(!m)return;\n  if(hit.dataset.projectPage===\'dataset\'){render(m);return}\n  if(!m.contains(hit))return;\n  try {\n   switch(hit.dataset.dsAction){\n    case \'persist-save\':\n      if(!m.querySelector(\'[data-ds-synthetic]\').checked){status(m,\'syntheticRequired\');return}\n      if(!records.length){status(m,\'error\',\'0/150\');return}\n      sendStorage(m,\'save\',{records,synthetic_only:true});return;\n    case \'persist-load\':\n      if(records.length&&!window.confirm(m.dataset.confirmLoad)){return}\n      sendStorage(m,\'load\',{});return;\n    case \'persist-delete\':\n      if(!window.confirm(m.dataset.confirmDelete)){return}\n      sendStorage(m,\'delete\',{});return;\n    case \'template\':download(csv(headers,[]),\'bvl-cases-template.csv\');return;\n    case \'export\':download(csv(headers,records),\'bvl-cases.csv\');return;\n    case \'references\':download(csv([\'id\',\'reference\'],records.map(r=>[r[0],label(r)])),\'bvl-reference-labels.csv\');return;\n    case \'samples\':\n      if(records.length){status(m,\'empty\');return}\n      addRows(Array.from({length:150},(_,i)=>{const id=\'S\'+String(i+1).padStart(3,\'0\'),t=\'Fictional Lantern Catalogue \'+id,y=String(1990+i%35),p=String(60+i*2);return [id,t,y,p,t,i%3===1?\'-\':y,i%3===2?String(61+i*2):p]}));break;\n    case \'add\': {const row=headers.map(k=>m.querySelector(\'input[name="\'+k+\'"]\').value);addRows([row]);headers.forEach(k=>m.querySelector(\'input[name="\'+k+\'"]\').value=\'\');break}\n    case \'remove\':records=records.filter(r=>r[0]!==hit.dataset.id);break;\n    case \'clear\':records=[];selected=\'\';break;\n    case \'copy\':{const row=records.find(r=>r[0]===m.querySelector(\'[data-ds-select]\').value);if(!row)throw Error(\'id\');await navigator.clipboard.writeText(headers.map((key,i)=>key+\': \'+row[i]).join(\'\\n\'));status(m,\'copied\');return;}\n    default:return;\n   }\n   render(m);status(m,\'updated\');\n  } catch(err){status(m,\'error\',err.message)}\n });\n return [];\n}\n'
PROTOCOL_COPY={
"en":("Research protocol","Versioned research protocol","Label policy","Only the title is normalised: trim leading/trailing whitespace, collapse successive whitespace, and case-fold. Do not change punctuation, spelling or word order. Year/pages are integers, compared numerically. A blank or dash denotes missing. If any corresponding non-missing value conflicts, label CONFLICT even if another field is missing. Otherwise any missing required value gives REVIEW; otherwise MATCH.","Independent reference and model prompts","Gold labels are calculated independently using the published deterministic comparator. Model prompts contain candidate and evidence records, not their reference labels. Compare exact model output with the reference. Invalid outputs count as incorrect; API or connectivity failures are logged separately and not scored as zero.","Metrics and reproducibility","Report valid/invalid output counts, accuracy, macro F1, missed conflicts, false conflict flags, missed reviews, confusion matrix and pairwise agreement. Separate both-correct, both-wrong and exclusive correctness; agreement is not truth. Record test date, dataset version/hash, exact model/provider and revision where available, dependency versions, decoding settings, request count and elapsed time. The archival summary records known evidence; unavailable revision or metrics are not guessed. New-run V2 supplementary metrics separate invalid outputs from valid wrong labels, valid-only agreement from invalid coincidences, and all-case versus valid-only accuracy; report label distribution, constant/random baselines, coverage, per-label recall and undefined denominators explicitly. A constant predictor does not establish shared reasoning. Historical smoke-test counts remain legacy. Stated confidence is not collected by the public single-label prompt; structured JSON/confidence and NFC comparison are separate opt-in offline research protocols, not current public model results.","Design and phase gates","Use public synthetic feasibility cases first, then larger independent labelled and held-out sets, repeated trials and version pinning. Model-only phase planned January–February 2027. A later human–AI phase requires a valid independent ethics review, consent, minimisation and pre-specified metrics. No real-person data or generalisation claims in the demo. Plans depend on funding and approvals.","Filter date","Compare models (multiple)","All dates","Clear filters","No archive entries match."),
"tr":("Araştırma protokolü","Sürümlü araştırma protokolü","Etiketleme politikası","Yalnızca başlık normalleştirilir: baştaki ve sondaki boşlukları kaldır, ardışık boşlukları tek boşluğa indir ve büyük/küçük harf ayrımını kaldır (casefold). Noktalama, yazım veya kelime sırasını değiştirme. Yıl ve sayfa değerleri tam sayı olarak karşılaştırılır. Boşluk veya kısa çizgi eksik veri demektir. Herhangi bir karşılıklı eksik olmayan değer çelişiyorsa başka bir alan eksik olsa bile CONFLICT. Çelişki yoksa gerekli alanlardan herhangi biri eksikse REVIEW, aksi hâlde MATCH.","Bağımsız referans ve model istemleri","Doğru etiketler yayımlanan belirlenimci karşılaştırıcı ile bağımsız hesaplanır. Model istemleri aday ve kanıt kayıtlarını içerir, referans etiketlerini içermez. Modelin tam çıktısı referansla karşılaştırılır. Geçersiz çıktılar yanlış sayılır; API ve bağlantı hataları ayrı kaydedilir ve sıfır puanlanmaz.","Ölçümler ve yeniden üretilebilirlik","Geçerli/geçersiz çıktı sayısı, doğruluk, makro F1, kaçırılmış çelişkiler, yanlış çelişki uyarısı, kaçırılan incelemeler, karmaşıklık matrisi ve ikili uzlaşı raporlanır. İkisi doğru, ikisi yanlış, yalnız birinin doğru olması ayrılır; uzlaşı doğruluk değildir. Tarih, veri seti sürümü/hash, sağlayıcı ve tam model/sürüm (mevcutsa), bağımlılık sürümleri, üretim ayarları, çağrı adedi ve süre kaydedilir. Arşiv yalnız bilinen kanıtı gösterir; bilinmeyen sürümler ve metrikler tahmin edilmez. Yeni testlerde V2 ek ölçümler geçersiz çıktıyı geçerli yanlış etiketten, geçerli uzlaşıyı geçersiz eşleşmeden ve tüm vaka doğruluğunu yalnız geçerli çıktı doğruluğundan ayırır. Etiket dağılımı, sabit/rastgele temeller, kapsama, etiket başına geri çağırma ve tanımsız paydalar açıkça gösterilir. Tek etiketli tahmin ortak muhakeme kanıtı değildir. Tarihsel ön test sayıları eski yöntemdedir. Kamuya açık tek etiketli istem güven düzeyi ölçmez; yapılandırılmış JSON/güven ve NFC ayrı çevrimdışı araştırma protokolleridir.","Test tasarımı ve faz geçişleri","Önce açık sentetik uygulanabilirlik vakaları, ardından daha geniş bağımsız etiketli ve ayrı tutulan veri setleri, tekrarlı testler ve sabit model sürümleri. Yalnız AI fazı Ocak–Şubat 2027 planlıdır. Sonraki insan–AI fazı için uygun bağımsız etik inceleme, onam, veri minimizasyonu ve önceden belirlenmiş ölçümler gerekir. Demoda gerçek kişi verisi veya genelleme iddiası yoktur. Planlar fon ve onaylara bağlıdır.","Tarihe göre filtrele","Modelleri karşılaştır (çoklu)","Tüm tarihler","Filtreleri temizle","Arşivde eşleşen kayıt yok."),
"ko":("연구 프로토콜","버전 관리 연구 프로토콜","라벨링 규칙","제목만 정규화합니다. 앞뒤 공백 제거, 연속 공백 축소, 대소문자 접기(casefold). 문장부호, 철자, 단어 순서를 바꾸지 않습니다. 연도·페이지는 정수로 비교합니다. 빈값이나 하이픈은 누락입니다. 누락이 아닌 대응 값이 하나라도 충돌하면 다른 항목이 누락되어도 CONFLICT입니다. 충돌이 없고 필수 값이 누락되면 REVIEW, 그 외는 MATCH입니다.","독립 기준 및 모델 프롬프트","공개 결정론적 비교기로 정답 라벨을 독립 산출합니다. 프롬프트는 후보 및 증거 기록만 포함하고 정답은 포함하지 않습니다. 정확한 모델 출력과 기준을 비교합니다. 무효 출력은 오답이며 API/연결 실패는 별도로 기록하고 0점으로 평가하지 않습니다.","측정과 재현성","유효/무효 출력 수, 정확도, 매크로 F1, 누락된 충돌, 잘못된 충돌 경고, 누락된 검토, 혼동 행렬 및 모델 간 일치를 기록합니다. 둘 다 정답, 둘 다 오답, 한쪽만 정답을 구분합니다. 일치가 진실은 아닙니다. 날짜, 데이터셋 버전/해시, 제공자·모델·리비전(가능한 경우), 의존성 버전, 디코딩 설정, 요청 수와 시간을 기록합니다. 확인되지 않은 값은 추정하지 않습니다. 새 실행의 V2 보조 지표는 무효 출력과 유효 오답, 유효 일치와 무효 일치 및 전체/유효 출력 정확도를 구분합니다. 라벨 분포, 상수/무작위 기준선, 커버리지, 라벨별 재현율 및 분모가 없는 값을 명시합니다. 상수 예측은 공동 추론의 증거가 아닙니다. 과거 예비시험 수치는 기존 방식입니다. 공개 단일 라벨 프롬프트는 신뢰도를 측정하지 않으며, 구조화 JSON/신뢰도 및 NFC 비교는 별도의 선택형 오프라인 연구 프로토콜입니다.","시험 설계와 단계 조건","공개 합성 타당성 사례부터 독립적으로 라벨링된 대규모 및 홀드아웃 세트, 반복 시험, 버전 고정으로 진행합니다. 모델 전용 단계는 2027년 1~2월 예정입니다. 후속 인간–AI 연구는 적절한 독립 윤리 심사와 동의, 데이터 최소화, 사전 정의 측정이 필요합니다. 시연에 실제 개인 데이터나 일반화 주장은 없습니다. 자금과 승인에 따라 달라집니다.","날짜 필터","모델 비교(복수)","모든 날짜","필터 초기화","일치하는 보관 기록 없음."),
"fr":("Protocole de recherche","Protocole de recherche versionné","Règle d’étiquetage","Seul le titre est normalisé : supprimer les espaces de début/fin, réduire les espaces successifs et appliquer le casefold. Ne changer ni ponctuation, ni orthographe, ni ordre des mots. Année et pages sont comparées numériquement comme entiers. Une case vide ou un tiret signale une absence. Tout conflit entre valeurs non manquantes donne CONFLICT, même si un autre champ manque. Sans conflit, toute valeur requise manquante donne REVIEW ; sinon MATCH.","Référence indépendante et requêtes","Les étiquettes de référence sont calculées indépendamment par le comparateur déterministe publié. Les requêtes contiennent les notices candidate et preuve, jamais leurs étiquettes de référence. La sortie exacte est comparée à la référence. Une sortie invalide est incorrecte ; les échecs API ou de connexion sont enregistrés séparément, pas notés zéro.","Mesures et reproductibilité","Rapporter les sorties valides/invalides, l’exactitude, le F1 macro, les conflits manqués, les fausses alertes de conflit, les réexamens manqués, la matrice de confusion et les accords par paire. Distinguer les deux corrects, les deux incorrects et un seul correct. L’accord n’est pas la vérité. Enregistrer date, version/hash du jeu, fournisseur et modèle/révision exacte si disponible, versions des dépendances, décodage, nombre de requêtes et durée. Les données inconnues ne sont pas supposées. Les diagnostics V2 des nouveaux essais distinguent sorties invalides et erreurs valides, accords valides et coïncidences invalides, exactitude totale et conditionnelle. Distribution des étiquettes, références constantes/aléatoires, couverture, rappel par classe et dénominateurs indéfinis sont explicites. Un prédicteur constant ne prouve pas un raisonnement partagé. Les chiffres historiques restent ceux du protocole précédent. La requête publique à étiquette unique ne collecte pas de confiance ; JSON structuré/confiance et comparaison NFC sont des protocoles de recherche hors ligne distincts.","Conception et conditions des phases","Cas synthétiques publics de faisabilité, puis jeux plus larges indépendamment étiquetés et réservés, essais répétés et versions figées. Phase modèles prévue janvier–février 2027. L’étude ultérieure humain–IA exige une évaluation éthique indépendante appropriée, le consentement, la minimisation et des mesures prédéfinies. Aucune donnée personnelle réelle ni affirmation de généralisation dans la démonstration. Les plans dépendent du financement et des autorisations.","Filtrer la date","Comparer les modèles (multiple)","Toutes dates","Effacer les filtres","Aucun résultat correspondant."),
"zh":("研究协议","版本化研究协议","标签规则","仅规范化标题：去除首尾空白、合并连续空白并进行大小写折叠（casefold）。不更改标点、拼写和词序。年份、页数按整数比较。空值或短横线表示缺失。如果任何对应的非缺失字段冲突，即使其他字段缺失，也标记 CONFLICT。否则任何必需值缺失标记 REVIEW；其余为 MATCH。","独立参考与模型提示","使用公开确定性比较器独立计算参考标签。模型提示只含候选与证据记录，不含参考标签。将模型精确输出与参考比较。无效输出计为错误；API 或连接失败单独记录，不按零分计。","指标与可复现性","报告有效/无效输出数量、准确率、宏 F1、遗漏冲突、错误冲突预警、遗漏复核、混淆矩阵与成对一致性。分别记录两者均正确、均错误与仅一方正确；一致性不代表正确。记录日期、数据集版本/哈希、提供商与具体模型/版本（如可获得）、依赖版本、解码设置、请求数量和用时。未知数据不做猜测。 新运行 V2 补充指标区分无效输出和有效错误标签、有效一致与无效巧合、全部案例准确率与仅有效输出准确率，并明确记录标签分布、恒定/随机基线、覆盖率、每类召回率及未定义分母。恒定预测不能证明共同推理。历史可行性测试计数保留旧版方法。公开单标签提示不收集置信度；结构化 JSON/置信度与 NFC 比较属于独立的可选离线研究协议。","实验设计及阶段条件","先进行公开合成可行性案例，再使用更大、独立标注的保留数据集，重复测试并固定模型版本。仅模型阶段计划于2027年1月至2月。后续人机研究需适当的独立伦理审查、知情同意、数据最小化和预先规定的指标。演示不涉及真实个人数据或普遍性主张。计划取决于资金与审批。","日期筛选","比较模型（可多选）","全部日期","清除筛选","无匹配归档记录。")
}


METRIC_GLOSSARY_COPY = {
 "en": ("Metric glossary · v2.0", "Historical 24-case and 6-case smoke tests are descriptive feasibility records, not an independently validated benchmark or model ranking. Their immutable model revisions and missing measurements were not verified; later candidate revision hashes do not identify the historical runs. The reference comparator is deterministic, not independent human adjudication. No new human or AI results are implied.", [
  ("MATCH / REVIEW / CONFLICT", "Agreement under the specified fields; missing required evidence with no conflict; or any non-missing conflicting field. A conflict takes precedence over missing fields."),
  ("Valid, invalid, unscored", "A valid output is an accepted label, not necessarily correct. An invalid completed response is malformed. Unscored quota, transport and incomplete model runs are reported separately, never represented as zero-accuracy runs."),
  ("Coverage and accuracy", "Coverage = valid labels / expected cases. All-expected accuracy = correct / expected cases for the model being scored; valid-only accuracy = correct / valid labels. The V2 browser supplement excludes failed or partial models from its scored table."),
  ("Valid agreement and joint error", "Agreement = identical valid labels / cases where both outputs are valid. Joint error given valid agreement = identical wrong valid labels / identical valid labels. Invalid–invalid coincidence is not agreement."),
  ("Cohen’s kappa", "Chance-adjusted agreement among pairs of valid labels. It can be negative; 1 means perfect agreement; 0 means chance-level agreement. Undefined when the denominator is zero. It is not an accuracy score."),
  ("Baseline and constant predictor", "A baseline is a reference comparison, not another tested model. Constant and seeded random labels are reported; a constant predictor can produce agreement without evidence of shared reasoning."),
  ("Confidence and authority", "Stated confidence is the model’s self-reported certainty; it is not correctness or authority. Current public single-label tests do not collect it. JSON confidence and NFC comparator modes are separate opt-in offline protocols."),
  ("DEFER (proposed policy action)", "A proposed action to withhold a decision or request independent review. It is not a fourth catalogue label: REVIEW means missing required evidence without a known conflict. DEFER is not implemented or evaluated in this prototype."),
  ("Null and scope", "Null indicates an undefined or unavailable measure, not zero. Metrics are descriptive for the specified synthetic cases; no generalisation or human–AI effectiveness claim follows.")]),
 "tr": ("Ölçüm sözlüğü · v2.0", "Geçmiş 24 ve 6 vakalık işlevsel denemeler betimleyici uygulanabilirlik kayıtlarıdır; bağımsız doğrulanmış kıyaslama veya model sıralaması değildir. Değişmez model sürümleri ve eksik ölçümler doğrulanmamıştır; sonraki aday sürüm hash'leri geçmiş koşuları tanımlamaz. Referans karşılaştırıcı belirlenimcidir, bağımsız insan değerlendirmesi değildir. Yeni insan veya AI sonucu iddia edilmez.", [
  ("MATCH / REVIEW / CONFLICT", "Belirtilen alanların kurala göre eşleşmesi; çelişki yokken gerekli kanıtın eksikliği; ya da karşılıklı eksik olmayan herhangi bir alanın çelişkisi. Çelişki eksikliğe önceliklidir."),
  ("Geçerli, geçersiz, puanlanmamış", "Geçerli çıktı kabul edilen etikettir, mutlaka doğru değildir. Tamamlanmış ama biçimi hatalı yanıt geçersizdir. Kota, bağlantı ve tamamlanmamış model koşuları ayrı raporlanır; sıfır doğruluk olarak gösterilmez."),
  ("Kapsama ve doğruluk", "Kapsama = geçerli etiket / beklenen vaka. Puanlanan modelde tüm beklenen vaka doğruluğu = doğru / beklenen vaka; yalnız geçerli doğruluk = doğru / geçerli etiket. Tarayıcıdaki V2 ek ölçümü, başarısız veya kısmi modelleri puan tablosu dışında tutar."),
  ("Geçerli uzlaşı ve ortak hata", "Uzlaşı = aynı geçerli etiket / ikisinin geçerli olduğu vaka. Geçerli uzlaşı koşulunda ortak hata = aynı yanlış geçerli etiket / aynı geçerli etiket. İki geçersiz çıktı uzlaşı sayılmaz."),
  ("Cohen kappa katsayısı", "İki geçerli etiket arasındaki tesadüfe göre düzeltilmiş uzlaşı. Negatif olabilir; 1 tam uzlaşı, 0 tesadüf düzeyinde uzlaşıdır. Payda sıfırsa tanımsızdır. Doğruluk puanı değildir."),
  ("Referans temel ve sabit tahmin", "Temel, karşılaştırma için kullanılan referanstır; test edilmiş başka model değildir. Sabit ve tohumlanmış rastgele etiketler raporlanır. Sabit tahmin, ortak muhakeme kanıtı olmadan uzlaşı yaratabilir."),
  ("Güven ve yetki", "Beyan edilen güven modelin kendi kesinlik ifadesidir; doğruluk veya yetki değildir. Mevcut kamuya açık tek etiketli test bunu toplamaz. JSON güven ve NFC karşılaştırıcı ayrı, isteğe bağlı çevrimdışı protokollerdir."),
  ("DEFER (önerilen politika eylemi)", "Kararı ertelemek veya bağımsız inceleme istemek için önerilen eylemdir. Dördüncü katalog etiketi değildir: REVIEW, bilinen bir çelişki olmaksızın zorunlu kanıtın eksikliğidir. Bu prototipte DEFER uygulanmış veya değerlendirilmiş değildir."),
  ("Null ve kapsam", "Null tanımsız veya mevcut olmayan ölçümdür, sıfır değildir. Ölçümler belirtilen kurmaca vakalar için betimleyicidir; genelleme ya da insan–AI etkinliği iddiası doğurmaz.")]),
 "ko": ("지표 용어집 · v2.0", "기존 24개 및 6개 사례의 스모크 테스트는 설명적 타당성 점검 기록이며 독립적으로 검증된 벤치마크나 모델 순위가 아닙니다. 불변 모델 리비전과 누락 지표는 검증되지 않았으며 이후 후보 리비전 해시는 과거 실행을 식별하지 않습니다. 결정론적 비교기는 독립적인 인간 판정이 아닙니다. 새로운 인간 또는 AI 결과를 주장하지 않습니다.", [
  ("MATCH / REVIEW / CONFLICT", "지정된 필드의 일치, 충돌이 없으나 필수 증거 누락, 또는 누락되지 않은 필드의 충돌입니다. 충돌이 누락보다 우선합니다."),
  ("유효, 무효, 미채점", "유효 출력은 허용된 라벨이며 반드시 정답인 것은 아닙니다. 형식이 잘못된 완료 응답은 무효입니다. 할당량·연결 실패와 미완료 모델 실행은 분리하며 정확도 0으로 표시하지 않습니다."),
  ("커버리지와 정확도", "커버리지 = 유효 라벨 / 예상 사례. 전체 예상 사례 정확도 = 정답 / 예상 사례; 유효 출력 정확도 = 정답 / 유효 라벨. 브라우저 V2 보조 지표는 실패 또는 부분 완료 모델을 채점 표에서 제외합니다."),
  ("유효 일치와 공동 오류", "일치 = 동일한 유효 라벨 / 두 출력이 유효한 사례. 유효 일치 조건부 공동 오류 = 동일한 유효 오답 라벨 / 동일한 유효 라벨. 두 무효 출력은 일치가 아닙니다."),
  ("코헨 카파", "유효 라벨 쌍의 우연 일치를 보정한 지표. 음수가 가능하며 1은 완전 일치, 0은 우연 수준입니다. 분모가 0이면 미정의이며 정확도 점수가 아닙니다."),
  ("기준선과 상수 예측기", "기준선은 비교 기준이지 별도 시험 모델이 아닙니다. 상수 및 시드 기반 무작위 라벨을 기록하며, 상수 예측기는 공동 추론 없이 일치를 만들 수 있습니다."),
  ("신뢰도와 권한", "표명한 신뢰도는 모델의 자기 보고 확신이며 정답이나 권한이 아닙니다. 현재 공개 단일 라벨 시험은 수집하지 않습니다. JSON 신뢰도 및 NFC 비교기는 별도의 선택적 오프라인 프로토콜입니다."),
  ("DEFER (제안된 정책 행동)", "결정을 보류하거나 독립적 검토를 요청하는 제안된 행동입니다. 네 번째 목록 라벨이 아닙니다. REVIEW는 알려진 충돌 없이 필수 증거가 누락됨을 의미합니다. 이 프로토타입은 DEFER를 구현하거나 평가하지 않았습니다."),
  ("null과 범위", "null은 미정의 또는 이용 불가 지표이며 0이 아닙니다. 지정 합성 사례에 대한 설명적 결과이며 일반화 또는 인간–AI 효과를 주장하지 않습니다.")]),
 "fr": ("Glossaire des mesures · v2.0", "Les essais historiques de 24 et 6 cas sont des observations descriptives de faisabilité, non un benchmark validé indépendamment ni un classement de modèles. Les révisions immuables et les mesures manquantes n’ont pas été vérifiées ; les empreintes de révisions candidates ultérieures n’identifient pas ces essais. Le comparateur déterministe ne constitue pas une adjudication humaine indépendante. Aucun nouveau résultat humain ou IA n’est revendiqué.", [
  ("MATCH / REVIEW / CONFLICT", "Accord selon les champs définis ; donnée obligatoire manquante sans conflit ; ou conflit entre deux valeurs présentes. Le conflit prime sur l’absence."),
  ("Valide, invalide, non noté", "Une sortie valide porte une étiquette autorisée, pas nécessairement correcte. Une réponse achevée mal formée est invalide. Les quotas, échecs de connexion et essais incomplets sont séparés, jamais traités comme une exactitude nulle."),
  ("Couverture et exactitude", "Couverture = étiquettes valides / cas prévus. Exactitude sur tous les cas prévus = corrects / cas prévus ; exactitude conditionnelle = corrects / étiquettes valides. Le supplément V2 du navigateur exclut les modèles incomplets ou en échec du tableau noté."),
  ("Accord valide et erreur conjointe", "Accord = étiquettes valides identiques / cas ayant deux sorties valides. Erreur conjointe conditionnelle = mêmes étiquettes valides erronées / accords valides. Deux sorties invalides ne constituent pas un accord."),
  ("Kappa de Cohen", "Accord corrigé du hasard pour les paires valides. Peut être négatif ; 1 signifie l’accord parfait, 0 le niveau du hasard. Indéfini si le dénominateur est nul. Ce n’est pas une mesure d’exactitude."),
  ("Référence et prédicteur constant", "Une référence sert à la comparaison, ce n’est pas un modèle testé. Les étiquettes constantes et aléatoires à graine fixée sont rapportées ; un prédicteur constant peut créer un accord sans preuve de raisonnement partagé."),
  ("Confiance et autorité", "La confiance déclarée est la certitude auto-évaluée du modèle ; elle ne confère ni exactitude ni autorité. Le test public à une étiquette ne la collecte pas. La confiance JSON et le comparateur NFC sont des protocoles hors ligne distincts et optionnels."),
  ("DEFER (action de politique proposée)", "Action proposée consistant à suspendre une décision ou à demander un examen indépendant. Ce n’est pas une quatrième étiquette de catalogue : REVIEW désigne des preuves requises manquantes sans conflit connu. DEFER n’est ni implémenté ni évalué dans ce prototype."),
  ("Null et portée", "Null indique une mesure indéfinie ou indisponible, et non zéro. Ces résultats décrivent uniquement les cas synthétiques spécifiés ; aucune généralisation ni efficacité humain–IA n’est établie.")]),
 "zh": ("指标术语表 · v2.0", "历史 24 个与 6 个案例冒烟测试是描述性可行性记录，并非经过独立验证的基准或模型排名。不可变模型版本及缺失指标未经核实；之后的候选版本哈希不能识别历史运行。确定性参考比较器并非独立人工裁决。不声称有新的人类或 AI 结果。", [
  ("MATCH / REVIEW / CONFLICT", "指定字段按规则一致；无冲突但缺少必需证据；或任一对应非缺失字段冲突。冲突优先于缺失。"),
  ("有效、无效、未评分", "有效输出是允许的标签，不一定正确。已完成但格式错误的输出为无效。额度、传输失败以及未完成模型运行单独报告，不作为零准确率。"),
  ("覆盖率与准确率", "覆盖率 = 有效标签 / 预期案例。全预期案例准确率 = 正确 / 预期案例；仅有效准确率 = 正确 / 有效标签。浏览器 V2 补充指标将失败或部分完成模型排除在评分表外。"),
  ("有效一致与共同错误", "一致 = 相同有效标签 / 两者均有效的案例。有效一致条件下共同错误 = 相同的错误有效标签 / 相同有效标签。两个无效输出不算一致。"),
  ("Cohen’s kappa", "针对有效标签对的机会一致校正指标。可能为负值；1 为完全一致，0 为机会水平。分母为零时未定义。不是准确率。"),
  ("基线与恒定预测器", "基线用于比较，并非另一已测试模型。报告恒定标签和固定种子随机标签；恒定预测器可能产生一致而无法证明共同推理。"),
  ("置信度与权威", "声明的置信度是模型自评的确定性，不是正确性或权威。当前公开单标签测试不收集置信度。JSON 置信度和 NFC 比较器是单独可选的离线协议。"),
  ("DEFER（拟议的策略行动）", "拟议的暂缓决定或请求独立审查的行动，并非第四个目录标签。REVIEW 表示没有已知冲突但缺少必需证据。本原型尚未实现或评估 DEFER。"),
  ("null 与范围", "null 表示未定义或不可用，不是零。指标仅描述指定合成案例，不能推出广泛适用性或人机协作效果。")])
}

PROJECT_LOCK={'en': ('Members only', 'Sign in using the laboratory account to access detailed results and the dataset manager. Public summaries remain visible.'), 'tr': ('Yalnızca üyeler', 'Ayrıntılı sonuçlar ve veri seti yöneticisi için laboratuvar hesabınızla giriş yapın. Kamuya açık özetler görünür kalır.'), 'ko': ('회원 전용', '상세 결과와 데이터셋 관리자에 접근하려면 실험실 계정으로 로그인하세요. 공개 요약은 계속 볼 수 있습니다.'), 'fr': ('Réservé aux membres', 'Connectez-vous avec votre compte du laboratoire pour accéder aux résultats détaillés et au gestionnaire de données. Les résumés publics restent visibles.'), 'zh': ('仅限会员', '请使用实验室账户登录以查看详细结果和数据集管理器。公开摘要仍然可见。')}
# Public conceptual research graph; localised static text, native details controls.
# No member data, model calls, executable JavaScript, or external dependencies.
BVL_MINDMAP_HTML = {'en': '<section id="bvl-research-map" class="bvl-mm" lang="en" aria-label="Interactive research map"><div class="bvl-mm-head"><h2>Interactive research map</h2><p>Select a branch to reveal its connected topics. Select it again to collapse. Conceptual map based on public documentation, not a validated research result.</p><p class="bvl-mm-concept-caption">The atom and data signals are conceptual illustrations, not physical-scale or live telemetry.</p></div><div class="bvl-mm-network"><div class="bvl-mm-root"><div class="bvl-mm-rootnode"><span class="bvl-mm-root-icon" aria-hidden="true"><svg class="bvl-mm-atom" viewBox="0 0 160 120" width="118" height="89" aria-hidden="true" focusable="false" xmlns="http://www.w3.org/2000/svg"><defs><radialGradient id="bvl-atom-gold"><stop offset="0" stop-color="#fff8d7"/><stop offset=".32" stop-color="#e7b96d"/><stop offset=".72" stop-color="#9e632e"/><stop offset="1" stop-color="#34291e"/></radialGradient><radialGradient id="bvl-atom-cyan"><stop offset="0" stop-color="#e2f7ff"/><stop offset=".30" stop-color="#80bcd8"/><stop offset=".72" stop-color="#365e7b"/><stop offset="1" stop-color="#101f37"/></radialGradient><radialGradient id="bvl-atom-electron"><stop stop-color="#e8fbff"/><stop offset=".45" stop-color="#56d9ff"/><stop offset="1" stop-color="#1779ab"/></radialGradient></defs><g class="bvl-mm-atom-orbits" fill="none" stroke-width="1" opacity=".85"><ellipse cx="80" cy="60" rx="70" ry="25" transform="rotate(-20 80 60)" stroke="#70dfff"/><ellipse cx="80" cy="60" rx="67" ry="24" transform="rotate(55 80 60)" stroke="#d8bd74"/><ellipse cx="80" cy="60" rx="67" ry="23" transform="rotate(116 80 60)" stroke="#70dfff"/><circle cx="144" cy="37" r="4" fill="url(#bvl-atom-electron)" stroke="#abf4ff"/><circle cx="117" cy="115" r="3.6" fill="url(#bvl-atom-electron)" stroke="#abf4ff"/><circle cx="47" cy="109" r="3.8" fill="url(#bvl-atom-electron)" stroke="#abf4ff"/></g><g class="bvl-mm-atom-core" stroke="#152536" stroke-width=".7"><circle cx="68" cy="47" r="15" fill="url(#bvl-atom-cyan)"/><circle cx="87" cy="43" r="14" fill="url(#bvl-atom-gold)"/><circle cx="96" cy="59" r="15" fill="url(#bvl-atom-cyan)"/><circle cx="71" cy="70" r="16" fill="url(#bvl-atom-gold)"/><circle cx="87" cy="76" r="13" fill="url(#bvl-atom-cyan)"/><circle cx="81" cy="58" r="15" fill="url(#bvl-atom-gold)"/><circle cx="59" cy="59" r="12" fill="url(#bvl-atom-gold)"/><circle cx="84" cy="55" r="11" fill="url(#bvl-atom-cyan)"/></g></svg></span><strong>Confidence is not authority</strong></div></div><div class="bvl-mm-branches"><details class="bvl-mm-branch" id="bvl-map-question"><summary><span class="bvl-mm-index" aria-hidden="true">01</span><span class="bvl-mm-title">Research question and core focus</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-question-1"><span>Decision authority: bounded AI decisions, human deferral, or independent review</span></li><li id="bvl-map-question-2"><span>Evidence and uncertainty: error costs, waiting costs, reversibility, and independent evidence</span></li><li id="bvl-map-question-3"><span>Reviewer capacity: factoring human capacity and limitations into decision authority</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-evidence"><summary><span class="bvl-mm-index" aria-hidden="true">02</span><span class="bvl-mm-title">Evidence and reference protocol</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-evidence-1"><span>Fictional catalogue records: narrow, reproducible civilian use case</span></li><li id="bvl-map-evidence-2"><span>Deterministic reference: kept separate from model prompts to measure actual correctness</span></li><li id="bvl-map-evidence-3"><span>Evaluation labels: MATCH, REVIEW, and CONFLICT</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-comparison"><summary><span class="bvl-mm-index" aria-hidden="true">03</span><span class="bvl-mm-title">Independent model comparison and shared errors</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-comparison-1"><span>Model evaluation: comparing Qwen2.5-1.5B-Instruct, SmolLM2-1.7B-Instruct, and TinyLlama-1.1B-Chat-v1.0</span></li><li id="bvl-map-comparison-2"><span>Agreement limitations: consensus does not establish truth or actual correctness</span></li><li id="bvl-map-comparison-3"><span>Joint-error findings: models sharing identical wrong predictions</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-limits"><summary><span class="bvl-mm-index" aria-hidden="true">04</span><span class="bvl-mm-title">Pilot limitations and scope</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-limits-1"><span>Early-stage prototype: not a validated benchmark, decision-authority system, or model ranking</span></li><li id="bvl-map-limits-2"><span>Exclusions: no private research data, real personal records, human subjects, funding guarantees, or military applications</span></li><li id="bvl-map-limits-3"><span>Observed pilot results: distinguished from planned future research and generalizable findings</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-phase1"><summary><span class="bvl-mm-index" aria-hidden="true">05</span><span class="bvl-mm-title">Phase 1 AI-only evaluation (Jan–Feb 2027)</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-phase1-1"><span>Dataset expansion: initial target of 150 synthetic cases, subject to resources</span></li><li id="bvl-map-phase1-2"><span>Protocol definition: independent reference labels, version pinning, and repeat tests</span></li><li id="bvl-map-phase1-3"><span>Error analysis: analyzing joint errors and model family comparisons</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-phase2"><summary><span class="bvl-mm-index" aria-hidden="true">06</span><span class="bvl-mm-title">Phase 2 conditional human–AI study (Jun–Jul 2027)</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-phase2-1"><span>Participant involvement: voluntary human participants with informed consent</span></li><li id="bvl-map-phase2-2"><span>Ethics and protection: independent ethics review and protected study records</span></li><li id="bvl-map-phase2-3"><span>Review comparison: comparing human and AI decisions, cost, and review accuracy</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-outputs"><summary><span class="bvl-mm-index" aria-hidden="true">07</span><span class="bvl-mm-title">Planned reproducible outputs</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-outputs-1"><span>Protocols and data: reproducible evaluation protocol and shareable synthetic data</span></li><li id="bvl-map-outputs-2"><span>Source code and results: source code releases and aggregate model results</span></li><li id="bvl-map-outputs-3"><span>Academic dissemination: manuscript for independent academic review</span></li></ul></details></div></div><div class="bvl-mm-credit"><a href="https://www.cagdasinal.com.tr/" target="_blank" rel="noopener noreferrer">Designer &amp; Coder · Çağdaş İNAL · © 2027</a></div></section>', 'tr': '<section id="bvl-research-map" class="bvl-mm" lang="tr" aria-label="Etkileşimli araştırma haritası"><div class="bvl-mm-head"><h2>Etkileşimli araştırma haritası</h2><p>Bağlı konuları görmek için bir dala tıklayın. Kapatmak için tekrar tıklayın. Bu, açık belgelere dayalı kavramsal bir haritadır; doğrulanmış bir araştırma sonucu değildir.</p><p class="bvl-mm-concept-caption">Atom ve veri sinyalleri kavramsal gösterimlerdir; fiziksel ölçeği veya canlı telemetriyi temsil etmez.</p></div><div class="bvl-mm-network"><div class="bvl-mm-root"><div class="bvl-mm-rootnode"><span class="bvl-mm-root-icon" aria-hidden="true"><svg class="bvl-mm-atom" viewBox="0 0 160 120" width="118" height="89" aria-hidden="true" focusable="false" xmlns="http://www.w3.org/2000/svg"><defs><radialGradient id="bvl-atom-gold"><stop offset="0" stop-color="#fff8d7"/><stop offset=".32" stop-color="#e7b96d"/><stop offset=".72" stop-color="#9e632e"/><stop offset="1" stop-color="#34291e"/></radialGradient><radialGradient id="bvl-atom-cyan"><stop offset="0" stop-color="#e2f7ff"/><stop offset=".30" stop-color="#80bcd8"/><stop offset=".72" stop-color="#365e7b"/><stop offset="1" stop-color="#101f37"/></radialGradient><radialGradient id="bvl-atom-electron"><stop stop-color="#e8fbff"/><stop offset=".45" stop-color="#56d9ff"/><stop offset="1" stop-color="#1779ab"/></radialGradient></defs><g class="bvl-mm-atom-orbits" fill="none" stroke-width="1" opacity=".85"><ellipse cx="80" cy="60" rx="70" ry="25" transform="rotate(-20 80 60)" stroke="#70dfff"/><ellipse cx="80" cy="60" rx="67" ry="24" transform="rotate(55 80 60)" stroke="#d8bd74"/><ellipse cx="80" cy="60" rx="67" ry="23" transform="rotate(116 80 60)" stroke="#70dfff"/><circle cx="144" cy="37" r="4" fill="url(#bvl-atom-electron)" stroke="#abf4ff"/><circle cx="117" cy="115" r="3.6" fill="url(#bvl-atom-electron)" stroke="#abf4ff"/><circle cx="47" cy="109" r="3.8" fill="url(#bvl-atom-electron)" stroke="#abf4ff"/></g><g class="bvl-mm-atom-core" stroke="#152536" stroke-width=".7"><circle cx="68" cy="47" r="15" fill="url(#bvl-atom-cyan)"/><circle cx="87" cy="43" r="14" fill="url(#bvl-atom-gold)"/><circle cx="96" cy="59" r="15" fill="url(#bvl-atom-cyan)"/><circle cx="71" cy="70" r="16" fill="url(#bvl-atom-gold)"/><circle cx="87" cy="76" r="13" fill="url(#bvl-atom-cyan)"/><circle cx="81" cy="58" r="15" fill="url(#bvl-atom-gold)"/><circle cx="59" cy="59" r="12" fill="url(#bvl-atom-gold)"/><circle cx="84" cy="55" r="11" fill="url(#bvl-atom-cyan)"/></g></svg></span><strong>Güven, karar yetkisi değildir</strong></div></div><div class="bvl-mm-branches"><details class="bvl-mm-branch" id="bvl-map-question"><summary><span class="bvl-mm-index" aria-hidden="true">01</span><span class="bvl-mm-title">Araştırma sorusu ve temel odak</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-question-1"><span>Karar yetkisi: sınırlandırılmış yapay zekâ kararları, insana devretme veya bağımsız inceleme</span></li><li id="bvl-map-question-2"><span>Kanıt ve belirsizlik: hata maliyeti, bekleme maliyeti, geri alınabilirlik ve bağımsız kanıt</span></li><li id="bvl-map-question-3"><span>İnceleyici kapasitesi: insanın kapasitesi ve sınırlarını karar yetkisine dahil etme</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-evidence"><summary><span class="bvl-mm-index" aria-hidden="true">02</span><span class="bvl-mm-title">Kanıt ve referans protokolü</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-evidence-1"><span>Kurgusal katalog kayıtları: dar kapsamlı, yeniden üretilebilir sivil kullanım örneği</span></li><li id="bvl-map-evidence-2"><span>Deterministik referans: gerçek doğruluğu ölçmek için model istemlerinden ayrı tutulur</span></li><li id="bvl-map-evidence-3"><span>Değerlendirme etiketleri: MATCH, REVIEW ve CONFLICT</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-comparison"><summary><span class="bvl-mm-index" aria-hidden="true">03</span><span class="bvl-mm-title">Bağımsız model karşılaştırması ve ortak hatalar</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-comparison-1"><span>Model değerlendirmesi: Qwen2.5-1.5B-Instruct, SmolLM2-1.7B-Instruct ve TinyLlama-1.1B-Chat-v1.0 karşılaştırması</span></li><li id="bvl-map-comparison-2"><span>Uzlaşmanın sınırları: ortak görüş doğruluğu veya gerçeği kanıtlamaz</span></li><li id="bvl-map-comparison-3"><span>Ortak hata bulguları: modeller aynı yanlış tahminleri paylaşabilir</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-limits"><summary><span class="bvl-mm-index" aria-hidden="true">04</span><span class="bvl-mm-title">Pilot sınırlamaları ve kapsam</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-limits-1"><span>Erken aşama prototipi: doğrulanmış kıyaslama, karar yetkisi sistemi veya model sıralaması değildir</span></li><li id="bvl-map-limits-2"><span>Kapsam dışı: özel araştırma verisi, gerçek kişisel kayıtlar, insan katılımcılar, fon garantileri veya askerî uygulamalar</span></li><li id="bvl-map-limits-3"><span>Gözlenen pilot sonuçları: planlanan araştırmadan ve genellenebilir bulgulardan ayrı tutulur</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-phase1"><summary><span class="bvl-mm-index" aria-hidden="true">05</span><span class="bvl-mm-title">Faz 1: Yalnızca yapay zekâ değerlendirmesi (Ocak–Şubat 2027)</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-phase1-1"><span>Veri seti genişletme: kaynaklara bağlı olarak başlangıçta 150 sentetik vaka hedefi</span></li><li id="bvl-map-phase1-2"><span>Protokol tanımı: bağımsız referans etiketleri, sürüm sabitleme ve tekrarlı testler</span></li><li id="bvl-map-phase1-3"><span>Hata analizi: ortak hatalar ve model ailelerinin karşılaştırılması</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-phase2"><summary><span class="bvl-mm-index" aria-hidden="true">06</span><span class="bvl-mm-title">Faz 2: Koşullu insan–YZ çalışması (Haziran–Temmuz 2027)</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-phase2-1"><span>Katılımcılar: bilgilendirilmiş onam veren gönüllüler</span></li><li id="bvl-map-phase2-2"><span>Etik ve koruma: bağımsız etik değerlendirmesi ve korunan çalışma kayıtları</span></li><li id="bvl-map-phase2-3"><span>İnceleme karşılaştırması: insan ve yapay zekâ kararları, maliyet ve inceleme doğruluğu</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-outputs"><summary><span class="bvl-mm-index" aria-hidden="true">07</span><span class="bvl-mm-title">Planlanan yeniden üretilebilir çıktılar</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-outputs-1"><span>Protokoller ve veri: yeniden üretilebilir değerlendirme protokolü ve paylaşılabilir sentetik veri</span></li><li id="bvl-map-outputs-2"><span>Kaynak kodu ve sonuçlar: kaynak kodu yayımları ve toplulaştırılmış model sonuçları</span></li><li id="bvl-map-outputs-3"><span>Akademik yayılım: bağımsız akademik incelemeye sunulacak makale</span></li></ul></details></div></div><div class="bvl-mm-credit"><a href="https://www.cagdasinal.com.tr/" target="_blank" rel="noopener noreferrer">Designer &amp; Coder · Çağdaş İNAL · © 2027</a></div></section>', 'ko': '<section id="bvl-research-map" class="bvl-mm" lang="ko" aria-label="대화형 연구 지도"><div class="bvl-mm-head"><h2>대화형 연구 지도</h2><p>가지를 선택하면 연결된 주제가 표시됩니다. 다시 선택하면 접힙니다. 공개 문서에 기반한 개념 지도이며 검증된 연구 결과가 아닙니다.</p><p class="bvl-mm-concept-caption">원자와 데이터 신호는 개념적 시각화이며, 실제 물리적 크기나 실시간 원격 측정값을 나타내지 않습니다.</p></div><div class="bvl-mm-network"><div class="bvl-mm-root"><div class="bvl-mm-rootnode"><span class="bvl-mm-root-icon" aria-hidden="true"><svg class="bvl-mm-atom" viewBox="0 0 160 120" width="118" height="89" aria-hidden="true" focusable="false" xmlns="http://www.w3.org/2000/svg"><defs><radialGradient id="bvl-atom-gold"><stop offset="0" stop-color="#fff8d7"/><stop offset=".32" stop-color="#e7b96d"/><stop offset=".72" stop-color="#9e632e"/><stop offset="1" stop-color="#34291e"/></radialGradient><radialGradient id="bvl-atom-cyan"><stop offset="0" stop-color="#e2f7ff"/><stop offset=".30" stop-color="#80bcd8"/><stop offset=".72" stop-color="#365e7b"/><stop offset="1" stop-color="#101f37"/></radialGradient><radialGradient id="bvl-atom-electron"><stop stop-color="#e8fbff"/><stop offset=".45" stop-color="#56d9ff"/><stop offset="1" stop-color="#1779ab"/></radialGradient></defs><g class="bvl-mm-atom-orbits" fill="none" stroke-width="1" opacity=".85"><ellipse cx="80" cy="60" rx="70" ry="25" transform="rotate(-20 80 60)" stroke="#70dfff"/><ellipse cx="80" cy="60" rx="67" ry="24" transform="rotate(55 80 60)" stroke="#d8bd74"/><ellipse cx="80" cy="60" rx="67" ry="23" transform="rotate(116 80 60)" stroke="#70dfff"/><circle cx="144" cy="37" r="4" fill="url(#bvl-atom-electron)" stroke="#abf4ff"/><circle cx="117" cy="115" r="3.6" fill="url(#bvl-atom-electron)" stroke="#abf4ff"/><circle cx="47" cy="109" r="3.8" fill="url(#bvl-atom-electron)" stroke="#abf4ff"/></g><g class="bvl-mm-atom-core" stroke="#152536" stroke-width=".7"><circle cx="68" cy="47" r="15" fill="url(#bvl-atom-cyan)"/><circle cx="87" cy="43" r="14" fill="url(#bvl-atom-gold)"/><circle cx="96" cy="59" r="15" fill="url(#bvl-atom-cyan)"/><circle cx="71" cy="70" r="16" fill="url(#bvl-atom-gold)"/><circle cx="87" cy="76" r="13" fill="url(#bvl-atom-cyan)"/><circle cx="81" cy="58" r="15" fill="url(#bvl-atom-gold)"/><circle cx="59" cy="59" r="12" fill="url(#bvl-atom-gold)"/><circle cx="84" cy="55" r="11" fill="url(#bvl-atom-cyan)"/></g></svg></span><strong>확신은 결정 권한이 아니다</strong></div></div><div class="bvl-mm-branches"><details class="bvl-mm-branch" id="bvl-map-question"><summary><span class="bvl-mm-index" aria-hidden="true">01</span><span class="bvl-mm-title">연구 질문 및 핵심 초점</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-question-1"><span>결정 권한: 범위가 제한된 AI 결정, 인간에게 위임 또는 독립적 검토</span></li><li id="bvl-map-question-2"><span>증거와 불확실성: 오류 비용, 대기 비용, 가역성 및 독립적 증거</span></li><li id="bvl-map-question-3"><span>검토자 역량: 인간의 능력과 한계를 결정 권한에 반영</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-evidence"><summary><span class="bvl-mm-index" aria-hidden="true">02</span><span class="bvl-mm-title">증거 및 참조 프로토콜</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-evidence-1"><span>가상의 도서 목록 기록: 제한적이고 재현 가능한 민간 활용 사례</span></li><li id="bvl-map-evidence-2"><span>결정론적 참조: 실제 정확성 측정을 위해 모델 프롬프트와 분리</span></li><li id="bvl-map-evidence-3"><span>평가 레이블: MATCH, REVIEW, CONFLICT</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-comparison"><summary><span class="bvl-mm-index" aria-hidden="true">03</span><span class="bvl-mm-title">독립적 모델 비교 및 공통 오류</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-comparison-1"><span>모델 평가: Qwen2.5-1.5B-Instruct, SmolLM2-1.7B-Instruct, TinyLlama-1.1B-Chat-v1.0 비교</span></li><li id="bvl-map-comparison-2"><span>합의의 한계: 합의가 진실이나 실제 정확성을 입증하지 않음</span></li><li id="bvl-map-comparison-3"><span>공통 오류 관찰: 모델들이 동일한 잘못된 예측을 공유</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-limits"><summary><span class="bvl-mm-index" aria-hidden="true">04</span><span class="bvl-mm-title">파일럿의 한계 및 범위</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-limits-1"><span>초기 연구 프로토타입: 검증된 벤치마크, 결정 권한 시스템 또는 모델 순위가 아님</span></li><li id="bvl-map-limits-2"><span>제외 범위: 비공개 연구 데이터, 실제 개인 기록, 인간 대상자, 자금 지원 보장 또는 군사적 활용</span></li><li id="bvl-map-limits-3"><span>관찰된 파일럿 결과: 향후 계획과 일반화 가능한 결과를 구분</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-phase1"><summary><span class="bvl-mm-index" aria-hidden="true">05</span><span class="bvl-mm-title">1단계: AI 단독 평가 (2027년 1–2월)</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-phase1-1"><span>데이터셋 확대: 자원에 따라 초기 목표 150개 합성 사례</span></li><li id="bvl-map-phase1-2"><span>프로토콜 정의: 독립적 참조 레이블, 버전 고정 및 반복 시험</span></li><li id="bvl-map-phase1-3"><span>오류 분석: 공통 오류와 모델 계열 비교 분석</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-phase2"><summary><span class="bvl-mm-index" aria-hidden="true">06</span><span class="bvl-mm-title">2단계: 조건부 인간–AI 연구 (2027년 6–7월)</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-phase2-1"><span>참여자: 충분한 설명을 듣고 동의한 자발적 참여자</span></li><li id="bvl-map-phase2-2"><span>윤리 및 보호: 독립적 윤리 심의와 보호된 연구 기록</span></li><li id="bvl-map-phase2-3"><span>검토 비교: 인간과 AI 결정, 비용 및 검토 정확도 비교</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-outputs"><summary><span class="bvl-mm-index" aria-hidden="true">07</span><span class="bvl-mm-title">계획된 재현 가능한 산출물</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-outputs-1"><span>프로토콜 및 데이터: 재현 가능한 평가 프로토콜과 공유 가능한 합성 데이터</span></li><li id="bvl-map-outputs-2"><span>소스 코드 및 결과: 소스 코드 공개 및 집계된 모델 결과</span></li><li id="bvl-map-outputs-3"><span>학술 보급: 독립적 학술 심사를 위한 원고</span></li></ul></details></div></div><div class="bvl-mm-credit"><a href="https://www.cagdasinal.com.tr/" target="_blank" rel="noopener noreferrer">Designer &amp; Coder · Çağdaş İNAL · © 2027</a></div></section>', 'fr': '<section id="bvl-research-map" class="bvl-mm" lang="fr" aria-label="Carte de recherche interactive"><div class="bvl-mm-head"><h2>Carte de recherche interactive</h2><p>Sélectionnez une branche pour afficher les sujets reliés, puis sélectionnez-la de nouveau pour la replier. Carte conceptuelle issue de documents publics, et non résultat de recherche validé.</p><p class="bvl-mm-concept-caption">L’atome et les signaux de données sont des illustrations conceptuelles, sans échelle physique ni télémétrie en direct.</p></div><div class="bvl-mm-network"><div class="bvl-mm-root"><div class="bvl-mm-rootnode"><span class="bvl-mm-root-icon" aria-hidden="true"><svg class="bvl-mm-atom" viewBox="0 0 160 120" width="118" height="89" aria-hidden="true" focusable="false" xmlns="http://www.w3.org/2000/svg"><defs><radialGradient id="bvl-atom-gold"><stop offset="0" stop-color="#fff8d7"/><stop offset=".32" stop-color="#e7b96d"/><stop offset=".72" stop-color="#9e632e"/><stop offset="1" stop-color="#34291e"/></radialGradient><radialGradient id="bvl-atom-cyan"><stop offset="0" stop-color="#e2f7ff"/><stop offset=".30" stop-color="#80bcd8"/><stop offset=".72" stop-color="#365e7b"/><stop offset="1" stop-color="#101f37"/></radialGradient><radialGradient id="bvl-atom-electron"><stop stop-color="#e8fbff"/><stop offset=".45" stop-color="#56d9ff"/><stop offset="1" stop-color="#1779ab"/></radialGradient></defs><g class="bvl-mm-atom-orbits" fill="none" stroke-width="1" opacity=".85"><ellipse cx="80" cy="60" rx="70" ry="25" transform="rotate(-20 80 60)" stroke="#70dfff"/><ellipse cx="80" cy="60" rx="67" ry="24" transform="rotate(55 80 60)" stroke="#d8bd74"/><ellipse cx="80" cy="60" rx="67" ry="23" transform="rotate(116 80 60)" stroke="#70dfff"/><circle cx="144" cy="37" r="4" fill="url(#bvl-atom-electron)" stroke="#abf4ff"/><circle cx="117" cy="115" r="3.6" fill="url(#bvl-atom-electron)" stroke="#abf4ff"/><circle cx="47" cy="109" r="3.8" fill="url(#bvl-atom-electron)" stroke="#abf4ff"/></g><g class="bvl-mm-atom-core" stroke="#152536" stroke-width=".7"><circle cx="68" cy="47" r="15" fill="url(#bvl-atom-cyan)"/><circle cx="87" cy="43" r="14" fill="url(#bvl-atom-gold)"/><circle cx="96" cy="59" r="15" fill="url(#bvl-atom-cyan)"/><circle cx="71" cy="70" r="16" fill="url(#bvl-atom-gold)"/><circle cx="87" cy="76" r="13" fill="url(#bvl-atom-cyan)"/><circle cx="81" cy="58" r="15" fill="url(#bvl-atom-gold)"/><circle cx="59" cy="59" r="12" fill="url(#bvl-atom-gold)"/><circle cx="84" cy="55" r="11" fill="url(#bvl-atom-cyan)"/></g></svg></span><strong>La confiance ne confère pas l’autorité</strong></div></div><div class="bvl-mm-branches"><details class="bvl-mm-branch" id="bvl-map-question"><summary><span class="bvl-mm-index" aria-hidden="true">01</span><span class="bvl-mm-title">Question de recherche et axe central</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-question-1"><span>Autorité décisionnelle : décisions limitées de l’IA, transfert à l’humain ou examen indépendant</span></li><li id="bvl-map-question-2"><span>Preuves et incertitude : coûts des erreurs et de l’attente, réversibilité et preuves indépendantes</span></li><li id="bvl-map-question-3"><span>Capacité de l’évaluateur : prendre en compte les capacités et limites humaines</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-evidence"><summary><span class="bvl-mm-index" aria-hidden="true">02</span><span class="bvl-mm-title">Protocole de preuve et de référence</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-evidence-1"><span>Notices de catalogue fictives : cas d’usage civil, limité et reproductible</span></li><li id="bvl-map-evidence-2"><span>Référence déterministe : séparée des invites des modèles pour mesurer l’exactitude réelle</span></li><li id="bvl-map-evidence-3"><span>Étiquettes d’évaluation : MATCH, REVIEW et CONFLICT</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-comparison"><summary><span class="bvl-mm-index" aria-hidden="true">03</span><span class="bvl-mm-title">Comparaison indépendante et erreurs communes</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-comparison-1"><span>Évaluation comparative : Qwen2.5-1.5B-Instruct, SmolLM2-1.7B-Instruct et TinyLlama-1.1B-Chat-v1.0</span></li><li id="bvl-map-comparison-2"><span>Limites de l’accord : le consensus ne prouve ni la vérité ni l’exactitude</span></li><li id="bvl-map-comparison-3"><span>Erreurs communes observées : prédictions erronées identiques entre modèles</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-limits"><summary><span class="bvl-mm-index" aria-hidden="true">04</span><span class="bvl-mm-title">Limites et périmètre du pilote</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-limits-1"><span>Prototype précoce : ni benchmark validé, ni système d’autorité décisionnelle, ni classement</span></li><li id="bvl-map-limits-2"><span>Exclusions : données privées, dossiers personnels réels, participants humains, financement garanti ou applications militaires</span></li><li id="bvl-map-limits-3"><span>Résultats du pilote : distincts des travaux prévus et des conclusions généralisables</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-phase1"><summary><span class="bvl-mm-index" aria-hidden="true">05</span><span class="bvl-mm-title">Phase 1 : évaluation IA seule (janv.–févr. 2027)</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-phase1-1"><span>Extension du jeu de données : objectif initial de 150 cas synthétiques, selon les ressources</span></li><li id="bvl-map-phase1-2"><span>Définition du protocole : étiquettes indépendantes, versions figées et essais répétés</span></li><li id="bvl-map-phase1-3"><span>Analyse des erreurs : erreurs communes et comparaison entre familles de modèles</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-phase2"><summary><span class="bvl-mm-index" aria-hidden="true">06</span><span class="bvl-mm-title">Phase 2 : étude humain–IA conditionnelle (juin–juil. 2027)</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-phase2-1"><span>Participants : personnes volontaires ayant donné un consentement éclairé</span></li><li id="bvl-map-phase2-2"><span>Éthique et protection : examen éthique indépendant et dossiers protégés</span></li><li id="bvl-map-phase2-3"><span>Comparaison : décisions humaines et IA, coût et exactitude de l’examen</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-outputs"><summary><span class="bvl-mm-index" aria-hidden="true">07</span><span class="bvl-mm-title">Productions reproductibles prévues</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-outputs-1"><span>Protocoles et données : protocole reproductible et données synthétiques partageables</span></li><li id="bvl-map-outputs-2"><span>Code source et résultats : publications du code et résultats agrégés</span></li><li id="bvl-map-outputs-3"><span>Diffusion académique : manuscrit soumis à un examen académique indépendant</span></li></ul></details></div></div><div class="bvl-mm-credit"><a href="https://www.cagdasinal.com.tr/" target="_blank" rel="noopener noreferrer">Designer &amp; Coder · Çağdaş İNAL · © 2027</a></div></section>', 'zh': '<section id="bvl-research-map" class="bvl-mm" lang="zh" aria-label="交互式研究图谱"><div class="bvl-mm-head"><h2>交互式研究图谱</h2><p>选择任一分支以显示相连主题，再次选择即可折叠。这是基于公开文档的概念图，并非经过验证的研究结果。</p><p class="bvl-mm-concept-caption">原子和数据信号为概念性示意图，不代表实际物理尺度或实时遥测。</p></div><div class="bvl-mm-network"><div class="bvl-mm-root"><div class="bvl-mm-rootnode"><span class="bvl-mm-root-icon" aria-hidden="true"><svg class="bvl-mm-atom" viewBox="0 0 160 120" width="118" height="89" aria-hidden="true" focusable="false" xmlns="http://www.w3.org/2000/svg"><defs><radialGradient id="bvl-atom-gold"><stop offset="0" stop-color="#fff8d7"/><stop offset=".32" stop-color="#e7b96d"/><stop offset=".72" stop-color="#9e632e"/><stop offset="1" stop-color="#34291e"/></radialGradient><radialGradient id="bvl-atom-cyan"><stop offset="0" stop-color="#e2f7ff"/><stop offset=".30" stop-color="#80bcd8"/><stop offset=".72" stop-color="#365e7b"/><stop offset="1" stop-color="#101f37"/></radialGradient><radialGradient id="bvl-atom-electron"><stop stop-color="#e8fbff"/><stop offset=".45" stop-color="#56d9ff"/><stop offset="1" stop-color="#1779ab"/></radialGradient></defs><g class="bvl-mm-atom-orbits" fill="none" stroke-width="1" opacity=".85"><ellipse cx="80" cy="60" rx="70" ry="25" transform="rotate(-20 80 60)" stroke="#70dfff"/><ellipse cx="80" cy="60" rx="67" ry="24" transform="rotate(55 80 60)" stroke="#d8bd74"/><ellipse cx="80" cy="60" rx="67" ry="23" transform="rotate(116 80 60)" stroke="#70dfff"/><circle cx="144" cy="37" r="4" fill="url(#bvl-atom-electron)" stroke="#abf4ff"/><circle cx="117" cy="115" r="3.6" fill="url(#bvl-atom-electron)" stroke="#abf4ff"/><circle cx="47" cy="109" r="3.8" fill="url(#bvl-atom-electron)" stroke="#abf4ff"/></g><g class="bvl-mm-atom-core" stroke="#152536" stroke-width=".7"><circle cx="68" cy="47" r="15" fill="url(#bvl-atom-cyan)"/><circle cx="87" cy="43" r="14" fill="url(#bvl-atom-gold)"/><circle cx="96" cy="59" r="15" fill="url(#bvl-atom-cyan)"/><circle cx="71" cy="70" r="16" fill="url(#bvl-atom-gold)"/><circle cx="87" cy="76" r="13" fill="url(#bvl-atom-cyan)"/><circle cx="81" cy="58" r="15" fill="url(#bvl-atom-gold)"/><circle cx="59" cy="59" r="12" fill="url(#bvl-atom-gold)"/><circle cx="84" cy="55" r="11" fill="url(#bvl-atom-cyan)"/></g></svg></span><strong>置信度不等于决策权</strong></div></div><div class="bvl-mm-branches"><details class="bvl-mm-branch" id="bvl-map-question"><summary><span class="bvl-mm-index" aria-hidden="true">01</span><span class="bvl-mm-title">研究问题与核心关注</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-question-1"><span>决策权：有限范围的人工智能决策、交由人类处理或独立审查</span></li><li id="bvl-map-question-2"><span>证据与不确定性：错误成本、等待成本、可逆性和独立证据</span></li><li id="bvl-map-question-3"><span>审查者能力：将人的能力与局限纳入决策权考虑</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-evidence"><summary><span class="bvl-mm-index" aria-hidden="true">02</span><span class="bvl-mm-title">证据和参考协议</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-evidence-1"><span>虚构目录记录：有限、可复现的民用场景</span></li><li id="bvl-map-evidence-2"><span>确定性参考：与模型提示分离，以测量实际正确性</span></li><li id="bvl-map-evidence-3"><span>评估标签：MATCH、REVIEW 和 CONFLICT</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-comparison"><summary><span class="bvl-mm-index" aria-hidden="true">03</span><span class="bvl-mm-title">独立模型比较与共同错误</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-comparison-1"><span>模型评估：比较 Qwen2.5-1.5B-Instruct、SmolLM2-1.7B-Instruct 和 TinyLlama-1.1B-Chat-v1.0</span></li><li id="bvl-map-comparison-2"><span>一致性的局限：共识不能证明真相或实际正确性</span></li><li id="bvl-map-comparison-3"><span>共同错误观察：模型共享相同的错误预测</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-limits"><summary><span class="bvl-mm-index" aria-hidden="true">04</span><span class="bvl-mm-title">试验局限与范围</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-limits-1"><span>早期研究原型：不是已验证的基准、决策权系统或模型排名</span></li><li id="bvl-map-limits-2"><span>排除范围：私人研究数据、真实个人记录、人类受试者、资金保证或军事应用</span></li><li id="bvl-map-limits-3"><span>观察到的试验结果：区别于计划中的研究和可推广的结论</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-phase1"><summary><span class="bvl-mm-index" aria-hidden="true">05</span><span class="bvl-mm-title">第一阶段：仅人工智能评估（2027年1–2月）</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-phase1-1"><span>数据集扩展：视资源而定，初始目标为150个合成案例</span></li><li id="bvl-map-phase1-2"><span>协议定义：独立参考标签、固定版本和重复测试</span></li><li id="bvl-map-phase1-3"><span>错误分析：分析共同错误并比较模型家族</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-phase2"><summary><span class="bvl-mm-index" aria-hidden="true">06</span><span class="bvl-mm-title">第二阶段：有条件的人类–人工智能研究（2027年6–7月）</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-phase2-1"><span>参与者：知情同意的自愿参与者</span></li><li id="bvl-map-phase2-2"><span>伦理与保护：独立伦理审查和受保护的研究记录</span></li><li id="bvl-map-phase2-3"><span>审查比较：人类与人工智能的决策、成本及审查准确性</span></li></ul></details><details class="bvl-mm-branch" id="bvl-map-outputs"><summary><span class="bvl-mm-index" aria-hidden="true">07</span><span class="bvl-mm-title">计划中的可复现成果</span><span class="bvl-mm-toggle" aria-hidden="true"></span></summary><ul class="bvl-mm-children"><li id="bvl-map-outputs-1"><span>协议与数据：可复现评估协议和可共享的合成数据</span></li><li id="bvl-map-outputs-2"><span>源代码与结果：发布源代码和汇总模型结果</span></li><li id="bvl-map-outputs-3"><span>学术传播：供独立学术审查的研究稿件</span></li></ul></details></div></div><div class="bvl-mm-credit"><a href="https://www.cagdasinal.com.tr/" target="_blank" rel="noopener noreferrer">Designer &amp; Coder · Çağdaş İNAL · © 2027</a></div></section>'}


PUBLIC_BUDGET_COPY={'en': ('Expanded programme target (V1.3)', 'US$122,800.01', 'Founder’s initial allocation', 'US$3,000', 'External support received', 'US$0', 'Our total research budget target is approximately US$120,000. So far, we have allocated US$3,000 from our own resources. External support has not yet been received (27 Dec 2026).', 'Estimated nine-month programme · V1.3', 'We have set a core target of US$100,000.00. We would need additional co-funding to deliver the expanded programme.', 'Phase 1 — months 1–3: AI-only development and target of 150 locked fictional cases; direct budget US$49,602.78. These planned tests have not yet been run.', 'Phase 2 — months 4–9: human–AI research; core budget US$45,649.22. Subject to appropriate ethics review, participant consent, staffing and funding.', 'Archive and conditional reserve (combined): US$4,748.00.', 'The expanded budget includes a contingency provision. We will update the figures when the research plan or funding changes.'), 'tr': ('Genişletilmiş program hedefi (V1.3)', '122.800,01 ABD doları', 'Kurucunun ayırdığı başlangıç bütçesi', '3.000 ABD doları', 'Alınan dış destek', '0 ABD doları', 'Araştırmamız için hedeflediğimiz toplam bütçe yaklaşık 120.000 ABD dolarıdır. Şu ana kadar kendi kaynaklarımızdan 3.000 ABD doları ayırdık. Henüz dış destek almadık (27 Aralık 2026).', 'Dokuz aylık araştırma programı · V1.3', 'Ana bütçe hedefimizi 100.000 ABD doları olarak belirledik. Genişletilmiş programı gerçekleştirebilmek için ek finansmana ihtiyacımız var.', 'Faz 1 — 1–3. aylar: yalnızca yapay zekâ ile geliştirme ve sabitlenmesi planlanan 150 kurgusal vaka; doğrudan bütçe 49.602,78 ABD doları. Bu testleri henüz yapmadık.', 'Faz 2 — 4–9. aylar: insan ve yapay zekâ araştırması; ana bütçe 45.649,22 ABD doları. Uygun etik değerlendirme, katılımcı onamı, ekip ve finansman koşullarına bağlıdır.', 'Arşiv ve koşullu yedek bütçe toplamı: 4.748,00 ABD doları.', 'Genişletilmiş bütçemize beklenmedik giderler için bir pay da ekledik. Araştırma planımız veya finansmanımız değişirse tutarları güncelleyeceğiz.'), 'ko': ('확장 연구 프로그램 목표 (V1.3)', '122,800.01달러', '설립자가 배정한 초기 예산', '3,000달러', '받은 외부 지원금', '0달러', '연구 전체의 목표 예산은 약 120,000달러입니다. 지금까지 자체 자금으로 3,000달러를 배정했습니다. 아직 외부 지원금을 받지 않았습니다(2026년 12월 27일 기준).', '9개월 연구 프로그램 · V1.3', '기본 예산 목표는 100,000달러로 설정했습니다. 확장 프로그램을 진행하려면 추가 공동 자금이 필요합니다.', '1단계 — 1~3개월: AI 전용 개발 및 고정할 가상 사례 150건 목표. 직접 예산 49,602.78달러. 예정된 실험은 아직 실시하지 않았습니다.', '2단계 — 4~9개월: 인간과 AI 연구. 기본 예산 45,649.22달러. 적절한 윤리 심의, 참여자 동의, 인력 및 자금 확보가 전제됩니다.', '아카이브 및 조건부 예비비 합계: 4,748.00달러.', '확장 예산에는 예상치 못한 지출에 대비한 예비비도 포함했습니다. 연구 계획이나 자금이 달라지면 금액을 갱신하겠습니다.'), 'fr': ('Objectif du programme élargi (V1.3)', '122 800,01 USD', 'Budget initial alloué par le fondateur', '3 000 USD', 'Soutien extérieur reçu', '0 USD', 'Notre budget de recherche cible est d’environ 120 000 USD. Jusqu’à présent, nous avons alloué 3 000 USD de nos propres ressources. Nous n’avons pas encore reçu de soutien extérieur (27 déc. 2026).', 'Programme de recherche de neuf mois · V1.3', 'Nous avons fixé un objectif de base de 100 000 USD. Pour réaliser le programme élargi, nous aurions besoin de cofinancements supplémentaires.', 'Phase 1 — mois 1 à 3 : développement et évaluation de l’IA seule, objectif de 150 cas fictifs à figer ; budget direct de 49 602,78 USD. Ces tests prévus n’ont pas encore été réalisés.', 'Phase 2 — mois 4 à 9 : recherche humains–IA ; budget de base de 45 649,22 USD. Sous réserve d’un examen éthique approprié, du consentement des participants, des effectifs et du financement.', 'Archivage et réserve conditionnelle (total) : 4 748,00 USD.', 'Notre budget élargi prévoit aussi une réserve pour les imprévus. Nous actualiserons ces montants si le programme de recherche ou le financement évolue.'), 'zh': ('扩展研究计划目标 (V1.3)', '122,800.01 美元', '创始人划拨的初始预算', '3,000 美元', '已收到的外部资助', '0 美元', '我们的研究总体预算目标约为 120,000 美元。目前我们已从自有资源中划拨 3,000 美元，尚未收到外部资助（截至2026年12月27日）。', '九个月研究计划 · V1.3', '我们设定了 100,000 美元的基础预算目标。要完成扩展研究计划，还需要额外共同资助。', '第一阶段 — 第1至3个月：仅人工智能开发和评估，目标为150个拟锁定的虚构案例；直接预算为49,602.78美元。计划中的测试尚未开展。', '第二阶段 — 第4至9个月：人类与人工智能研究；基础预算为45,649.22美元。须具备适当伦理审查、参与者知情同意、人员及资金条件。', '归档与条件性预留资金合计：4,748.00美元。', '我们的扩展预算也预留了应急支出。如果研究计划或资助情况发生变化，我们会更新相关金额。')}


PUBLIC_BUDGET_BREAKDOWN_CENTS=[(3852540, 2566406, 4106250), (962500, 837500, 837500), (0, 431250, 862500), (0, 142313, 284625), (0, 200000, 200000), (35903, 16823, 27311), (51000, 9000, 9000), (58335, 63630, 63630), (0, 298000, 298000)]
PUBLIC_BUDGET_BREAKDOWN_COPY={'en': ('View budget breakdown ↗', 'V1.3 detailed intended expenses', 'Expense category', 'Phase 1 (months 1–3)', 'Phase 2 core (months 4–9)', 'Phase 2 expanded (months 4–9)', 'Research work', 'Independent specialist reviews', 'Participant sessions and orientation', 'Recruitment and payment platform', 'Ethics review', 'Model API usage', 'GPU resources', 'Compute infrastructure, storage, backup and monitoring', 'Academic travel', 'Direct phase costs', 'Programme totals', 'Core programme', 'Expanded programme', 'Phase 1 + Phase 2 direct costs', 'Long-term archive', 'Total direct programme costs', 'Conditional reserve', 'Total budget target', 'We have planned the nine-month programme in two phases. Expanded participation and contingency require additional funding. These are intended expense categories, not expenditure already made.', 'We aim to start in January 2027 and, if conditions allow, complete our nine-month plan in six months.', 'On smaller screens, scroll each table horizontally to see all columns.'), 'tr': ('Bütçe dökümü ↗', 'V1.3 planlanan giderlerin ayrıntıları', 'Gider kalemi', 'Faz 1 (1–3. aylar)', 'Faz 2 ana bütçe (4–9. aylar)', 'Faz 2 genişletilmiş (4–9. aylar)', 'Araştırma çalışması', 'Bağımsız uzman değerlendirmeleri', 'Katılımcı oturumları ve hazırlık', 'Katılımcı alımı ve ödeme platformu', 'Etik değerlendirme', 'Model API kullanımı', 'GPU kaynakları', 'Hesaplama altyapısı, depolama, yedekleme ve izleme', 'Akademik seyahat', 'Fazların doğrudan giderleri', 'Program bütçesi toplamları', 'Ana program', 'Genişletilmiş program', 'Faz 1 + Faz 2 doğrudan giderleri', 'Uzun süreli arşiv', 'Toplam doğrudan program gideri', 'Koşullu yedek bütçe', 'Toplam bütçe hedefi', 'Dokuz aylık araştırmamızı iki fazda planladık. Genişletilmiş katılımcı kapsamı ve yedek bütçe için ek finansmana ihtiyacımız var. Bunlar planladığımız giderler; henüz yapılmış harcamalar değil.', 'Ocak 2027’de başlayıp dokuz aylık planımızı koşullar elverirse altı ayda tamamlamayı hedefliyoruz.', 'Küçük ekranlarda tüm sütunları görmek için tabloları sağa ve sola kaydırabilirsiniz.'), 'ko': ('예산 세부 내역 ↗', 'V1.3 예정 지출 세부 내역', '비용 항목', '1단계 (1~3개월)', '2단계 기본 (4~9개월)', '2단계 확장 (4~9개월)', '연구 작업', '독립 전문가 검토', '참여자 세션 및 안내', '참여자 모집 및 결제 플랫폼', '윤리 심의', '모델 API 사용', 'GPU 자원', '컴퓨팅 인프라, 저장소, 백업 및 모니터링', '학술 출장', '단계별 직접 비용', '프로그램 예산 합계', '기본 프로그램', '확장 프로그램', '1단계 + 2단계 직접 비용', '장기 보관', '전체 직접 비용', '조건부 예비비', '전체 예산 목표', '9개월 연구를 두 단계로 계획했습니다. 참여자 확대 및 예비비에는 추가 자금이 필요합니다. 계획한 지출 항목이며 이미 지출한 금액이 아닙니다.', '2027년 1월에 시작해 여건이 허락하면 9개월 계획을 6개월 안에 마무리하는 것을 목표로 합니다.', '작은 화면에서는 표를 좌우로 스크롤하여 모든 열을 볼 수 있습니다.'), 'fr': ('Voir le détail du budget ↗', 'Détail des dépenses prévues · V1.3', 'Catégorie de dépenses', 'Phase 1 (mois 1 à 3)', 'Phase 2 de base (mois 4 à 9)', 'Phase 2 élargie (mois 4 à 9)', 'Travaux de recherche', 'Évaluations de spécialistes indépendants', 'Sessions et préparation des participants', 'Recrutement et plateforme de paiement', 'Examen éthique', 'Utilisation des API de modèles', 'Ressources GPU', 'Infrastructure informatique, stockage, sauvegarde et surveillance', 'Déplacements universitaires', 'Coûts directs par phase', 'Totaux du programme', 'Programme de base', 'Programme élargi', 'Coûts directs des phases 1 + 2', 'Archivage à long terme', 'Total des coûts directs', 'Réserve conditionnelle', 'Budget cible total', 'Nous avons prévu un programme de neuf mois en deux phases. Une participation élargie et la réserve nécessitent des financements supplémentaires. Il s’agit des dépenses prévues, et non de dépenses déjà engagées.', 'Nous visons un démarrage en janvier 2027 et, si les conditions le permettent, l’achèvement de notre programme de neuf mois en six mois.', 'Sur petit écran, faites défiler les tableaux horizontalement pour voir toutes les colonnes.'), 'zh': ('查看详细预算 ↗', 'V1.3 计划支出明细', '支出类别', '第一阶段（第1至3个月）', '第二阶段基础（第4至9个月）', '第二阶段扩展（第4至9个月）', '研究工作', '独立专家评审', '参与者活动与准备', '参与者招募及支付平台', '伦理审查', '模型 API 使用', 'GPU 资源', '计算基础设施、存储、备份与监控', '学术差旅', '各阶段直接支出', '研究计划预算汇总', '基础计划', '扩展计划', '第一阶段 + 第二阶段直接支出', '长期归档', '计划直接支出合计', '条件性预留', '预算目标合计', '我们将九个月研究计划分为两个阶段。扩大参与范围以及预留资金需要额外资助。这些是计划支出类别，并非已经发生的支出。', '我们计划于2027年1月启动，并在条件允许时力争用六个月完成九个月的研究计划。', '在小屏幕上，可横向滚动表格以查看所有列。')}

def public_budget_breakdown_html(lang):
    from html import escape
    e=lambda value:escape(str(value),quote=True)
    c=PUBLIC_BUDGET_BREAKDOWN_COPY.get(lang,PUBLIC_BUDGET_BREAKDOWN_COPY["en"])
    def money(cents):
        whole,small=divmod(cents,100)
        number=f"{whole:,}.{small:02d}"
        if lang=="tr":return number.replace(",","X").replace(".",",").replace("X",".")+" ABD doları"
        if lang=="fr":return number.replace(","," ").replace(".",",")+" USD"
        if lang=="ko":return number+"달러"
        if lang=="zh":return number+" 美元"
        return "US$"+number
    def table(title,headers,rows):
        return '<div class="bvl-budget-table-scroll" tabindex="0" role="region" aria-label="'+e(title)+'"><table class="bvl-budget-table"><caption>'+e(title)+'</caption><thead><tr>'+''.join('<th scope="col">'+e(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr'+(' class="bvl-budget-total"' if total else '')+'><th scope="row">'+e(name)+'</th>'+''.join('<td>'+e(money(value))+'</td>' for value in values)+'</tr>' for name,values,total in rows)+'</tbody></table></div>'
    phase_totals=tuple(map(sum,zip(*PUBLIC_BUDGET_BREAKDOWN_CENTS)))
    rows=[(c[6+i],values,False) for i,values in enumerate(PUBLIC_BUDGET_BREAKDOWN_CENTS)]
    rows.append((c[15],phase_totals,True))
    direct=(phase_totals[0]+phase_totals[1],phase_totals[0]+phase_totals[2])
    archive=(46145,46145)
    total_direct=tuple(a+b for a,b in zip(direct,archive))
    reserve=(428655,584762)
    target=tuple(a+b for a,b in zip(total_direct,reserve))
    totals=[(c[19],direct,False),(c[20],archive,False),(c[21],total_direct,False),(c[22],reserve,False),(c[23],target,True)]
    return '<details id="bvl-budget-breakdown"><summary id="bvl-budget-breakdown-heading">'+e(c[1])+'</summary><p>'+e(c[24])+'</p><p class="bvl-budget-table-hint">'+e(c[26])+'</p>'+table(c[1],c[2:6],rows)+table(c[16],(c[2],c[17],c[18]),totals)+'</details>'

def public_globe_motion_html(lang):
    from html import escape
    labels={'en': 'Pause globe animation', 'tr': 'Küre animasyonunu duraklat', 'ko': '지구본 애니메이션 일시 정지', 'fr': 'Mettre en pause l’animation du globe', 'zh': '暂停地球动画'}
    return '<button type="button" id="bvl-globe-pause" aria-pressed="false">'+escape(labels.get(lang,labels["en"]),quote=True)+'</button>'

def public_budget_html(lang, placement="banner"):
    from html import escape
    c=PUBLIC_BUDGET_COPY.get(lang,PUBLIC_BUDGET_COPY["en"])
    e=lambda v:escape(v,quote=True)
    if placement=="about":
        return '<section id="bvl-about-budget" aria-labelledby="bvl-about-budget-heading"><h2 id="bvl-about-budget-heading">'+e(c[7])+'</h2><p>'+e(c[8])+'</p><p><strong>'+e(c[0])+': '+e(c[1])+'</strong></p><p>'+e(c[2])+': '+e(c[3])+' · '+e(c[4])+': '+e(c[5])+'</p><p>'+e(c[9])+'</p><p>'+e(c[10])+'</p><p>'+e(c[11])+'</p><p>'+e(c[12])+'</p><p>'+e(PUBLIC_BUDGET_BREAKDOWN_COPY.get(lang,PUBLIC_BUDGET_BREAKDOWN_COPY['en'])[25])+'</p>'+public_budget_breakdown_html(lang)+'</section>'
    if placement!="banner":
        raise ValueError("unsupported budget placement")
    return '<section id="bvl-budget-counter" class="bvl-budget-counter" aria-label="'+e(c[7])+'"><div class="bvl-budget-target"><span>'+e(c[0])+'</span><strong>'+e(c[1])+'</strong><button type="button" id="bvl-budget-open" aria-controls="bvl-budget-breakdown">'+e(PUBLIC_BUDGET_BREAKDOWN_COPY.get(lang,PUBLIC_BUDGET_BREAKDOWN_COPY["en"])[0])+'</button></div><div class="bvl-budget-founder"><span>'+e(c[2])+'</span><strong>'+e(c[3])+'</strong><a href="https://www.cagdasinal.com.tr/" target="_blank" rel="noopener noreferrer">Çağdaş İNAL ↗</a></div><div class="bvl-budget-external"><strong>'+e(c[4])+': '+e(c[5])+'</strong><span>'+e(c[6])+'</span></div></section>'


PUBLIC_INFOGRAPHIC_COPY={'en': ('Research at a glance', 'Research overview · expand or collapse', 'Portrait infographic on the BVL research question, conceptual decision process, illustrative historical model tests and the two planned phases.', 'We created this overview with NotebookLM from public research materials. The conceptual diagrams are not measured decision thresholds. Historical tests are illustrative: TinyLlama returned no valid labels, so no accuracy is reported. Our second phase requires appropriate ethics review and participant consent. We aim for early completion in six months if conditions permit, within the primary nine-month plan. In the historical set of 24 fictional cases (72 responses), Qwen classified 11/24 correctly; SmolLM2 classified 8/24 correctly while returning MATCH every time; TinyLlama produced zero valid labels.'), 'tr': ('Araştırmaya Bir Bakış', 'Araştırma özeti · büyüt veya küçült', 'BVL araştırma sorusunu, kavramsal karar sürecini, geçmiş örnek model testlerini ve planlanan iki fazı gösteren dikey infografik.', 'Bu özeti kamuya açık araştırma materyallerimizden NotebookLM ile hazırladık. Kavramsal grafikler ölçülmüş karar eşikleri değildir. Geçmiş testler örnek niteliğindedir: TinyLlama hiç geçerli etiket üretmediği için doğruluk oranı vermiyoruz. İkinci fazımız uygun etik değerlendirme ve katılımcı onamı gerektiriyor. Dokuz aylık ana planımızı koşullar elverirse altı ayda tamamlamayı hedefliyoruz. 24 kurgusal vakadan oluşan geçmiş denemede (72 yanıt), Qwen 11/24 doğru sınıflandırdı; SmolLM2 her seferinde MATCH etiketi vererek 8/24 doğru sınıflandırdı; TinyLlama sıfır geçerli etiket üretti.'), 'ko': ('연구 한눈에 보기', '연구 개요 · 확대 또는 축소', 'BVL 연구 질문, 개념적 결정 과정, 예시용 과거 모델 시험 및 계획된 두 단계를 보여 주는 세로 인포그래픽.', '공개 연구 자료를 바탕으로 NotebookLM에서 이 개요를 만들었습니다. 개념도는 실제로 측정한 결정 임계값이 아닙니다. 과거 시험은 예시이며 TinyLlama는 유효한 레이블을 반환하지 않아 정확도를 보고하지 않습니다. 2단계에는 적절한 윤리 심의와 참여자 동의가 필요합니다. 기본 9개월 계획에서 여건이 허락하면 6개월 조기 완료를 목표로 합니다. 24개 가상 사례(총 72개 응답)의 과거 시험에서 Qwen은 11/24를 정확히 분류했고, SmolLM2는 항상 MATCH를 반환해 8/24를 정확히 분류했으며, TinyLlama의 유효 레이블은 0개였습니다.'), 'fr': ('La recherche en un coup d’œil', 'Présentation de la recherche · agrandir ou réduire', 'Infographie verticale présentant la question de recherche de BVL, le processus conceptuel de décision, des essais historiques illustratifs et les deux phases prévues.', 'Nous avons préparé cet aperçu avec NotebookLM à partir de ressources de recherche publiques. Les schémas conceptuels ne correspondent pas à des seuils de décision mesurés. Les essais historiques sont illustratifs : TinyLlama n’a produit aucune étiquette valide, donc nous ne publions pas de taux d’exactitude. Notre deuxième phase nécessite un examen éthique approprié et le consentement des participants. Nous visons un achèvement anticipé en six mois si les conditions le permettent, dans le cadre du programme de neuf mois. Dans l’essai historique de 24 cas fictifs (72 réponses), Qwen a correctement classé 11/24 cas ; SmolLM2, qui a toujours répondu MATCH, en a correctement classé 8/24 ; TinyLlama n’a produit aucune étiquette valide.'), 'zh': ('研究概览', '研究概览 · 展开或收起', '展示 BVL 研究问题、概念性决策过程、说明性历史模型测试和两个计划阶段的竖版信息图。', '我们使用公开研究材料，通过 NotebookLM 制作了这份概览。概念图不代表实际测得的决策阈值。历史测试仅作说明：TinyLlama 未输出有效标签，因此不报告其准确率。第二阶段需要适当的伦理审查和参与者知情同意。我们以九个月为主要计划，条件允许时力争六个月提前完成。 历史测试包含24个虚构案例（72次响应）：Qwen 正确分类11/24；SmolLM2 每次均返回 MATCH，正确分类8/24；TinyLlama 有效标签数为零。')}
PUBLIC_INFOGRAPHIC_SECONDARY_COPY={'en': ('Human–AI scrutiny · expand or collapse', 'Supplementary portrait infographic showing a conceptual balance between human scrutiny and AI evaluation, illustrative historical pilot results and the planned two research phases.', 'Supplementary illustration from publicly available project material, prepared with NotebookLM. The historical pilot can illustrate shared mistakes, not establish a general proof. SmolLM2 returned MATCH for every case. Our nine-month programme remains the primary plan; early six-month completion depends on conditions, and the human–AI study still requires ethics review and participant consent.'), 'tr': ('İnsan ve yapay zekâ · büyüt veya küçült', 'İnsan değerlendirmesi ile yapay zekâ değerlendirmesini kavramsal bir teraziyle gösteren, örnek geçmiş test sonuçlarını ve iki araştırma fazını içeren tamamlayıcı dikey infografik.', 'Kamuya açık proje materyallerimizden NotebookLM ile hazırladığımız tamamlayıcı görseldir. Geçmiş denememiz ortak hatalara örnek sunuyor; genellenebilir bir bilimsel ispat oluşturmuyor. SmolLM2 her vakada MATCH etiketi verdi. Dokuz aylık planımız esas; koşullar elverirse altı ayda tamamlamayı hedefliyoruz. İnsan ve yapay zekâ çalışmamız uygun etik değerlendirme ve katılımcı onamı gerektiriyor.'), 'ko': ('인간과 AI 검토 · 확대 또는 축소', '인간 검토와 AI 평가를 개념적 저울로 보여 주고, 예시용 과거 시험 결과와 계획된 두 연구 단계를 포함한 보충 세로 인포그래픽.', '공개 프로젝트 자료를 바탕으로 NotebookLM에서 만든 보충 그림입니다. 과거 시험은 공유 오류의 사례를 보여 줄 수 있지만 일반적인 증명이 아닙니다. SmolLM2는 모든 사례에 MATCH를 반환했습니다. 기본 계획은 9개월이며 여건에 따라 6개월 조기 완료를 목표로 하고, 인간-AI 연구에는 윤리 심의와 참여자 동의가 필요합니다.'), 'fr': ('Examen humains–IA · agrandir ou réduire', 'Infographie verticale complémentaire présentant une balance conceptuelle entre l’examen humain et l’évaluation par l’IA, des résultats historiques illustratifs et les deux phases prévues.', 'Illustration complémentaire préparée avec NotebookLM à partir de ressources publiques. Notre essai historique illustre des erreurs partagées ; il ne constitue pas une preuve généralisable. SmolLM2 a répondu MATCH pour chaque cas. Le programme de neuf mois reste notre plan principal ; un achèvement anticipé en six mois dépend des conditions, et l’étude humains–IA exige un examen éthique et le consentement des participants.'), 'zh': ('人类与人工智能审视 · 展开或收起', '补充竖版信息图，以概念性天平展示人工审视和人工智能评估，以及说明性历史测试结果和两个计划阶段。', '这是一份根据公开项目材料通过 NotebookLM 制作的补充图。历史测试能够举例说明共同错误，并非可推广的科学证明。SmolLM2 对每个案例均返回 MATCH。九个月仍是主要计划，条件允许时力争六个月提前完成；人类与人工智能研究仍需适当伦理审查及参与者知情同意。')}

def public_infographic_html(lang):
    from html import escape
    from pathlib import Path
    import base64
    c=PUBLIC_INFOGRAPHIC_COPY.get(lang,PUBLIC_INFOGRAPHIC_COPY["en"])
    other=PUBLIC_INFOGRAPHIC_SECONDARY_COPY.get(lang,PUBLIC_INFOGRAPHIC_SECONDARY_COPY["en"])
    e=lambda value:escape(str(value),quote=True)
    def render(filename,element_id,label,alt):
        try:
            asset=Path(__file__).with_name(filename).read_bytes()
        except FileNotFoundError:
            return ""
        image="data:image/webp;base64,"+base64.b64encode(asset).decode("ascii")
        return '<details class="bvl-infographic-detail" id="'+element_id+'"><summary><span>'+e(label)+'</span><img src="'+image+'" alt="'+e(alt)+'" width="1530" height="2720" loading="lazy" decoding="async"></summary></details>'
    primary=render("bvl-research-infographic.webp","bvl-infographic-detail",c[1],c[2])
    supplement=render("bvl-decision-scrutiny-infographic.webp","bvl-infographic-secondary-detail",other[0],other[1])
    if not primary or not supplement:
        return ""
    return '<section class="bvl-infographic" id="bvl-infographic" aria-labelledby="bvl-infographic-heading"><h2 id="bvl-infographic-heading">'+e(c[0])+'</h2><div class="bvl-infographic-grid">'+primary+supplement+'</div><p class="bvl-infographic-caption">'+e(c[3])+'</p><p class="bvl-infographic-caption">'+e(other[2])+'</p></section>'

PUBLIC_QUALITY_COPY={'en': ('Our software quality and test results', '27 December 2026 • Software engineering evidence, distinct from research model results.', 'Local synthetic parser fuzz test: Atheris 3.1.0 generated 3,291,929 parser executions in 61 seconds; no crash was reported. This bounded test is not an official public test report or proof that the software has no defects.', 'GitHub pull request #32: all seven checks passed. The main-branch offline checks and all three CodeQL analyses completed successfully.', 'Two independently reproduced 99-file source packages had identical bytes. GitHub’s native attestation records the signed source provenance.', 'Pull request #32', 'Offline CI', 'CodeQL analyses', 'Provenance workflow', 'Native attestation', 'Local fuzz test evidence', 'The public attestation subject digests match these values; independent CLI signature verification was not run.', 'Source ZIP SHA-256', 'Manifest SHA-256', 'Attested source commit'), 'tr': ('Yazılım kalitesi ve test sonuçlarımız', '27 Aralık 2026 • Yazılım geliştirme testlerimiz; araştırma modellerinin sonuçları değildir.', 'Atheris 3.1.0 ile yerel, sentetik ayrıştırıcı testinde 61 saniyede 3.291.929 çalışma gerçekleştirildi; herhangi bir çökme bildirilmedi. Bu sınırlı test, kamuya açık resmî test raporu veya yazılımda hiç hata olmadığının kanıtı değildir.', 'GitHub 32 numaralı değişiklik isteğindeki yedi kontrolün tamamı geçti. Ana daldaki çevrimdışı kontroller ve üç CodeQL analizi başarıyla tamamlandı.', 'Bağımsız olarak iki kez üretilen 99 dosyalık kaynak kodu paketleri bayt düzeyinde eşleşti. GitHub’ın kendi doğrulama kaydı imzalı kaynak kökenini belgeliyor.', '32 numaralı değişiklik isteği', 'Çevrimdışı CI', 'CodeQL analizleri', 'Kaynak doğrulama iş akışı', 'GitHub doğrulama kaydı', 'Yerel fuzz testi sonuçları', 'Kamuya açık doğrulama kaydındaki SHA-256 değerleri aşağıdaki değerlerle eşleşiyor. Bağımsız komut satırı imza doğrulaması yapılmadı.', 'Kaynak ZIP SHA-256', 'Manifest SHA-256', 'Doğrulama kaydındaki kaynak commit'), 'ko': ('소프트웨어 품질 및 테스트 결과', '2026년 12월 27일 • 소프트웨어 개발 테스트이며 연구 모델의 결과와는 다릅니다.', '로컬 합성 파서 퍼즈 테스트에서 Atheris 3.1.0으로 61초 동안 파서를 3,291,929회 실행했으며 충돌이 보고되지 않았습니다. 이 제한된 테스트는 공식 공개 테스트 보고서도, 소프트웨어에 결함이 없다는 증거도 아닙니다.', 'GitHub 풀 리퀘스트 #32의 검사 일곱 개가 모두 통과했습니다. 메인 브랜치의 오프라인 검사와 세 가지 CodeQL 분석도 성공적으로 완료되었습니다.', '독립적으로 두 번 생성한 99개 파일의 소스 패키지가 바이트 단위로 일치했습니다. GitHub의 자체 증명 기록은 서명된 소스 출처를 문서화합니다.', '풀 리퀘스트 #32', '오프라인 CI', 'CodeQL 분석', '출처 검증 워크플로', 'GitHub 증명 기록', '로컬 퍼즈 테스트 결과', '공개 증명 기록의 해시가 아래 값과 일치합니다. 독립적인 CLI 서명 검증은 실행하지 않았습니다.', '소스 ZIP SHA-256', '매니페스트 SHA-256', '증명된 소스 커밋'), 'fr': ('Qualité logicielle et résultats de nos tests', '27 décembre 2026 • Tests de développement logiciel, distincts des résultats des modèles étudiés.', 'Lors d’un test local de fuzzing synthétique de l’analyseur, Atheris 3.1.0 a généré 3 291 929 exécutions en 61 secondes ; aucun plantage n’a été signalé. Ce test limité ne constitue ni un rapport officiel public ni la preuve que le logiciel est exempt de défauts.', 'Les sept contrôles de la demande de fusion GitHub nº 32 ont réussi. Les contrôles hors ligne de la branche principale et les trois analyses CodeQL ont également réussi.', 'Deux archives de 99 fichiers sources reproduites indépendamment étaient identiques octet par octet. L’attestation native de GitHub documente la provenance signée des sources.', 'Demande de fusion nº 32', 'CI hors ligne', 'Analyses CodeQL', 'Flux de vérification de provenance', 'Attestation GitHub', 'Résultats du fuzzing local', 'Les empreintes de l’attestation publique correspondent aux valeurs ci-dessous. Une vérification indépendante de la signature en ligne de commande n’a pas été exécutée.', 'Archive ZIP source SHA-256', 'Manifeste SHA-256', 'Commit source attesté'), 'zh': ('软件质量与测试结果', '2026 年 12 月 27 日 • 软件工程测试，与研究模型结果不同。', '在本地合成解析器模糊测试中，Atheris 3.1.0 在 61 秒内生成了 3,291,929 次解析器执行，未报告崩溃。这项有限的测试不是官方公开测试报告，也不能证明软件不存在缺陷。', 'GitHub 第 32 号拉取请求的七项检查全部通过。主分支的离线检查和三项 CodeQL 分析也成功完成。', '独立复现的两个含 99 个文件的源码包逐字节一致。GitHub 原生证明记录记载了已签名的源码来源。', '第 32 号拉取请求', '离线 CI', 'CodeQL 分析', '来源验证工作流', 'GitHub 证明记录', '本地模糊测试证据', '公开证明记录中的摘要与以下值一致。没有执行独立命令行签名验证。', '源码 ZIP SHA-256', '清单 SHA-256', '证明的源码提交')}
PUBLIC_QUALITY_LINKS=(
"https://github.com/cagdasinalaof/bibliographic-verification-lab/pull/32",
"https://github.com/cagdasinalaof/bibliographic-verification-lab/actions/runs/52140273002",
"https://github.com/cagdasinalaof/bibliographic-verification-lab/actions/runs/52140272120",
"https://github.com/cagdasinalaof/bibliographic-verification-lab/actions/runs/52140517118",
"https://github.com/cagdasinalaof/bibliographic-verification-lab/attestations/87509393",
"https://github.com/cagdasinalaof/bibliographic-verification-lab/blob/main/FUZZ-TEST-EVIDENCE.md")
def public_quality_html(lang):
    from html import escape
    c=PUBLIC_QUALITY_COPY.get(lang,PUBLIC_QUALITY_COPY["en"])
    e=lambda x:escape(x,quote=True)
    links="".join('<li><a href="'+e(url)+'" target="_blank" rel="noopener noreferrer">'+e(label)+' ↗</a></li>' for url,label in zip(PUBLIC_QUALITY_LINKS,c[5:11]))
    return '<details id="bvl-quality-evidence"><summary>'+e(c[0])+'</summary><div class="bvl-quality-body"><p>'+e(c[1])+'</p><ul><li>'+e(c[2])+'</li><li>'+e(c[3])+'</li><li>'+e(c[4])+'</li></ul><ul class="bvl-quality-links">'+links+'</ul><p>'+e(c[11])+'</p><dl class="bvl-quality-digests"><dt>'+e(c[12])+'</dt><dd><code>8266cf49896dd2b0cec7bfb9f78829a3426009272e67bb24d49b902e4dfaafef</code></dd><dt>'+e(c[13])+'</dt><dd><code>611d577438ff5ee9b6b8011fc0c949e4b3016c8a3498beb42735788f99d9df80</code></dd><dt>'+e(c[14])+'</dt><dd><code>6ac51fab19d9da2602042c268a6144d04787ad7f</code> · 16:51:36 UTC</dd></dl></div></details>'


AUTHOR_MOTIVATION_COPY={'en': ('Why I started this research', 'A note from the researcher', 'I want to understand how dependent people are becoming on artificial intelligence today, and how justified that dependence is. AI can process data faster than we can. But is it processing that data correctly? Can it recognise that a decision which appears wrong today might lead to the right outcome five moves or five months later?', 'Think of a game of chess. A move that seems wrong at the time may be the right one when we consider the next ten moves. Something similar can happen in decisions influenced by economic conditions, market movements or the weather. AI may judge a decision to be wrong on the basis of the available data, while a human may reach a different conclusion through past experience and an understanding of changing circumstances. Of course, humans can be wrong too.', 'This is where my research begins. How justified and ethical is it to remove the human factor entirely and hand control over to AI? At what point should a human challenge an AI decision? And under what circumstances should AI question a human decision?'), 'tr': ('Bu araştırmaya neden başladım?', 'Araştırmacının notu', 'Günümüzde insanların yapay zekâya ne kadar bağımlı hâle geleceğini ve bu bağımlılığın ne kadar doğru olduğunu anlamak istiyorum. Yapay zekâ veriyi bizden daha hızlı işleyebiliyor. Peki doğru işleyebiliyor mu? Bugün yanlış görünen bir kararın beş hamle ya da beş ay sonra doğru bir sonuca ulaşabileceğini öngörebiliyor mu?', 'Bir satranç oyunu gibi düşünelim. O an yanlış görünen bir hamle, sonraki on hamleyi düşündüğümüzde doğru bir karar olabilir. Ekonomide, piyasa koşullarında veya hava koşullarına bağlı kararlarımızda da benzer bir durum söz konusu. Yapay zekâ mevcut veriler üzerinden bir kararı yanlış değerlendirebilirken, insan geçmiş deneyimlerinden ve değişen koşullardan hareketle farklı bir sonuca ulaşabilir. Elbette insan da yanılabilir.', 'Benim araştırmak istediğim nokta tam olarak burada başlıyor: İnsan faktörünü tamamen devreden çıkarıp kontrolü yapay zekâya bırakmak ne kadar doğru ve etik? İnsan, yapay zekânın kararına nerede dur demeli? Yapay zekâ da insanın hatalı kararını hangi koşullarda sorgulamalı?'), 'ko': ('이 연구를 시작한 이유', '연구자의 글', '오늘날 사람들이 인공지능에 얼마나 의존하게 되었는지, 그리고 그 의존이 얼마나 정당한지 이해하고 싶습니다. 인공지능은 우리보다 빠르게 데이터를 처리할 수 있습니다. 하지만 데이터를 올바르게 처리하고 있을까요? 오늘 잘못된 것처럼 보이는 결정이 다섯 수 또는 다섯 달 뒤에 올바른 결과로 이어질 가능성을 알아볼 수 있을까요?', '체스를 생각해 봅시다. 당장 잘못된 것처럼 보이는 수가 앞으로 열 수를 고려했을 때 올바른 수일 수 있습니다. 경제 상황, 시장의 움직임, 날씨의 영향을 받는 결정에서도 비슷한 일이 일어날 수 있습니다. 인공지능이 가용 데이터를 근거로 어떤 결정을 잘못됐다고 판단하는 반면, 사람은 과거의 경험과 변화하는 상황에 대한 이해를 바탕으로 다른 결론에 이를 수 있습니다. 물론 사람도 틀릴 수 있습니다.', '제 연구는 여기서 출발합니다. 인간의 요소를 완전히 없애고 인공지능에 통제권을 넘기는 것이 얼마나 정당하고 윤리적일까요? 사람은 어느 시점에 인공지능의 결정에 이의를 제기해야 할까요? 또 인공지능은 어떤 상황에서 사람의 결정에 의문을 제기해야 할까요?'), 'fr': ('Pourquoi j’ai entrepris cette recherche', 'Un mot du chercheur', 'Je souhaite comprendre à quel point les personnes deviennent dépendantes de l’intelligence artificielle aujourd’hui et dans quelle mesure cette dépendance est justifiée. L’IA peut traiter les données plus rapidement que nous. Mais les traite-t-elle correctement ? Peut-elle reconnaître qu’une décision qui paraît erronée aujourd’hui pourrait aboutir au bon résultat cinq coups ou cinq mois plus tard ?', 'Pensons à une partie d’échecs. Un coup qui semble mauvais sur le moment peut se révéler juste si l’on considère les dix coups suivants. Il peut en aller de même pour les décisions influencées par la conjoncture économique, les mouvements des marchés ou la météo. L’IA peut juger une décision erronée à partir des données disponibles, alors qu’une personne peut parvenir à une autre conclusion grâce à son expérience et à sa compréhension de l’évolution des circonstances. Bien entendu, les humains peuvent eux aussi se tromper.', 'C’est là que commence ma recherche. Dans quelle mesure est-il justifié et éthique d’écarter entièrement le facteur humain et de confier le contrôle à l’IA ? À quel moment une personne devrait-elle contester une décision de l’IA ? Et dans quelles circonstances l’IA devrait-elle remettre en question une décision humaine ?'), 'zh': ('我为什么开始这项研究', '研究者的话', '我想了解如今人们对人工智能的依赖程度，以及这种依赖在多大程度上是合理的。人工智能处理数据的速度比我们更快。但它是否正确地处理了这些数据？它能否意识到，今天看似错误的决定，可能在五步棋或五个月之后带来正确的结果？', '想象一局国际象棋。某一步棋当下看似错误，但如果考虑接下来的十步，它也许正是正确的一步。受到经济形势、市场变化或天气影响的决策中，也可能出现类似情况。人工智能可能根据现有数据判断某个决定是错误的，而人则可能凭借过去的经验以及对环境变化的理解得出不同的结论。当然，人也可能犯错。', '我的研究正是从这里开始。完全排除人的因素，把控制权交给人工智能，在多大程度上是合理且合乎伦理的？人应该在什么时候对人工智能的决定提出异议？人工智能又应该在什么情况下质疑人类的决定？')}
def public_author_motivation_html(lang):
    from html import escape
    c=AUTHOR_MOTIVATION_COPY.get(lang,AUTHOR_MOTIVATION_COPY["en"])
    e=lambda x:escape(x,quote=True)
    return '<section id="bvl-author-motivation" aria-labelledby="bvl-author-motivation-title"><h2 id="bvl-author-motivation-title">'+e(c[0])+'</h2><p class="bvl-author-note">'+e(c[1])+' · <a href="https://www.cagdasinal.com.tr/" target="_blank" rel="noopener noreferrer">Çağdaş İNAL</a></p>'+''.join('<p>'+e(x)+'</p>' for x in c[2:])+'</section>'


def project_pages_html(lang,member_key=None,part="all",suspended_key=None):
    from html import escape
    c=PROJECT_PAGES.get(lang,PROJECT_PAGES["en"])
    e=lambda v:escape("—" if v is None else str(v),quote=True)
    def table(headers,rows):
        return '<div class="bvl-archive-scroll" tabindex="0"><table><thead><tr>'+''.join('<th scope="col">'+e(x)+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+e(x)+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table></div>'
    links='<nav class="bvl-project-links"><a href="https://github.com/cagdasinalaof/bibliographic-verification-lab" target="_blank" rel="noopener noreferrer">'+e(c["source"])+' ↗</a><a href="https://manifund.org/projects/dynamic-decision-authority--phase-1-review-reliability-lab" target="_blank" rel="noopener noreferrer">'+e(c["fund"])+' ↗</a></nav>'
    discovery_labels={"en":("Research updates (RSS)","Sitemap","LLM overview", "Public research overview"),"tr":("Araştırma güncellemeleri (RSS)","Site haritası","LLM özeti", "Kamuya açık araştırma özeti"),"ko":("연구 업데이트 (RSS)","사이트맵","LLM 개요", "공개 연구 개요"),"fr":("Actualités de recherche (RSS)","Plan du site","Présentation LLM", "Présentation publique de la recherche"),"zh":("研究更新 (RSS)","站点地图","LLM 概览", "公开研究概览")}
    discovery_base="https://cagdasinal-bibliographic-verification-demo.hf.space/gradio_api/bvl-discovery/"
    discovery_links="".join('<a href="'+discovery_base+path+'" target="_blank" rel="noopener noreferrer">'+e(label)+' ↗</a>' for path,label in zip(("rss.xml","sitemap.xml","llms.txt","overview.html"),discovery_labels.get(lang,discovery_labels["en"])))
    links=links.replace("</nav>",discovery_links+"</nav>")
    def dialog(key,title,content):
        return '<section class="bvl-project-page" id="bvl-'+key+'-page" aria-labelledby="bvl-'+key+'-title"><div class="bvl-project-inner"><h1 id="bvl-'+key+'-title">'+e(title)+'</h1>'+content+links+'</div></section>'
    about_sections=['<section><h2>'+e(h)+'</h2><p>'+e(p)+'</p></section>' for h,p in zip(c["questions"],c["body"])]
    about=public_author_motivation_html(lang)+''.join(about_sections[:1])+public_infographic_html(lang)+public_quality_html(lang)+''.join(about_sections[1:])
    lock_title,lock_description=PROJECT_LOCK.get(lang,PROJECT_LOCK["en"])
    lock_html='<div class="bvl-project-lock"><strong>🔒 '+e(lock_title)+'</strong><p>'+e(lock_description)+'</p><div class="bvl-project-locked-preview" aria-hidden="true"><i></i><i></i><i></i></div></div>'
    result_rows=[(d,p+" · "+m,n,v,k,i) for d,p,m,n,v,k,i in ARCHIVED_RUNS]
    detail_rows=[(p,case,truth,pred,c["yes"] if ok else c["no"]) for p,case,truth,pred,ok in ARCHIVED_CASES]
    results='<p class="bvl-project-lede">'+e(c['rintro'])+'</p>'+table(c['rcols'],result_rows)+'<p>'+e(c['pair'])+'</p>'
    glossary_title,archive_note,glossary_pairs=METRIC_GLOSSARY_COPY.get(lang,METRIC_GLOSSARY_COPY["en"])
    results+='<p class="bvl-project-lede">'+e(archive_note)+'</p>'
    dataset_note,dataset_link={'en': ('This table retains the five historical summaries dated 26 December 2026. The public dataset also contains three later six-case functional smoke-test summaries dated 27 December (two completed, one quota failure unscored). These eight aggregate records are descriptive and are not a pooled accuracy score.', 'Public aggregate dataset ↗'), 'tr': ('Bu tablo 26 Aralık 2026 tarihli beş geçmiş özeti korur. Kamuya açık veri seti ayrıca 27 Aralık tarihli üç sonraki altı vakalık işlevsel deneme özetini içerir (ikisi tamamlandı, biri kota nedeniyle puanlanmadı). Bu sekiz toplulaştırılmış kayıt betimleyicidir; birleştirilmiş doğruluk skoru değildir.', 'Kamuya açık toplulaştırılmış veri seti ↗'), 'ko': ('이 표는 2026년 12월 26일의 기존 요약 다섯 건을 보존합니다. 공개 데이터셋에는 12월 27일의 후속 6개 사례 기능 점검 요약 세 건도 포함됩니다(두 건 완료, 한 건은 할당량 부족으로 미채점). 이 여덟 건의 집계 기록은 설명적이며 통합 정확도 점수가 아닙니다.', '공개 집계 데이터셋 ↗'), 'fr': ('Ce tableau conserve les cinq résumés historiques du 26 décembre 2026. Le jeu de données public contient également trois résumés d’essais fonctionnels ultérieurs à six cas du 27 décembre (deux achevés, un non noté pour cause de quota). Ces huit enregistrements agrégés sont descriptifs ; ils ne constituent pas un score d’exactitude global.', 'Jeu de données agrégées public ↗'), 'zh': ('此表保留 2026 年 12 月 26 日的五项历史摘要。公开数据集还包含 12 月 27 日三项后续六案例功能冒烟测试摘要（两项完成，一项因额度限制未评分）。这八项汇总记录具有描述性，不能合并为总体准确率。', '公开汇总数据集 ↗')}.get(lang,('This table retains the five historical summaries dated 26 December 2026. The public dataset also contains three later six-case functional smoke-test summaries dated 27 December (two completed, one quota failure unscored). These eight aggregate records are descriptive and are not a pooled accuracy score.','Public aggregate dataset ↗'))
    results+='<p class="bvl-project-lede" id="bvl-archive-coverage-note">'+e(dataset_note)+' <a href="https://huggingface.co/datasets/cagdasinal/bibliographic-verification-smoke-test-aggregates" target="_blank" rel="noopener noreferrer">'+e(dataset_link)+'</a></p>'
    if member_key:
        archive=json.dumps({"dataset":"public-synthetic-v1.0","status":"illustrative historical smoke tests; null=not separately verified","summary_columns":["date","provider","model","cases","valid_labels","correct","invalid_labels"],"summary":ARCHIVED_RUNS,"case_columns":["provider","case","reference","prediction","correct"],"provider_cases":ARCHIVED_CASES,"separate_repeat":ARCHIVED_REPEAT},ensure_ascii=False)
        results+='<h2>'+e(c["detail"])+'</h2>'+table(c["dcols"],detail_rows)+'<div class="bvl-project-links" data-member-archive="'+e(archive)+'"><button type="button" class="bvl-archive-download" data-format="csv">'+e(c["csv"])+'</button><button type="button" class="bvl-archive-download" data-format="json">'+e(c["json"])+'</button></div>'
    else: results+=lock_html
    results+='<p>'+e(c["rnote"])+'</p>'
    ds_copy=DATASET_COPY.get(lang,DATASET_COPY["en"])
    ds_content=dataset_manager_html(lang,member_key) if member_key else lock_html
    if suspended_key and not member_key:
        ds_content='<div data-member-suspended="'+e(suspended_key)+'" role="status">'+lock_html+'</div>'
    protocol_copy=PROTOCOL_COPY.get(lang,PROTOCOL_COPY["en"])
    protocol=''.join('<section><h2>'+e(protocol_copy[i])+'</h2><p>'+e(protocol_copy[i+1])+'</p></section>' for i in (2,4,6,8))
    protocol+='<section id="bvl-metrics-glossary" aria-labelledby="bvl-glossary-title"><h2 id="bvl-glossary-title">'+e(glossary_title)+'</h2><dl>'+''.join('<dt>'+e(term)+'</dt><dd>'+e(definition)+'</dd>' for term,definition in glossary_pairs)+'</dl></section><p>'+e(archive_note)+'</p>'
    filters='<div class="bvl-archive-filters"><label>'+e(protocol_copy[10])+'<select data-archive-date><option value="">'+e(protocol_copy[12])+'</option>'+''.join('<option>'+e(x)+'</option>' for x in sorted(set(r[0] for r in ARCHIVED_RUNS)))+'</select></label><label>'+e(protocol_copy[11])+'<select data-archive-model multiple size="3">'+''.join('<option>'+e(r[1]+" · "+r[2])+'</option>' for r in ARCHIVED_RUNS)+'</select></label><button type="button" data-archive-clear>'+e(protocol_copy[13])+'</button><p role="status" data-archive-empty hidden>'+e(protocol_copy[14])+'</p></div>'
    results=results.replace('<div class="bvl-archive-scroll"',filters+'<div data-archive-summary class="bvl-archive-scroll"',1)
    support_copy={'en': {'menu': 'Research Support',
            'title': 'Support & Transparency',
            'date': 'Status snapshot · 29 December 2026',
            'founder': 'Founder and research contribution',
            'budget': 'Personal research budget allocated',
            'budget_note': 'US$3,000 allocated by the founder. This is a personal budget, not expenditure, an '
                           'external grant or a donation.',
            'confirmed': 'External research support',
            'zero': ('No external funding or project-specific research API/GPU credits have been received yet. Publicly available '
                     'free usage quotas should not be treated as project-specific sponsorship.'),
            'status': 'Applications and communication status',
            'disclaimer': ('The following entries summarise our recorded applications and communications as of the date shown. Unless '
                           'explicitly stated, they do not imply an award, endorsement or funding decision. Status may change.'),
            'rows': ['Application received / under review',
                     'Invitation or application route',
                     'Further details requested',
                     'Referral to an internal research team',
                     'Acknowledgement / support ticket',
                     'Referral to sales team',
                     'Rejected applications',
                     'Relevant programme closed',
                     'Contact route inactive or not completed',
                     'Enquiry sent; no reply received yet.',
                     'Delivery failed',
                     'Fundraising page / agreement',
                     'Confirmed support'],
            'fund': 'Public fundraising',
            'fundbody': 'We are at the fundraising page and agreement stage. This does not mean that we have been awarded a grant or received any payment. Visit our public Manifund page for the current total.',
            'links': 'Public programme links',
            'note': 'We share a selection of our recorded application and contact statuses, not the full list of contacts. We do not publish private correspondence.',
            'history': 'Research history: six months',
            'development': 'Active software development: ongoing for approximately one week',
            'measured': 'Recorded development sessions',
            'measured_note': 'We will report active session time from the recorded start date. We do not convert previous development periods into working hours; we do not yet have an approved measured total.',
            'coverage': 'Provider and model coverage',
            'model_notverified': 'Officially documented model, but access and testing for this project are not '
                                 'verified by this listing.',
            'no_model': 'We have not identified a specific model for this entry.',
            'inactive': 'Contact route inactive or not completed',
            'source': 'Source: project communication records, status snapshot 29 Dec 2026.',
            'source_link': 'Public source ↗',
            'model_link': 'Model catalogue ↗',
            'amount_unknown': 'Support amount: not yet known',
            'brand_note': ('Names and official marks identify the organisations only; they do not signify partnership, endorsement or '
                           'sponsorship. All trademarks belong to their respective owners.'),
            'brand_id': 'Brand identification',
            'no_reply': 'Enquiry sent; no reply received yet.',
            'failed': 'Delivery failed',
            'agreement': 'Fundraising page / agreement',
            'awarded': 'Confirmed support',
            'no_reply_reason': 'We sent an enquiry; we have no record confirming delivery or a reply.',
            'failed_reason': 'The original delivery failed; this is not a refusal.',
            'agreement_reason': 'We are at the fundraising page and agreement stage. This does not mean that we have been awarded a grant or received any payment.',
            'named_family': 'Model or family named in the outreach (not a verified model revision):',
            'award_na': 'We have not received a grant or credit allocation through this route.',
            'support_research': 'Support the Research',
            'financial': 'Financial support',
            'financial_copy': 'Manifund · public project fundraising',
            'technical': 'Technical contribution',
            'technical_copy': 'GitHub discussions · feedback and code collaboration',
            'collab': 'Research collaboration',
            'collab_copy': 'Official website · research contact and collaboration',
            'record_date': 'Record date (TRT)',
            'record_unknown': 'Recorded status; amount not established.',
            'private_note': 'We do not publish private correspondence or contact addresses.',
            'reasons': ['Application recorded; no award decision confirmed.',
                        'Invitation or research channel only; selection and allocation not confirmed.',
                        'Additional model, token estimate and timing information requested for consideration; no credit confirmed.',
                        'Request referred to relevant review team; no confirmed decision.',
                        'Receipt or support ticket acknowledged; allocation not confirmed.',
                        'Referred to sales; the contacted support channel did not make a complimentary allocation decision.',
                        'Reason for declining: the automated support reply said individual projects could not receive complimentary API credits or sponsorship through this channel. This was not a human grant decision.',
                        'Reply stated that the relevant Open Source Credits programme closed; not a claim about other programmes.',
                        'Mailbox not monitored; alternate channel not pursued. Not a rejection.',
                        'We sent an enquiry; we have no record confirming delivery or a reply.',
                        'The original delivery failed; this is not a refusal.',
                        'We are at the fundraising page and agreement stage. This does not mean that we have been awarded a grant or received any payment.',
                        'Recorded status; amount not established.']},
     'tr': {'menu': 'Araştırma Desteği',
            'title': 'Destek ve Şeffaflık',
            'date': 'Durum kaydı · 29 Aralık 2026',
            'founder': 'Kurucu ve araştırma katkısı',
            'budget': 'Araştırma için ayrılan kişisel bütçe',
            'budget_note': 'Kurucu tarafından ayrılan 3.000 ABD doları. Bu tutar kişisel bütçedir; gerçekleşmiş '
                           'harcama, dış hibe veya bağış değildir.',
            'confirmed': 'Dış araştırma desteği',
            'zero': ('Henüz dışarıdan destek alınmadı. Herkese açık ücretsiz kullanım kotaları, projeye özel sponsorluk olarak '
                     'değerlendirilmemelidir.'),
            'status': 'Başvurular ve iletişim',
            'disclaimer': ('Aşağıdaki kartlar, belirtilen tarih itibarıyla başvurularımızın ve iletişimimizin durumunu gösteriyor. Açıkça '
                           'belirtilmedikçe bir destek kararı, onay veya sponsorluk anlamına gelmez. Durumlar zaman içinde değişebilir.'),
            'rows': ['Başvuru alındı / inceleniyor',
                     'Davet veya başvuru yolu',
                     'Ek bilgi istendi',
                     'Araştırma ekibine yönlendirildi',
                     'Alındı bildirimi / destek kaydı',
                     'Satış ekibine yönlendirildi',
                     'Reddedilen Başvurular',
                     'İlgili program kapalı',
                     'İletişim kanalı etkin değil veya başvuru tamamlanmadı',
                     'Talep gönderildi. Henüz yanıt alınamamıştır.',
                     'E-posta teslim edilemedi',
                     'Fon sayfası / sözleşme',
                     'Alınan destek'],
            'fund': 'Kamuya açık fon çağrısı',
            'fundbody': ('Fon sayfası ve sözleşme aşamasındayız. Bu, hibeyi kazandığımız veya ödeme aldığımız anlamına gelmez. Güncel tutarı Manifund proje sayfamızdan takip edebilirsiniz.'),
            'links': 'Kamuya açık program bağlantıları',
            'note': ('Başvuru ve iletişim kayıtlarımızdan bir seçki paylaşıyoruz; tüm temaslarımız bu listede yer almıyor. Özel yazışmalarımızı yayımlamıyoruz.'),
            'history': 'Araştırma geçmişi: altı ay',
            'development': 'Aktif yazılım geliştirme: yaklaşık bir haftadır devam ediyor',
            'measured': 'Ölçülen geliştirme oturumları',
            'measured_note': 'Aktif geliştirme oturumlarının süresini kayıt başlangıcından itibaren paylaşacağız. Önceki geliştirme dönemlerini çalışma saatine çevirmiyoruz; henüz onaylanmış bir ölçüm toplamımız yok.',
            'coverage': 'Sağlayıcı ve model kapsamı',
            'model_notverified': 'Model, kurumun resmî belgelerinde yer alıyor. Projemizin modele eriştiği veya modeli test ettiği anlamına gelmez.',
            'no_model': 'Bu kayıt için henüz belirli bir model tespit etmedik.',
            'inactive': 'İletişim kanalı etkin değil veya tamamlanmadı',
            'source': 'Kaynak: proje iletişim kayıtları, 29 Aralık 2026 durum kaydı.',
            'source_link': 'Kamuya açık kaynak ↗',
            'model_link': 'Model kataloğu ↗',
            'amount_unknown': 'Destek tutarı: henüz belli değil',
            'brand_note': ('Kurum adları ve resmî logolar yalnızca kurumları tanıtmak amacıyla kullanılmıştır; iş birliği, onay veya '
                           'sponsorluk anlamına gelmez. Ticari markalar ilgili sahiplerine aittir.'),
            'brand_id': 'Kurum tanıtımı',
            'no_reply': 'Talep gönderildi. Henüz yanıt alınamamıştır.',
            'failed': 'Teslimat başarısız',
            'agreement': 'Fon sayfası / sözleşme',
            'awarded': 'Doğrulanmış destek',
            'no_reply_reason': 'Talebimizi gönderdik; teslim edildiğine veya yanıt aldığımıza dair henüz bir kaydımız yok.',
            'failed_reason': 'İlk kanal teslim edemedi; bu bir ret değildir.',
            'agreement_reason': 'Fon sayfası ve sözleşme aşamasındayız. Bu, hibeyi kazandığımız veya ödeme aldığımız anlamına gelmez.',
            'named_family': 'İletişimde adı geçen model veya aile (doğrulanmış model sürümü değil):',
            'award_na': 'Bu kanaldan henüz hibe veya kredi almadık.',
            'support_research': 'Araştırmaya Destek Olun',
            'financial': 'Finansal destek',
            'financial_copy': 'Manifund · kamuya açık proje fonlaması',
            'technical': 'Teknik katkı',
            'technical_copy': 'GitHub Discussions · geri bildirim ve kod iş birliği',
            'collab': 'Araştırma iş birliği',
            'collab_copy': 'Resmî site · araştırma iletişimi ve iş birliği',
            'record_date': 'Kayıt tarihi (TSİ)',
            'record_unknown': 'Durum kaydı; tutar kesinleşmedi.',
            'private_note': 'Özel yazışmalarımızı ve iletişim adreslerini yayımlamıyoruz.',
            'reasons': ['Başvuru kayda alındı; henüz bir hibe kararı bildirilmedi.',
                        'Davet veya araştırma başvuru yolu bildirildi; seçilme veya kredi tahsisi henüz kesinleşmedi.',
                        'Değerlendirme için model seçimi, tahmini token miktarı ve takvim istendi; henüz kredi onayı yok.',
                        'Talep inceleme ekibine yönlendirildi; henüz karar bildirilmedi.',
                        'Talep alındı veya destek kaydı açıldı; henüz kredi tahsisi bildirilmedi.',
                        'Satış ekibine yönlendirildi; bu kanaldan ücretsiz tahsis kararı çıkmadı.',
                        'Reddetme gerekçesi: otomatik destek yanıtında, bireysel projelere bu kanal üzerinden ücretsiz API kredisi veya sponsorluk sunulmadığı bildirildi. Bu, bir kişinin verdiği hibe kararı değildir.',
                        'Gelen yanıta göre ilgili Open Source Credits programı kapatıldı. Bu durum diğer programlar hakkında bilgi '
                        'vermez.',
                        'E-posta kutusu takip edilmiyor; alternatif kanal kullanılmadı. Bu bir ret değildir.',
                        'Talebimizi gönderdik; teslim edildiğine veya yanıt aldığımıza dair henüz bir kaydımız yok.',
                        'İlk kanala gönderilen e-posta teslim edilemedi. Bu bir ret değildir.',
                        'Fon sayfası ve sözleşme aşamasındayız. Bu, hibeyi kazandığımız veya ödeme aldığımız anlamına gelmez.',
                        'Alınan destek kaydı; tutar henüz belli değil.']},
     'ko': {'menu': '연구 지원',
            'title': '지원 및 투명성',
            'date': '현황 기록 · 2026년 12월 29일',
            'founder': '설립자 및 연구 기여',
            'budget': '개인 연구 예산 배정',
            'budget_note': '설립자가 미화 3,000달러를 배정했습니다. 개인 예산이며 지출, 외부 보조금 또는 기부금이 아닙니다.',
            'confirmed': '외부 연구 지원',
            'zero': '아직 외부 연구비나 프로젝트에 별도로 제공되는 연구용 API/GPU 크레딧을 받지 못했습니다. 누구나 이용할 수 있는 무료 사용량은 이 프로젝트만을 위한 후원으로 간주하지 않습니다.',
            'status': '신청 및 연락 현황',
            'disclaimer': '아래 내용은 표시된 날짜를 기준으로 기록된 신청 및 연락 현황을 보여 줍니다. 별도로 명시하지 않는 한 지원 결정, 승인 또는 후원을 의미하지 않으며 현황은 변경될 수 있습니다.',
            'rows': ['신청 접수 / 검토 중',
                     '초대 또는 신청 경로',
                     '추가 정보 요청',
                     '내부 연구팀에 전달',
                     '접수 확인 / 지원 티켓',
                     '영업팀으로 안내',
                     '거절된 신청',
                     '관련 프로그램 종료',
                     '연락 경로가 비활성 또는 미완료',
                     '문의 발송, 아직 답변을 받지 못했습니다.',
                     '전달 실패',
                     '모금 페이지 / 계약',
                     '확인된 지원'],
            'fund': '공개 모금',
            'fundbody': '현재 모금 페이지와 약정 단계에 있습니다. 이는 연구 지원금이 확정되었거나 지급되었다는 의미가 아닙니다. 현재 모금액은 공개 Manifund 프로젝트 페이지에서 확인하실 수 있습니다.',
            'links': '공개 프로그램 링크',
            'note': '신청 및 연락 기록의 일부를 공유하며, 모든 연락처를 포함하는 목록은 아닙니다. 비공개 서신은 공개하지 않습니다.',
            'history': '연구 이력: 6개월',
            'development': '적극적인 소프트웨어 개발: 약 일주일 전부터 진행 중',
            'measured': '기록된 개발 세션',
            'measured_note': '기록 시작일부터 실제 개발 세션 시간을 공개할 예정입니다. 이전 개발 기간을 근무 시간으로 환산하지 않으며, 아직 승인된 측정 총계는 없습니다.',
            'coverage': '제공업체 및 모델 범위',
            'model_notverified': '공식 문서에 등록된 모델이나 이 목록은 프로젝트의 접근 또는 시험을 확인하지 않습니다.',
            'no_model': '이 항목의 특정 모델은 아직 확인하지 못했습니다.',
            'inactive': '연락 경로가 비활성 또는 미완료',
            'source': '출처: 프로젝트 연락 기록, 2026년 12월 29일 현황.',
            'source_link': '공개 출처 ↗',
            'model_link': '모델 카탈로그 ↗',
            'amount_unknown': '지원 금액: 아직 미정',
            'brand_note': '기관명과 공식 로고는 해당 기관을 식별하기 위해서만 사용됩니다. 제휴, 승인 또는 후원을 의미하지 않습니다. 모든 상표는 각 권리자에게 속합니다.',
            'brand_id': '브랜드 식별',
            'no_reply': '문의 발송, 아직 답변을 받지 못했습니다.',
            'failed': '전달 실패',
            'agreement': '모금 페이지 / 계약',
            'awarded': '확인된 지원',
            'no_reply_reason': '문의는 보냈지만, 전달이나 답변을 확인할 수 있는 기록은 아직 없습니다.',
            'failed_reason': '기존 채널의 전달 실패이며 거절이 아닙니다.',
            'agreement_reason': '현재 모금 페이지와 약정 단계에 있습니다. 이는 연구 지원금이 확정되었거나 지급되었다는 의미가 아닙니다.',
            'named_family': '문의에 명시된 모델 또는 계열(검증된 모델 버전 아님):',
            'award_na': '이 경로를 통해 아직 지원금이나 크레딧을 받지 않았습니다.',
            'support_research': '연구 지원하기',
            'financial': '재정 지원',
            'financial_copy': 'Manifund · 공개 연구 모금',
            'technical': '기술적 기여',
            'technical_copy': 'GitHub 토론 · 피드백과 코드 협업',
            'collab': '연구 협력',
            'collab_copy': '공식 웹사이트 · 연구 연락 및 협력',
            'record_date': '기록 날짜 (튀르키예 시간)',
            'record_unknown': '현황 기록이며 금액은 확정되지 않았습니다.',
            'private_note': '비공개 서신 및 연락처 주소는 공개하지 않습니다.',
            'reasons': ['신청 기록; 지원 결정 미확인.',
                        '초대 또는 연구 신청 경로이며 선정과 배정은 미확인입니다.',
                        '검토를 위해 모델, 토큰 추정치 및 일정이 요청됐으며 크레딧은 미확인입니다.',
                        '관련 검토팀에 전달됐으며 결정은 미확인입니다.',
                        '접수 또는 지원 티켓을 확인했으며 배정은 미확인입니다.',
                        '영업팀으로 안내됐으며 연락한 지원 채널에서 무료 배정 결정은 없었습니다.',
                        '거절 사유: 자동 지원 답변에서 이 경로를 통해 개인 프로젝트에 무료 API 크레딧 또는 후원을 제공할 수 없다고 안내했습니다. 사람이 내린 연구비 결정은 아닙니다.',
                        '답변에 따르면 관련 Open Source Credits 프로그램은 종료됐으며 다른 프로그램에 대한 주장이 아닙니다.',
                        '메일함은 모니터링되지 않고 대체 경로는 이용하지 않았습니다. 거절이 아닙니다.',
                        '문의는 보냈지만, 전달이나 답변을 확인할 수 있는 기록은 아직 없습니다.',
                        '기존 채널의 전달 실패이며 거절이 아닙니다.',
                        '현재 모금 페이지와 약정 단계에 있습니다. 이는 연구 지원금이 확정되었거나 지급되었다는 의미가 아닙니다.',
                        '현황 기록이며 금액은 확정되지 않았습니다.']},
     'fr': {'menu': 'Soutien à la recherche',
            'title': 'Soutien et transparence',
            'date': 'État des lieux · 29 décembre 2026',
            'founder': 'Fondateur et contribution à la recherche',
            'budget': 'Budget personnel affecté à la recherche',
            'budget_note': '3 000 USD affectés par le fondateur. Il s’agit d’un budget personnel, et non de dépenses '
                           'réalisées, d’une subvention externe ou d’un don.',
            'confirmed': 'Soutien externe à la recherche',
            'zero': ('Aucun financement externe ni crédit API/GPU réservé à ce projet de recherche n’a encore été reçu. Les quotas '
                     'gratuits accessibles à tous ne doivent pas être assimilés à un parrainage propre au projet.'),
            'status': 'État des candidatures et des échanges',
            'disclaimer': ('Les fiches ci-dessous présentent les demandes et échanges enregistrés à la date indiquée. Sauf mention '
                           'expresse, ils n’impliquent ni décision de financement, ni approbation, ni parrainage. La situation peut '
                           'évoluer.'),
            'rows': ['Candidature reçue / en cours d’examen',
                     'Invitation ou voie de candidature',
                     'Informations complémentaires demandées',
                     'Transmission à l’équipe de recherche interne',
                     'Accusé de réception / ticket de support',
                     'Orientation vers l’équipe commerciale',
                     'Demandes refusées',
                     'Programme concerné fermé',
                     'Canal de contact inactif ou démarche non achevée',
                     'Demande envoyée ; aucune réponse reçue à ce jour.',
                     'Échec de transmission',
                     'Page de collecte / accord',
                     'Soutien confirmé'],
            'fund': 'Collecte de fonds publique',
            'fundbody': 'Nous en sommes à l’étape de la page de collecte et de l’accord. Cela ne signifie pas que nous avons obtenu une subvention ou reçu un paiement. Vous pouvez consulter notre page publique Manifund pour connaître le montant actuel.',
            'links': 'Liens publics des programmes',
            'note': 'Nous partageons une sélection de nos démarches et échanges enregistrés, et non la liste complète de nos contacts. Nous ne publions pas de correspondance privée.',
            'history': 'Historique de recherche : six mois',
            'development': 'Développement logiciel actif : en cours depuis environ une semaine',
            'measured': 'Sessions de développement mesurées',
            'measured_note': 'Nous publierons les durées des sessions de développement à partir de la date de début des enregistrements. Nous ne convertissons pas les périodes antérieures en heures de travail et n’avons pas encore de total mesuré validé.',
            'coverage': 'Fournisseurs et modèles',
            'model_notverified': 'Modèle officiellement documenté ; cette mention ne confirme ni l’accès au projet ni '
                                 'son évaluation.',
            'no_model': 'Nous n’avons pas encore identifié de modèle précis pour cette entrée.',
            'inactive': 'Canal de contact inactif ou démarche non achevée',
            'source': 'Source : registre des communications du projet, état au 29 décembre 2026.',
            'source_link': 'Source publique ↗',
            'model_link': 'Catalogue des modèles ↗',
            'amount_unknown': 'Montant du soutien : pas encore connu',
            'brand_note': ('Les noms et marques officiels servent uniquement à identifier les organismes. Ils n’impliquent ni partenariat, '
                           'ni approbation, ni parrainage. Les marques appartiennent à leurs titulaires respectifs.'),
            'brand_id': 'Identification de marque',
            'no_reply': 'Demande envoyée ; aucune réponse reçue à ce jour.',
            'failed': 'Échec de transmission',
            'agreement': 'Page de collecte / accord',
            'awarded': 'Soutien confirmé',
            'no_reply_reason': 'Nous avons envoyé la demande, mais n’avons pas de trace confirmant sa remise ou une réponse.',
            'failed_reason': 'La transmission initiale a échoué ; ce n’est pas un refus.',
            'agreement_reason': 'Nous en sommes à l’étape de la page de collecte et de l’accord. Cela ne signifie pas que nous avons obtenu une subvention ou reçu un paiement.',
            'named_family': 'Modèle ou famille cité dans la demande (pas une révision vérifiée) :',
            'award_na': 'Nous n’avons encore reçu ni subvention ni crédits par cette voie.',
            'support_research': 'Soutenir la recherche',
            'financial': 'Soutien financier',
            'financial_copy': 'Manifund · collecte publique du projet',
            'technical': 'Contribution technique',
            'technical_copy': 'GitHub Discussions · retours et collaboration sur le code',
            'collab': 'Collaboration scientifique',
            'collab_copy': 'Site officiel · contact et collaboration scientifique',
            'record_date': 'Date du relevé (heure de Türkiye)',
            'record_unknown': 'Statut enregistré ; montant non établi.',
            'private_note': 'Nous ne publions ni correspondance privée ni adresses de contact.',
            'reasons': ['Candidature enregistrée ; aucune décision d’octroi confirmée.',
                        'Invitation ou voie de recherche uniquement ; sélection et attribution non confirmées.',
                        'Modèles, volume estimé de jetons et calendrier demandés pour examen ; aucun crédit confirmé.',
                        'Demande transmise à l’équipe compétente ; décision non confirmée.',
                        'Réception ou ticket confirmé ; attribution non confirmée.',
                        'Orientation vers l’équipe commerciale ; le support contacté n’a pas statué sur une attribution gratuite.',
                        'Motif du refus : la réponse automatique du support indique que cette voie ne propose pas de crédits API gratuits ni de parrainage aux projets individuels. Il ne s’agit pas d’une décision de subvention prise par une personne.',
                        'La réponse indique la fermeture du programme Open Source Credits concerné ; aucune affirmation sur les autres '
                        'programmes.',
                        'Boîte non surveillée ; autre voie non poursuivie. Ce n’est pas un refus.',
                        'Nous avons envoyé la demande, mais n’avons pas de trace confirmant sa remise ou une réponse.',
                        'La transmission initiale a échoué ; ce n’est pas un refus.',
                        'Nous en sommes à l’étape de la page de collecte et de l’accord. Cela ne signifie pas que nous avons obtenu une subvention ou reçu un paiement.',
                        'Statut enregistré ; montant non établi.']},
     'zh': {'menu': '研究支持',
            'title': '支持与透明度',
            'date': '状态记录 · 2026 年 12 月 29 日',
            'founder': '创始人与研究贡献',
            'budget': '个人研究预算分配',
            'budget_note': '创始人已分配 3,000 美元个人研究预算。这不是已发生的支出、外部资助或捐赠。',
            'confirmed': '外部研究支持',
            'zero': '目前尚未收到外部研究资金或专门为本项目提供的研究 API/GPU 额度。面向所有用户的免费使用额度不应视为本项目的专属赞助。',
            'status': '申请及沟通状态',
            'disclaimer': '以下卡片展示截至所列日期记录的申请和沟通情况。除非明确说明，否则不代表资助决定、认可或赞助；状态可能变化。',
            'rows': ['申请已收到／审核中',
                     '邀请或申请渠道',
                     '请求补充信息',
                     '转交内部研究团队',
                     '确认收到／支持工单',
                     '转介销售团队',
                     '被拒绝的申请',
                     '相关项目已关闭',
                     '联系渠道未启用或流程未完成',
                     '已发送询问，尚未收到回复。',
                     '投递失败',
                     '筹资页面／协议',
                     '已确认的支持'],
            'fund': '公开筹资',
            'fundbody': '我们目前处于募资页面和协议阶段。这并不意味着我们已获得资助或收到款项。 您可以在我们的公开 Manifund 项目页面查看当前金额。',
            'links': '公开项目链接',
            'note': '我们分享部分已记录的申请与沟通状态，而非全部联系记录。我们不会公布私人通信。',
            'history': '研究历程：六个月',
            'development': '软件积极开发：已持续约一周',
            'measured': '已记录的开发会话',
            'measured_note': '我们将从记录开始之日起报告实际开发会话时长。我们不会将以往的开发周期折算为工作时间，目前尚无经批准的测量总时长。',
            'coverage': '提供方与模型覆盖范围',
            'model_notverified': '官方文档列出的模型；本记录并不确认该项目获得访问权限或完成测试。',
            'no_model': '我们尚未为此记录确认具体模型。',
            'inactive': '联系渠道未启用或流程未完成',
            'source': '来源：项目沟通记录，2026 年 12 月 29 日状态。',
            'source_link': '公开来源 ↗',
            'model_link': '模型目录 ↗',
            'amount_unknown': '支持金额：尚未确定',
            'brand_note': '机构名称和官方标志仅用于识别机构，不代表合作、认可或赞助。所有商标归其各自权利人所有。',
            'brand_id': '品牌识别',
            'no_reply': '已发送询问，尚未收到回复。',
            'failed': '投递失败',
            'agreement': '筹资页面／协议',
            'awarded': '已确认的支持',
            'no_reply_reason': '我们已发送询问，但尚无记录确认送达或收到回复。',
            'failed_reason': '原渠道投递失败；这并非拒绝。',
            'agreement_reason': '我们目前处于募资页面和协议阶段。这并不意味着我们已获得资助或收到款项。',
            'named_family': '询问中提及的模型或系列（并非已核实的模型版本）：',
            'award_na': '我们尚未通过该渠道获得资助或额度。',
            'support_research': '支持本研究',
            'financial': '资金支持',
            'financial_copy': 'Manifund · 公开项目筹资',
            'technical': '技术贡献',
            'technical_copy': 'GitHub Discussions · 反馈与代码协作',
            'collab': '研究合作',
            'collab_copy': '官方网站 · 研究联系与合作',
            'record_date': '记录日期（土耳其时间）',
            'record_unknown': '已记录状态；金额尚未确定。',
            'private_note': '我们不公布私人通信或联系地址。',
            'reasons': ['申请已记录；未确认资助决定。',
                        '仅为邀请或研究申请渠道；未确认入选或分配额度。',
                        '为审查请求补充模型、预计 token 量和时间安排；未确认额度。',
                        '请求转交相关审查团队；未确认决定。',
                        '确认收到或支持工单；未确认额度。',
                        '转介销售团队；所联系的支持渠道未作免费额度决定。',
                        '拒绝原因：自动支持回复告知，此渠道无法向个人项目提供免费 API 额度或赞助。这并非人工资助决定。',
                        '回复称相关 Open Source Credits 项目已关闭；不涉及其他项目。',
                        '邮箱无人监控；未继续使用替代渠道。不是拒绝。',
                        '我们已发送询问，但尚无记录确认送达或收到回复。',
                        '原渠道投递失败；这并非拒绝。',
                        '我们目前处于募资页面和协议阶段。这并不意味着我们已获得资助或收到款项。',
                        '已记录状态；金额尚未确定。']}}
    support_budget_copy={'en': ('Founder’s initial allocated budget', 'So far, we have allocated US$3,000 from our own resources.', 'Expanded programme target (V1.3)', 'US$122,800.01', 'We would need additional co-funding to deliver the expanded programme.', 'Phase 1 — AI only: the target is 150 fictional cases; these tests have not yet been run.', 'Phase 2 — human–AI: subject to appropriate ethics review, participant consent, staffing and funding.'), 'tr': ('Kurucunun ayırdığı başlangıç bütçesi', 'Şu ana kadar kendi kaynaklarımızdan 3.000 ABD doları ayırdık.', 'Genişletilmiş program hedefi (V1.3)', '122.800,01 ABD doları', 'Genişletilmiş programı gerçekleştirebilmek için ek finansmana ihtiyacımız var.', 'Faz 1 — yalnızca yapay zekâ: hedef 150 kurgusal vaka; bu testler henüz yapılmadı.', 'Faz 2 — insan ve yapay zekâ: uygun etik değerlendirme, katılımcı onamı, ekip ve finansman koşullarına bağlıdır.'), 'ko': ('설립자가 배정한 초기 예산', '지금까지 자체 자금으로 3,000달러를 배정했습니다.', '확장 연구 프로그램 목표 (V1.3)', '122,800.01달러', '확장 프로그램을 진행하려면 추가 공동 자금이 필요합니다.', '1단계 — AI만 참여: 가상의 사례 150건을 목표로 하며 아직 해당 실험을 실시하지 않았습니다.', '2단계 — 인간과 AI: 적절한 윤리 심의, 참여자의 동의, 인력 및 연구비 확보가 전제됩니다.'), 'fr': ('Budget initial alloué par le fondateur', 'Jusqu’à présent, nous avons alloué 3 000 USD de nos propres ressources.', 'Objectif du programme élargi (V1.3)', '122 800,01 USD', 'Pour réaliser le programme élargi, nous aurions besoin de cofinancements supplémentaires.', 'Phase 1 — IA seule : objectif de 150 cas fictifs ; ces tests n’ont pas encore été réalisés.', 'Phase 2 — humains et IA : sous réserve d’un examen éthique approprié, du consentement des participants, des effectifs et du financement.'), 'zh': ('创始人划拨的初始预算', '目前我们已从自有资源中划拨 3,000 美元。', '扩展研究计划目标 (V1.3)', '122,800.01 美元', '要完成扩展研究计划，还需要额外共同资助。', '第一阶段 — 仅人工智能：目标为 150 个虚构案例；这些测试尚未开展。', '第二阶段 — 人类与人工智能：须具备适当的伦理审查、参与者知情同意、人员和资金条件。')}
    support=support_copy.get(lang,support_copy["en"])
    support["measured_note"]={"en":"Recording began 27 December 2026. The cumulative approved recorded duration has not yet been verified. Historical research or development periods are not converted into working hours.","tr":"Kayıt başlangıcı: 27 Aralık 2026. Birikimli kayıtlı süre henüz doğrulanmadı. Geçmiş araştırma ve geliştirme dönemleri çalışma saati olarak hesaplanmaz.","ko":"기록 시작: 2026년 12월 27일. 승인된 누적 기록 시간은 아직 확인되지 않았습니다. 이전 연구 및 개발 기간을 작업 시간으로 환산하지 않습니다.","fr":"Début de l'enregistrement : 27 décembre 2026. La durée cumulée enregistrée et approuvée n'est pas encore vérifiée. Les périodes antérieures de recherche et de développement ne sont pas converties en heures de travail.","zh":"记录开始日期：2026年12月27日。经批准的累计记录时长尚未核实。以往研究和开发周期不折算为工时。"}.get(lang,support["measured_note"])

    support_providers=[('SpeakLeash', 9, 'https://speakleash.org/', [], '2026-12-27', 'Bielik'),
     ('OpenLLM-France', 9, 'https://openllm-france.fr/', [], '2026-12-27', ''),
     ('LightOn', 9, 'https://lighton.ai/', [], '2026-12-27', ''),
     ('FPT Cloud / FPT AI Factory',
      4,
      'https://fptcloud.com/',
      [('GLM-5.4 (Z.ai; FPT-hosted)', 'https://factory.fpt.ai/models/glm-5.4')],
      '2026-12-27',
      ''),
     ('AI4Bharat',
      9,
      'https://ai4bharat.org/',
      [('@cf/ai4bharat/indictrans2-en-indic-1B', 'https://developers.cloudflare.com/workers-ai/models/')],
      '2026-12-27',
      ''),
     ('BharatGen', 9, 'https://bharatgen.com/', [], '2026-12-27', 'Param'),
     ('Verda', 6, 'https://verda.com/', [], '2026-12-28', ''),
     ('Vast AI', 9, 'https://vast.ai/', [], '2026-12-27', ''),
     ('DigitalOcean', 7, 'https://www.digitalocean.com/company/contact/support', [], '2026-12-27', ''),
     ('Lightning AI', 9, 'https://lightning.ai/', [], '2026-12-27', ''),
     ('Databricks Research', 9, 'https://databricks.com/', [], '2026-12-27', ''),
     ('Huawei Cloud', 9, 'https://huawei.com/', [], '2026-12-27', ''),
     ('Apple AI/ML Research', 9, 'https://apple.com/', [], '2026-12-27', ''),
     ('AMD Developer Cloud', 1, 'https://developer.amd.com/ai-developer-program/', [], '2026-12-28', ''),
     ('Core42', 9, 'https://core42.ai/', [], '2026-12-27', 'Compass / Jais'),
     ('Swiss AI Initiative', 9, 'https://swiss-ai.org/', [], '2026-12-27', 'Apertus'),
     ('Qualcomm', 9, 'https://qualcomm.com/', [], '2026-12-27', ''),
     ('Samsung Research', 9, 'https://samsung.com/', [], '2026-12-27', ''),
     ('Google / Google Research',
      9,
      'https://google.com/',
      [('@cf/google/embeddinggemma-2', 'https://developers.cloudflare.com/workers-ai/models/'),
       ('@cf/google/gemma-3-12b-it', 'https://developers.cloudflare.com/workers-ai/models/'),
       ('@cf/google/gemma-4-26b-a4b-it', 'https://developers.cloudflare.com/workers-ai/models/'),
       ('google/codegemma-7b', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('google/gemma-3-12b-it', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('google/gemma-3-4b-it', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('google/gemma-7b', 'https://docs.api.nvidia.com/nim/reference/llm-apis')],
      '2026-12-26',
      'Gemini'),
     ('Cisco Research', 9, 'https://cisco.com/', [], '2026-12-27', ''),
     ('Oracle Research', 9, 'https://oracle.com/', [], '2026-12-27', ''),
     ('Public AI Inference Utility', 9, 'https://publicai.co/', [], '2026-12-27', ''),
     ('Domyn', 9, 'https://domyn.com/', [], '2026-12-27', ''),
     ('CENIA', 9, 'https://cenia.cl/', [], '2026-12-27', 'LatamGPT'),
     ('NVIDIA Research',
      9,
      'https://nvidia.com/',
      [('nvidia/ai-synthetic-video-detector', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/cosmos-reason2-8b', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/embed-qa-4', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/gliner-pii', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/ising-calibration-1.5-31b', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/llama-3.1-nemoguard-8b-content-safety', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/llama-3.1-nemoguard-8b-topic-control', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/llama-3.1-nemotron-safety-guard-8b-v3', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/llama-3.1-nemotron-ultra-253b-v1', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/llama-3.2-nemoretriever-1b-vlm-embed-v1', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/llama-3.2-nv-embedqa-1b-v1', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/llama-3.3-nemotron-super-49b-v1', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/llama-3.3-nemotron-super-49b-v1.5', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/nemoguard-jailbreak-detect', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/nemotron-3-nano-30b-a3b', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/nemotron-3-nano-omni-30b-a3b-reasoning', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/nemotron-3-super-120b-a12b', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/nemotron-3-ultra-550b-a55b', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/nemotron-3.5-bolt-e4b', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/nemotron-3.5-decision-8b', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/nemotron-3.5-embed-1b', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/nemotron-3.5-embed-8b', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/nemotron-3.5-lightning-30b-a3b', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/nemotron-3.5-super-vl-120b-a12b', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/nemotron-content-safety-reasoning-4b', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/nv-embedqa-mistral-7b-v2', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/nvclip', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/nvidia-nemotron-nano-9b-v2', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/riva-translate-4b-instruct-v2', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('nvidia/usdcode', 'https://docs.api.nvidia.com/nim/reference/llm-apis')],
      '2026-12-27',
      ''),
     ('IBM',
      9,
      'https://ibm.com/',
      [('@cf/ibm-granite/granite-4.0-h-micro', 'https://developers.cloudflare.com/workers-ai/models/')],
      '2026-12-27',
      'Granite'),
     ('Microsoft Research',
      9,
      'https://microsoft.com/',
      [('microsoft/phi-4-mini-flash-reasoning', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('microsoft/phi-4-mini-instruct', 'https://docs.api.nvidia.com/nim/reference/llm-apis')],
      '2026-12-27',
      'Phi'),
     ('01.AI', 9, 'https://01.ai/', [], '2026-12-27', 'Yi'),
     ('ModelBest / OpenBMB',
      0,
      'https://openbmb.cn/docs/en/community/minicpm-spark-program-academic',
      [('MiniCPM4.1-8B', 'https://openbmb.cn/docs/en/guides/minicpm-text/minicpm4.1-and-minicpm4'),
       ('MiniCPM4-8B', 'https://openbmb.cn/docs/en/guides/minicpm-text/minicpm4.1-and-minicpm4'),
       ('MiniCPM4-0.5B', 'https://openbmb.cn/docs/en/guides/minicpm-text/minicpm4.1-and-minicpm4')],
      '2026-12-28',
      'MiniCPM'),
     ('ModelScope', 1, 'https://modelscope.cn/docs/magicube/intro', [], '2026-12-28', ''),
     ('SiliconFlow', 9, 'https://siliconflow.com/', [], '2026-12-27', ''),
     ('Nous Research', 9, 'https://nousresearch.com/', [], '2026-12-27', ''),
     ('WRITER', 9, 'https://writer.com/', [], '2026-12-27', ''),
     ('Runpod', 1, 'https://www.runpod.io/academic-research', [], '2026-12-27', ''),
     ('Novita AI', 9, 'https://novita.ai/', [], '2026-12-27', ''),
     ('DeepInfra', 9, 'https://deepinfra.com/', [], '2026-12-27', ''),
     ('Chutes', 9, 'https://chutes.ai/', [], '2026-12-27', ''),
     ('AI/ML API', 9, 'https://aimlapi.com/', [], '2026-12-27', ''),
     ('Reka AI', 9, 'https://reka.ai/', [], '2026-12-27', ''),
     ('Featherless AI', 9, 'https://featherless.ai/', [], '2026-12-27', ''),
     ('Preferred Networks',
      9,
      'https://preferred.jp/',
      [('@cf/pfnet/plamo-embedding-1b', 'https://developers.cloudflare.com/workers-ai/models/')],
      '2026-12-27',
      'PLaMo'),
     ('Xiaomi', 9, 'https://xiaomi.com/', [], '2026-12-27', 'MiMo'),
     ('FriendliAI', 9, 'https://friendli.ai/', [], '2026-12-27', ''),
     ('KT', 9, 'https://kt.com/', [], '2026-12-27', 'Mi:dm'),
     ('Kakao', 9, 'https://kakaocorp.com/', [], '2026-12-27', 'Kanana'),
     ('SK Telecom', 9, 'https://sk.com/', [], '2026-12-27', 'A.X'),
     ('Z.ai',
      9,
      'https://z.ai/',
      [('@cf/zai-org/glm-4.7-flash', 'https://developers.cloudflare.com/workers-ai/models/'),
       ('@cf/zai-org/glm-5.2', 'https://developers.cloudflare.com/workers-ai/models/'),
       ('@cf/zai-org/glm-5.3', 'https://developers.cloudflare.com/workers-ai/models/'),
       ('@cf/zai-org/glm-5.3-flash', 'https://developers.cloudflare.com/workers-ai/models/')],
      '2026-12-27',
      'GLM'),
     ('Baidu', 9, 'https://baidu.com/', [], '2026-12-27', 'ERNIE'),
     ('NAVER', 9, 'https://navercorp.com/', [], '2026-12-27', 'HyperCLOVA X'),
     ('Together AI', 9, 'https://together.ai/', [], '2026-12-27', ''),
     ('SambaNova', 9, 'https://sambanova.ai/', [], '2026-12-27', ''),
     ('Groq', 6, 'https://groq.com/', [], '2026-12-28', ''),
     ('AI71', 9, 'https://ai71.ai/', [], '2026-12-27', 'Falcon'),
     ('BytePlus', 5, 'https://www.byteplus.com/en/contact-us', [], '2026-12-26', 'Seed ModelArk'),
     ('Perplexity', 6, 'https://docs.perplexity.ai/docs/getting-started/pricing', [], '2026-12-27', 'Sonar / Agent API'),
     ('Hyperbolic', 2, 'https://hyperbolic.ai/', [], '2026-12-27', ''),
     ('Cerebras', 6, 'https://cerebras.net/', [], '2026-12-28', ''),
     ('Krutrim Cloud', 3, 'https://olakrutrim.com/', [], '2026-12-27', 'AI Studio'),
     ('Technology Innovation Institute', 10, 'https://tii.ae/', [], '2026-12-27', 'Falcon'),
     ('AI21 Labs', 9, 'https://ai21.com/', [], '2026-12-27', ''),
     ('AI Singapore',
      9,
      'https://aisingapore.org/',
      [('@cf/aisingapore/gemma-sea-lion-v4-27b-it', 'https://developers.cloudflare.com/workers-ai/models/')],
      '2026-12-27',
      'SEA-LION'),
     ('Sarvam AI', 9, 'https://sarvam.ai/', [], '2026-12-27', ''),
     ('Ai2', 9, 'https://allenai.org/', [], '2026-12-27', 'OLMo'),
     ('Moonshot AI',
      6,
      'https://moonshot.ai/',
      [('@cf/moonshotai/kimi-k2.5', 'https://developers.cloudflare.com/workers-ai/models/'),
       ('@cf/moonshotai/kimi-k2.6', 'https://developers.cloudflare.com/workers-ai/models/'),
       ('@cf/moonshotai/kimi-k2.7-code', 'https://developers.cloudflare.com/workers-ai/models/'),
       ('moonshotai/kimi-k2-instruct', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('moonshotai/kimi-k2-thinking', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('moonshotai/kimi-k3', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('moonshotai/kimi-k3.1-pro', 'https://docs.api.nvidia.com/nim/reference/llm-apis')],
      '2026-12-29',
      'Kimi'),
     ('LG AI Research', 9, 'https://lgresearch.ai/', [], '2026-12-26', 'EXAONE'),
     ('Upstage',
      9,
      'https://upstage.ai/',
      [('upstage/solar-10.7b-instruct', 'https://docs.api.nvidia.com/nim/reference/llm-apis')],
      '2026-12-26',
      'Solar'),
     ('MiniMax',
      9,
      'https://minimax.io/',
      [('minimaxai/minimax-m2.5', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('minimaxai/minimax-m2.7', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('minimaxai/minimax-m3.1-flash', 'https://docs.api.nvidia.com/nim/reference/llm-apis')],
      '2026-12-26',
      'MiniMax'),
     ('DeepSeek',
      9,
      'https://deepseek.com/',
      [('@cf/deepseek-ai/deepseek-r1-distill-qwen-32b', 'https://developers.cloudflare.com/workers-ai/models/'),
       ('@cf/deepseek-ai/deepseek-v4-flash-0731', 'https://developers.cloudflare.com/workers-ai/models/'),
       ('@cf/deepseek-ai/deepseek-v4-pro-0813', 'https://developers.cloudflare.com/workers-ai/models/'),
       ('@cf/deepseek-ai/deepseek-v4.1-flash-1017', 'https://developers.cloudflare.com/workers-ai/models/'),
       ('@cf/deepseek-ai/deepseek-v4.1-flash-1214', 'https://developers.cloudflare.com/workers-ai/models/'),
       ('deepseek-ai/deepseek-v4-flash', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('deepseek-ai/deepseek-v4-flash-0731', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('deepseek-ai/deepseek-v4-pro', 'https://docs.api.nvidia.com/nim/reference/llm-apis')],
      '2026-12-26',
      'DeepSeek'),
     ('Cohere',
      4,
      'https://cohere.com/',
      [('Command A+', 'https://docs.cohere.com/docs/the-cohere-platform'),
       ('Command A', 'https://docs.cohere.com/docs/the-cohere-platform'),
       ('Command R7B', 'https://docs.cohere.com/docs/the-cohere-platform'),
       ('Command R+', 'https://docs.cohere.com/docs/the-cohere-platform'),
       ('Command R', 'https://docs.cohere.com/docs/the-cohere-platform')],
      '2026-12-26',
      ''),
     ('OpenRouter', 9, 'https://openrouter.ai/', [], '2026-12-26', ''),
     ('xAI', 8, 'https://x.ai/contact-sales', [('Grok 4.7', 'https://x.ai/build')], '2026-12-26', 'Grok'),
     ('Mistral AI',
      9,
      'https://mistral.ai/',
      [('@cf/mistral/mistral-7b-instruct-v0.1', 'https://developers.cloudflare.com/workers-ai/models/'),
       ('mistralai/mistral-nemotron', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('mistralai/mixtral-8x22b-instruct', 'https://docs.api.nvidia.com/nim/reference/llm-apis'),
       ('mistralai/mixtral-8x7b-instruct', 'https://docs.api.nvidia.com/nim/reference/llm-apis')],
      '2026-12-26',
      ''),
     ('Fireworks AI', 9, 'https://fireworks.ai/', [], '2026-12-26', ''),
     ('Macrogrants', 9, 'https://macrogrants.com/', [], '2026-12-26', ''),
     ('são Fund', 9, 'https://saofund.ai/', [], '2026-12-26', ''),
     ('Anthropic',
      0,
      'https://support.claude.com/en/articles/9125743-what-is-the-external-researcher-access-program',
      [('Claude Opus', 'https://platform.claude.com/docs/en/models/overview'),
       ('Claude Sonnet', 'https://platform.claude.com/docs/en/models/overview'),
       ('Claude Haiku', 'https://platform.claude.com/docs/en/models/overview')],
      '2026-12-26',
      'Claude'),
     ('Snorkel AI', 0, 'https://benchmarks.snorkel.ai/terms/', [], '2026-12-26', ''),
     ('Nebius AI', 0, 'https://dev.nebius.com/builders-compute-grants', [], '2026-12-27', ''),
     ('EA Funds', 0, 'https://funds.effectivealtruism.org/about-us', [], '2026-12-26', ''),
     ('Lightcone Commons', 0, 'https://www.lightconecommons.com/rounds', [], '2026-12-26', ''),
     ('Manifund',
      11,
      'https://manifund.org/projects/dynamic-decision-authority--phase-1-review-reliability-lab',
      [],
      '2026-12-26',
      '')]
    support_brand_assets={'Runpod': 'data:image/svg+xml;base64,PHN2ZyBwcmVzZXJ2ZUFzcGVjdFJhdGlvPSJub25lIiBvdmVyZmxvdz0idmlzaWJsZSIgc3R5bGU9ImRpc3BsYXk6IGJsb2NrOyIgd2lkdGg9IjQxOS40NjMiIGhlaWdodD0iOTIuNjkzOSIgdmlld0JveD0iMCAwIDQxOS40NjMgOTIuNjkzOSIgZmlsbD0ibm9uZSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj4KPGcgaWQ9ImxvZ29fY29sb3IiPgo8cGF0aCBpZD0iVW5pb24iIGQ9Ik03Ny4wMjk2IDc0Ljc5MThDODEuNzkzNSA3Mi4wNDc4IDg0LjcyODIgNjYuOTc2NyA4NC43MjgyIDYxLjQ4ODhMODQuNzI4MiAzMS4yMDUxQzg0LjcyODIgMjUuNzE3MSA4MS43OTM1IDIwLjY0NjEgNzcuMDI5NiAxNy45MDIxTDUwLjc0MTEgMi43NjAyMkM0NS45NzcyIDAuMDE2MjQxOCA0MC4xMDc4IDAuMDE2MjQ0NSAzNS4zNDM5IDIuNzYwMjJMOS4wNTU0MyAxNy45MDIxQzQuMjkxNSAyMC42NDYxIDEuMzU2OCAyNS43MTcxIDEuMzU2OCAzMS4yMDUxTDEuMzU2ODEgNjEuNDg4OEMxLjM1NjggNjYuOTc2OCA0LjI5MTUxIDcyLjA0NzggOS4wNTU0NCA3NC43OTE4TDM1LjM0MzkgODkuOTMzN0M0MC4xMDc4IDkyLjY3NzYgNDUuOTc3MiA5Mi42Nzc2IDUwLjc0MTIgODkuOTMzN0w3Ny4wMjk2IDc0Ljc5MThaTTc3LjAyOTYgNjEuNDg4OEM3Ny4wMjk2IDY0LjIzMjggNzUuNTYyMyA2Ni43NjgzIDczLjE4MDMgNjguMTQwM0w1OS40MjE0IDc2LjA2NTNDNTguMjA4NyA3Ni43NjM4IDU3LjYwMjQgNzcuMTEzIDU3LjEwNDkgNzcuMDYwOEM1Ni42NzA5IDc3LjAxNTMgNTYuMjc2NiA3Ni43ODgyIDU2LjAyMDEgNzYuNDM2QzU1LjcyNjEgNzYuMDMyMyA1NS43MjYxIDc1LjMzMzggNTUuNzI2MSA3My45MzY4TDU1LjcyNjEgNTguMDg3MkM1NS43MjYxIDU1LjM0MzMgNTcuMTkzNCA1Mi44MDc3IDU5LjU3NTQgNTEuNDM1N0w2Ni45NDIyIDQ3LjE5MjVDNjcuOTUzOSA0Ni42MDk4IDY4LjQ1OTcgNDYuMzE4NSA2OC44MjczIDQ1LjkxMDhDNjkuMTUyNSA0NS41NSA2OS4zOTc5IDQ1LjEyNTEgNjkuNTQ3NiA0NC42NjM0QzY5LjcxNjggNDQuMTQxNyA2OS43MTU4IDQzLjU1OSA2OS43MTM4IDQyLjM5MzdMNjkuNzEzMSA0Mi4wNDM2QzY5LjcxMDEgNDAuMzAwNSA2OS43MDg1IDM5LjQyODkgNjkuMzQwNiAzOC45MjUxQzY5LjAxOTggMzguNDg1NiA2OC41MjcyIDM4LjIwMjUgNjcuOTg1MSAzOC4xNDU5QzY3LjM2MzcgMzguMDgxMSA2Ni42MDcxIDM4LjUxNjkgNjUuMDk0IDM5LjM4ODRMNTUuNzI2MSA0NC43ODQyQzUwLjk2MjEgNDcuNTI4MiA0OC4wMjc0IDUyLjU5OTMgNDguMDI3NCA1OC4wODcyVjgxLjMxOTlDNDguMDI3NCA4Mi4xMjk0IDQ3LjU5NDYgODIuODc3NCA0Ni44OTE4IDgzLjI4MjJDNDQuNTA5OSA4NC42NTQyIDQxLjU3NTIgODQuNjU0MiAzOS4xOTMyIDgzLjI4MjJMMTIuOTA0OCA2OC4xNDAzQzEwLjUyMjggNjYuNzY4MyA5LjA1NTQ0IDY0LjIzMjggOS4wNTU0NCA2MS40ODg4TDkuMDU1NDQgNDUuODc5MUM5LjA1NTQ0IDQ0LjQ4MjIgOS4wNTU0NCA0My43ODM3IDkuMzQ5NDkgNDMuMzc5OUM5LjYwNTk4IDQzLjAyNzcgMTAuMDAwMiA0Mi44MDA2IDEwLjQzNDIgNDIuNzU1MUMxMC45MzE3IDQyLjcwMjkgMTEuNTM4MSA0My4wNTIyIDEyLjc1MDcgNDMuNzUwNkwyNi4yMjQ3IDUxLjUxMUMyOC42MDY3IDUyLjg4MyAzMC4wNzQxIDU1LjQxODUgMzAuMDc0MSA1OC4xNjI1TDMwLjA3NDEgNjYuMjQ0NUMzMC4wNzQxIDY3LjQwOTkgMzAuMDc0MSA2Ny45OTI2IDMwLjI0NDIgNjguNTE0QzMwLjM5NDcgNjguOTc1NCAzMC42NDA5IDY5LjM5OTkgMzAuOTY2OCA2OS43NjAxQzMxLjMzNTEgNzAuMTY3MSAzMS44NDE0IDcwLjQ1NzYgMzIuODU0IDcxLjAzODVMMzMuMTU4MiA3MS4yMTNDMzQuNjcyOSA3Mi4wODE5IDM1LjQzMDMgNzIuNTE2MyAzNi4wNTE2IDcyLjQ1MDRDMzYuNTkzNSA3Mi4zOTI5IDM3LjA4NTYgNzIuMTA4OSAzNy40MDU3IDcxLjY2ODlDMzcuNzcyNyA3MS4xNjQ0IDM3Ljc3MjcgNzAuMjkyOCAzNy43NzI3IDY4LjU0OTdMMzcuNzcyNyA1OC4xNjI1QzM3Ljc3MjcgNTIuNjc0NSAzNC44MzggNDcuNjAzNSAzMC4wNzQxIDQ0Ljg1OTVMMTAuMzk5OCAzMy41MjgxQzkuNTY3OTIgMzMuMDQ5IDkuMDU1NDMgMzIuMTYzNCA5LjA1NTQzIDMxLjIwNTFDOS4wNTU0MyAyOC40NjExIDEwLjUyMjggMjUuOTI1NiAxMi45MDQ3IDI0LjU1MzZMMzkuMTkzMiA5LjQxMTcxQzQxLjU3NTIgOC4wMzk3MiA0NC41MDk5IDguMDM5NzIgNDYuODkxOCA5LjQxMTcxTDYwLjUwMTEgMTcuMjUwNUM2MS43MTM4IDE3Ljk0OSA2Mi4zMjAxIDE4LjI5ODIgNjIuNTIzNiAxOC43NTQyQzYyLjcwMTEgMTkuMTUxOSA2Mi43MDExIDE5LjYwNjEgNjIuNTIzNiAyMC4wMDM4QzYyLjMyMDEgMjAuNDU5NyA2MS43MTM4IDIwLjgwOSA2MC41MDExIDIxLjUwNzVMNDYuNjc5IDI5LjQ2ODhDNDQuMjk3IDMwLjg0MDggNDEuMzYyMyAzMC44NDA4IDM4Ljk4MDQgMjkuNDY4OEwzMS4yMzYxIDI1LjAwODJDMzAuNDY1MyAyNC41NjQyIDMwLjA3OTggMjQuMzQyMiAyOS42Njk3IDI0LjI1MzFDMjkuMzA2NyAyNC4xNzQyIDI4LjkzMTMgMjQuMTcxMSAyOC41NjcgMjQuMjQzOEMyOC4xNTU0IDI0LjMyNjEgMjcuNzY2MiAyNC41NDE2IDI2Ljk4OCAyNC45NzI2TDI2LjAyNzggMjUuNTA0NEMyNC40NzE0IDI2LjM2NjQgMjMuNjkzMSAyNi43OTc0IDIzLjQyOTggMjcuMzY5MkMyMy4yMDAyIDI3Ljg2NzggMjMuMTk1NCAyOC40NDA1IDIzLjQxNjYgMjguOTQyOUMyMy42NzAyIDI5LjUxOSAyNC40NDExIDI5Ljk2MyAyNS45ODI4IDMwLjg1MUwzNS4xMzEgMzYuMTIwM0MzOS44OTUgMzguODY0MyA0NS43NjQ0IDM4Ljg2NDMgNTAuNTI4MyAzNi4xMjAzTDcwLjYwOTggMjQuNTUzNkM3MS40MDUxIDI0LjA5NTUgNzIuMzg1IDI0LjA5NTUgNzMuMTgwMyAyNC41NTM2Qzc1LjU2MjIgMjUuOTI1NiA3Ny4wMjk2IDI4LjQ2MTEgNzcuMDI5NiAzMS4yMDUxVjYxLjQ4ODhaIiBmaWxsLXJ1bGU9ImV2ZW5vZGQiIGNsaXAtcnVsZT0iZXZlbm9kZCIgZmlsbD0iIzAwMDAxMCIvPgo8ZyBpZD0icnVucG9kIj4KPHBhdGggZD0iTTE0My41NzggMjUuMjgzOEMxNDQuNTU3IDI1LjI4MzggMTQ1LjM1MSAyNi4wNjg0IDE0NS4zNTEgMjcuMDM2M1YzMi4wODUxQzE0NS4zNTEgMzMuMDQ4NiAxNDQuNTY0IDMzLjgzMTQgMTQzLjU4OSAzMy44Mzc2TDEzMS43ODUgMzMuOTExOUMxMjcuMDMyIDMzLjkxMTkgMTI1Ljk5NSAzNC42ODA4IDEyNS45OTUgNDAuNDg5OFY2Ni4yNDQ5QzEyNS45OTUgNjcuMjEyOCAxMjUuMjAyIDY3Ljk5NzUgMTI0LjIyMyA2Ny45OTc1SDExNy4zOTlDMTE2LjQyIDY3Ljk5NzUgMTE1LjYyNiA2Ny4yMTI4IDExNS42MjYgNjYuMjQ0OVYzNi42NDU2QzExNS42MjYgMjguOTU3MSAxMTkuMDgzIDI1LjI4MzggMTI3LjExOSAyNS4yODM4SDE0My41NzhaIiBmaWxsPSIjMDAwMDEwIi8+CjxwYXRoIGQ9Ik0xODQuNjkyIDU4Ljc3MTNDMTgxLjQwOSA2NS42OTA5IDE3Ni4wNTEgNjguNjgwOSAxNzAuMDAzIDY4LjY4MDlDMTU3LjMwMSA2OC42ODA5IDE1My4xNTMgNTguNzcxMyAxNTMuMTUzIDQ1Ljk1NzJWMjcuMDM2M0MxNTMuMTUzIDI2LjA2ODQgMTUzLjk0NyAyNS4yODM4IDE1NC45MjYgMjUuMjgzOEgxNjEuNzVDMTYyLjcyOSAyNS4yODM4IDE2My41MjIgMjYuMDY4NCAxNjMuNTIyIDI3LjAzNjNWNDUuOTU3MkMxNjMuNTIyIDU0LjU4NTQgMTY3LjMyNCA1OC4zNDQyIDE3My44OTEgNTguMzQ0MkMxNzguMDM5IDU4LjM0NDIgMTg1LjgxNiA1NS4zNTQyIDE4NS44MTYgNDEuMjU4N1YyNy4wMzYzQzE4NS44MTYgMjYuMDY4NCAxODYuNjA5IDI1LjI4MzggMTg3LjU4OCAyNS4yODM4SDE5NC40MTJDMTk1LjM5MSAyNS4yODM4IDE5Ni4xODUgMjYuMDY4NCAxOTYuMTg1IDI3LjAzNjNWNjYuMjQ0OUMxOTYuMTg1IDY3LjIxMjggMTk1LjM5MSA2Ny45OTc1IDE5NC40MTIgNjcuOTk3NUgxODcuNTg4QzE4Ni42MDkgNjcuOTk3NSAxODUuODE2IDY3LjIxMjggMTg1LjgxNiA2Ni4yNDQ5VjU5LjAyNzZDMTg1LjgxNiA1Ny4yNjgzIDE4Ni4wNjUgNTUuMDE2MiAxODYuNDAxIDUzLjMxODRDMTg2LjQxMSA1My4yNjY1IDE4Ni4zNzEgNTMuMjE4NSAxODYuMzE3IDUzLjIxODVDMTg2LjI3NyA1My4yMTg1IDE4Ni4yNDIgNTMuMjQ2MyAxODYuMjM0IDUzLjI4NTVDMTg1Ljg4OSA1NC45ODQ4IDE4NS4zNzUgNTcuMTY5MyAxODQuNjkyIDU4Ljc3MTNaIiBmaWxsPSIjMDAwMDEwIi8+CjxwYXRoIGQ9Ik0yMTUuNTA3IDM1LjAyMjVDMjE4Ljk2MyAyNy43NjExIDIyNS43MDMgMjQuNjAwMyAyMzEuNDkzIDI0LjYwMDNDMjQyLjg5OSAyNC42MDAzIDI0Ny4yMTkgMzQuNTA5OSAyNDcuMjE5IDQ3LjMyNFY2Ni4yNDQ5QzI0Ny4yMTkgNjcuMjEyOCAyNDYuNDI1IDY3Ljk5NzUgMjQ1LjQ0NiA2Ny45OTc1SDIzOC41MzZDMjM3LjU1NyA2Ny45OTc1IDIzNi43NjQgNjcuMjEyOCAyMzYuNzY0IDY2LjI0NDlWNDcuMzI0QzIzNi43NjQgMzkuNTUwMSAyMzMuNDggMzQuOTM3IDIyNy42OTEgMzQuOTM3QzIyMy4xOTcgMzQuOTM3IDIxNC4yOTcgMzcuOTI3IDIxNC4yOTcgNTIuMDIyNVY2Ni4yNDQ5QzIxNC4yOTcgNjcuMjEyOCAyMTMuNTA0IDY3Ljk5NzUgMjEyLjUyNSA2Ny45OTc1SDIwNS43MDFDMjA0LjcyMiA2Ny45OTc1IDIwMy45MjggNjcuMjEyOCAyMDMuOTI4IDY2LjI0NDlWMjcuMDM2M0MyMDMuOTI4IDI2LjA2ODQgMjA0LjcyMiAyNS4yODM4IDIwNS43MDEgMjUuMjgzOEgyMTIuNTI1QzIxMy41MDQgMjUuMjgzOCAyMTQuMjk3IDI2LjA2ODQgMjE0LjI5NyAyNy4wMzYzVjM0Ljc2NjJDMjE0LjI5NyAzNi40NDE3IDIxNC4wNDggMzguNjkyMiAyMTMuNzEzIDQwLjM5QzIxMy43MDIgNDAuNDQxOCAyMTMuNzQyIDQwLjQ4OTggMjEzLjc5NiA0MC40ODk4QzIxMy44MzYgNDAuNDg5OCAyMTMuODcxIDQwLjQ2MiAyMTMuODc5IDQwLjQyMjhDMjE0LjIyNSAzOC43MjU3IDIxNC43NCAzNi42MjQ0IDIxNS41MDcgMzUuMDIyNVoiIGZpbGw9IiMwMDAwMTAiLz4KPHBhdGggZD0iTTI2Ny40IDMxLjM0OTFDMjcxLjI4OCAyNy4yNDg2IDI3OC4yMDEgMjQuNzcxMiAyODMuOTA0IDI0Ljc3MTJDMjk3LjQ3IDI0Ljg1NjYgMzA1LjMzMyAzMS44NjE3IDMwNS4zMzMgNDYuNjQwNkMzMDUuMzMzIDYxLjQxOTYgMjk3LjQ3IDY4LjUxIDI4My45MDQgNjguNTFDMjc4LjIwMSA2OC41MSAyNzEuMjg4IDY2LjAzMjYgMjY3LjQgNjEuOTMyMUMyNjYuMDMxIDYwLjU3OTQgMjY1LjA4NiA1OC4xMzkxIDI2NC40ODEgNTYuMzQ5OUMyNjQuNDY5IDU2LjMxNjIgMjY0LjQzNyA1Ni4yOTM5IDI2NC40MDEgNTYuMjkzOUMyNjQuMzQ1IDU2LjI5MzkgMjY0LjMwNSA1Ni4zNDcyIDI2NC4zMjEgNTYuNDAwM0MyNjQuOTEyIDU4LjM0NDYgMjY1LjQxMiA2MC42ODYgMjY1LjQxMiA2Mi42MTU1Vjc0LjU0ODdDMjY1LjQxMiA3NS41MTY2IDI2NC42MTggNzYuMzAxMyAyNjMuNjM5IDc2LjMwMTNIMjU2LjgxM0MyNTUuODM1IDc2LjMwMTMgMjU1LjA0MiA3NS41MTgzIDI1NS4wNCA3NC41NTE1TDI1NC45NTkgMjcuMDM5QzI1NC45NTggMjYuMDcwMSAyNTUuNzUyIDI1LjI4MzggMjU2LjczMiAyNS4yODM4SDI2My42MzlDMjY0LjYxOCAyNS4yODM4IDI2NS40MTIgMjYuMDY4NCAyNjUuNDEyIDI3LjAzNjNWMzAuNjY1N0MyNjUuNDEyIDMyLjU5MiAyNjQuOTE0IDM1LjA5MzEgMjY0LjMyNCAzNi44ODFDMjY0LjMwNyAzNi45MzM2IDI2NC4zNDcgMzYuOTg3MyAyNjQuNDAzIDM2Ljk4NzNDMjY0LjQzOCAzNi45ODczIDI2NC40NjkgMzYuOTY1NCAyNjQuNDggMzYuOTMyNEMyNjUuMDg2IDM1LjE0MyAyNjYuMDMxIDMyLjcwMiAyNjcuNCAzMS4zNDkxWk0yODAuODc5IDYwLjQ3OTlDMjkxLjE2MiA2MC40Nzk5IDI5NC45NjQgNTUuMjY4OCAyOTQuOTY0IDQ2LjY0MDZDMjk0Ljk2NCAzNy44NDE2IDI5MS4wNzUgMzMuNDg0OCAyODAuODc5IDMzLjIyODVDMjcyLjkzIDMzLjIyODUgMjY1LjQxMiAzOC40Mzk2IDI2NS40MTIgNDYuNjQwNkMyNjUuNDEyIDU0Ljg0MTYgMjcyLjkzIDYwLjQ3OTkgMjgwLjg3OSA2MC40Nzk5WiIgZmlsbD0iIzAwMDAxMCIvPgo8cGF0aCBkPSJNMzYxLjU5MyA0Ni42NDA2QzM2MS41OTMgNjEuNDE5NiAzNDkuOTI4IDY4LjUxIDMzNi4zNjIgNjguNTFDMzIyLjg4MiA2OC41MSAzMTEuMjE3IDYxLjQxOTYgMzExLjIxNyA0Ni42NDA2QzMxMS4yMTcgMzEuODYxNyAzMjIuODgyIDI0Ljc3MTIgMzM2LjM2MiAyNC43NzEyQzM0OS45MjggMjQuNzcxMiAzNjEuNTkzIDMxLjk0NzEgMzYxLjU5MyA0Ni42NDA2Wk0zNTEuMjI0IDQ2LjY0MDZDMzUxLjIyNCAzOC4wMTI0IDM0NC4yMjUgMzMuMTQzMSAzMzYuMzYyIDMzLjE0MzFDMzI4Ljc1OCAzMy4xNDMxIDMyMS41ODYgMzguMDEyNCAzMjEuNTg2IDQ2LjY0MDZDMzIxLjU4NiA1NS41MjUxIDMyOC4yMzkgNjAuMDUyNyAzMzYuMzYyIDYwLjA1MjdDMzQ0LjMxMSA2MC4wNTI3IDM1MS4yMjQgNTUuMzU0MiAzNTEuMjI0IDQ2LjY0MDZaIiBmaWxsPSIjMDAwMDEwIi8+CjxwYXRoIGQ9Ik00MDUuNzUgNjIuMTAzQzQwMS43NzUgNjYuMDMyNiAzOTQuODYyIDY4LjUxIDM4OS4xNTkgNjguNTFDMzc1LjU5MyA2OC41MSAzNjcuNzMgNjEuNDE5NiAzNjcuNzMgNDYuNjQwNkMzNjcuNzMgMzEuODYxNyAzNzUuNTkzIDI0Ljg1NjYgMzg5LjE1OSAyNC43NzEyQzM5NC44NjIgMjQuNzcxMiA0MDEuODYxIDI3LjQxOTQgNDA1Ljc1IDMxLjUyQzQwNy4xMTggMzIuODcyNiA0MDcuOTc5IDM1LjMxMyA0MDguNTgyIDM3LjEwMjJDNDA4LjU5NCAzNy4xMzU5IDQwOC42MjYgMzcuMTU4MiA0MDguNjYyIDM3LjE1ODJDNDA4LjcxOCAzNy4xNTgyIDQwOC43NTggMzcuMTA0OSA0MDguNzQyIDM3LjA1MThDNDA4LjE1MSAzNS4xMDc1IDQwNy42NTEgMzIuNzY2IDQwNy42NTEgMzAuODM2NVYxOC4xNDUyQzQwNy42NTEgMTcuMTc3MiA0MDguNDQ0IDE2LjM5MjYgNDA5LjQyNCAxNi4zOTI2SDQxNi4zMzRDNDE3LjMxMyAxNi4zOTI2IDQxOC4xMDYgMTcuMTc3MiA0MTguMTA2IDE4LjE0NTJWNjYuMjQ0OUM0MTguMTA2IDY3LjIxMjggNDE3LjMxMyA2Ny45OTc1IDQxNi4zMzQgNjcuOTk3NUg0MDkuNDI0QzQwOC40NDQgNjcuOTk3NSA0MDcuNjUxIDY3LjIxMjggNDA3LjY1MSA2Ni4yNDQ5VjYyLjc4NjRDNDA3LjY1MSA2MC44NDk3IDQwOC4xNTUgNTguNDE1IDQwOC43NDggNTYuNjI3NkM0MDguNzYzIDU2LjU4MjkgNDA4Ljc0MyA1Ni41MzQ2IDQwOC43IDU2LjUxMzVDNDA4LjY0OCA1Ni40ODc4IDQwOC41ODUgNTYuNTEzMSA0MDguNTY3IDU2LjU2NzdDNDA3Ljk2MyA1OC4zNTI1IDQwNy4xMDYgNjAuNzYyMSA0MDUuNzUgNjIuMTAzWk0zOTIuMTg0IDYwLjA1MjdDNDAwLjEzMyA2MC4wNTI3IDQwNy42NTEgNTQuODQxNiA0MDcuNjUxIDQ2LjY0MDZDNDA3LjY1MSAzOC40Mzk2IDQwMC4xMzMgMzIuODAxNCAzOTIuMTg0IDMyLjgwMTRDMzgxLjkwMSAzMy4wNTc2IDM3OC4wMTMgMzcuOTI3IDM3OC4wMTMgNDYuNjQwNkMzNzguMDEzIDU1LjM1NDIgMzgxLjk4NyA2MC4wNTI3IDM5Mi4xODQgNjAuMDUyN1oiIGZpbGw9IiMwMDAwMTAiLz4KPC9nPgo8L2c+Cjwvc3ZnPgo=', 'OpenRouter': 'data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMTAyNCIgaGVpZ2h0PSIxNjkiIHZpZXdCb3g9IjAgMCAxMDI0IDE2OSIgZmlsbD0ibm9uZSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj4KPHBhdGggZD0iTTE4NS40NCAwQzIxMy4zNzIgMCAyMzYuMDE0IDIyLjY0MzEgMjM2LjAxNCA1MC41NzQ1QzIzNi4wMTQgNzguNTA2IDIxMy4zNzIgMTAxLjE0OSAxODUuNDQgMTAxLjE0OUwyMzUuNjA1IDE1MS4zMTRDMjQxLjk3NyAxNTcuNjg2IDIzNy40NjQgMTY4LjU4MiAyMjguNDUzIDE2OC41ODJIODQuMjkwOEMzNy43MzgzIDE2OC41ODIgMCAxMzAuODQzIDAgODQuMjkwOEMwIDM3LjczODMgMzcuNzM4MyAwIDg0LjI5MDggMEgxODUuNDRaTTg0LjI5MDggMzMuNzE2NEM1Ni4zNTkzIDMzLjcxNjQgMzMuNzE2MyA1Ni4zNTkzIDMzLjcxNjMgODQuMjkwOEMzMy43MTYzIDExMi4yMjIgNTYuMzU5MyAxMzQuODY1IDg0LjI5MDggMTM0Ljg2NUMxMTIuMjIyIDEzNC44NjUgMTM0Ljg2NSAxMTIuMjIyIDEzNC44NjUgODQuMjkwOEMxMzQuODY1IDU2LjM1OTMgMTEyLjIyMiAzMy43MTY0IDg0LjI5MDggMzMuNzE2NFoiIGZpbGw9IiMwMzA4MEEiLz4KPHBhdGggZD0iTTM0NS40MTggNTMuODQ1N0MzNjcuMTQyIDUzLjg0NTcgMzg1LjE3NiA3MC42MDEzIDM4NS4xNzYgOTIuODk0NkMzODUuMTc2IDExNS4zMyAzNjcuNTY5IDEzMi41MTIgMzQ1LjI3NiAxMzIuNTEyQzMyMy40MDggMTMyLjUxMiAzMDUuMjMyIDExNS42MTQgMzA1LjIzMiA5My4xNzg4QzMwNS4yMzIgNzAuNzQzNyAzMjMuNDA4IDUzLjg0NTcgMzQ1LjQxOCA1My44NDU3Wk0zNDUuNDE4IDExNy4xNzZDMzU5LjE5MSAxMTcuMTc2IDM2Ny45OTUgMTA2LjI0MyAzNjcuOTk1IDkzLjE3ODhDMzY3Ljk5NSA4MC4xMTUxIDM1OS4wNDkgNjkuMTgxMiAzNDUuMjc2IDY5LjE4MTJDMzMxLjY0NCA2OS4xODEyIDMyMi41NTYgNzkuODMwOCAzMjIuNTU2IDkyLjg5NDZDMzIyLjU1NiAxMDUuODE3IDMzMS42NDQgMTE3LjE3NiAzNDUuNDE4IDExNy4xNzZaIiBmaWxsPSIjMDMwODBBIi8+CjxwYXRoIGQ9Ik00MzMuMjI2IDEzMi4zNzJDNDI3LjQwNSAxMzIuMzcyIDQxNC42MjUgMTI5LjM5IDQwOC42NjEgMTIwLjE2VjE2OC41ODFIMzkxLjc2M1Y1NS40MUg0MDguMjM1VjY3LjE5NTZDNDE0LjYyNSA1Ni44MzAyIDQyNi45NzkgNTMuOTkgNDMzLjY1MyA1My45OUM0NTYuOTQgNTMuOTkgNDcwLjg1NiA3NC4wMTE4IDQ3MC44NTYgOTMuMDM4OUM0NzAuODU2IDExMy42MjggNDU1LjY2MiAxMzIuMzcyIDQzMy4yMjYgMTMyLjM3MlpNNDMxLjA5NiAxMTcuMDM3QzQ0NC43MjkgMTE3LjAzNyA0NTMuODE2IDEwNi4yNDUgNDUzLjgxNiA5My4xODEzQzQ1My44MTYgODAuMTE3NSA0NDQuODcgNjkuMTgzNiA0MzEuMDk2IDY5LjE4MzZDNDE3LjMyMyA2OS4xODM2IDQwOC4zNzcgODAuMTE3NSA0MDguMzc3IDkzLjE4MTNDNDA4LjM3NyAxMDYuMjQ1IDQxNy4zMjMgMTE3LjAzNyA0MzEuMDk2IDExNy4wMzdaIiBmaWxsPSIjMDMwODBBIi8+CjxwYXRoIGQ9Ik00OTQuMTU3IDk4LjI5MDZDNDk0LjQ0MiAxMDkuOTM0IDUwNS4yMzMgMTE4LjAyOCA1MTYuMzA4IDExOC4wMjhDNTI1LjUzOCAxMTguMDI4IDUzMi4zNTQgMTE0LjYyIDUzNi43NTcgMTA2LjI0M0w1NDguOTY4IDExNC4zMzZDNTQyLjQzNiAxMjYuNDA1IDUyOS43OTkgMTMyLjY1NCA1MTYuNTkzIDEzMi42NTRDNDk0LjE1NyAxMzIuNjU0IDQ3Ni44MzMgMTE1Ljc1NiA0NzYuODMzIDkzLjE3ODhDNDc2LjgzMyA3MS43MzcxIDQ5My4wMjEgNTMuODQ1NyA1MTUuMDMxIDUzLjg0NTdDNTM4LjYwMiA1My44NDU3IDU1MS45NSA3MC4xNzUyIDU1MS45NSA5My4wMzY1QzU1MS45NSA5My43NDY4IDU1MS45NSA5Ni40NDQ1IDU1MS42NjUgOTguMjkwNkg0OTQuMTU3Wk00OTUuMDA5IDg1LjUxMDZINTM0Ljc2OUM1MzQuMiA3NC43MTkxIDUyNS41MzggNjguMzI5IDUxNS4wMzEgNjguMzI5QzUwNC42NjUgNjguMzI5IDQ5Ni41NzEgNzUuMTQ1MSA0OTUuMDA5IDg1LjUxMDZaIiBmaWxsPSIjMDMwODBBIi8+CjxwYXRoIGQ9Ik02MTEuNjIzIDg4Ljc3NjdDNjExLjYyMyA3Ny45ODUyIDYwNi41MTIgNjkuODkxNSA1OTQuODY3IDY5Ljg5MTVDNTg0LjIxOCA2OS44OTE1IDU3Ny40MDIgNzcuNTU5MiA1NzcuNDAyIDg5LjA2MDVWMTMxLjIzNEg1NjAuNTA0VjU1LjQwNzZINTc2Ljk3N1Y2NS42MzEzQzU4NC4yMTggNTUuODMzOCA1OTQuMTU4IDUzLjg0NTcgNjAwLjEyMSA1My44NDU3QzYxOS40MzQgNTMuODQ1NyA2MjguNTIxIDY3LjMzNSA2MjguNTIxIDg0LjUxNjVWMTMxLjIzNEg2MTEuNjIzVjg4Ljc3NjdaIiBmaWxsPSIjMDMwODBBIi8+CjxwYXRoIGQ9Ik02ODAuODE5IDcyLjQ0ODdDNjc5LjQgNzIuMTY0NCA2NzYuODQzIDcyLjAyMjYgNjc1Ljk5MiA3Mi4wMjI2QzY2My4wNyA3Mi4wMjI2IDY1Ni4yNTQgNzkuNjkwMyA2NTYuMjU0IDkyLjc1NDFWMTMxLjIzNUg2MzkuMzU2VjU1LjQwOTFINjU1LjgyOVY2Ny40Nzg4QzY2MC41MTQgNTguOTU4OSA2NjguNDY2IDU0LjY5ODcgNjc2LjcwMSA1NC42OTg3QzY3Ny42OTUgNTQuNjk4NyA2NzkuODI1IDU0Ljg0MTIgNjgwLjgxOSA1NS4xMjQ4VjcyLjQ0ODdaIiBmaWxsPSIjMDMwODBBIi8+CjxwYXRoIGQ9Ik03MjIuOTkyIDUzLjg0NTdDNzQ0LjcxNyA1My44NDU3IDc2Mi43NTEgNzAuNjAxMyA3NjIuNzUxIDkyLjg5NDZDNzYyLjc1MSAxMTUuMzMgNzQ1LjE0NCAxMzIuNTEyIDcyMi44NTEgMTMyLjUxMkM3MDAuOTgzIDEzMi41MTIgNjgyLjgwNyAxMTUuNjE0IDY4Mi44MDcgOTMuMTc4OEM2ODIuODA3IDcwLjc0MzcgNzAwLjk4MyA1My44NDU3IDcyMi45OTIgNTMuODQ1N1pNNzIyLjk5MiAxMTcuMTc2QzczNi43NjUgMTE3LjE3NiA3NDUuNTY5IDEwNi4yNDMgNzQ1LjU2OSA5My4xNzg4Qzc0NS41NjkgODAuMTE1MSA3MzYuNjI0IDY5LjE4MTIgNzIyLjg1MSA2OS4xODEyQzcwOS4yMTggNjkuMTgxMiA3MDAuMTMxIDc5LjgzMDggNzAwLjEzMSA5Mi44OTQ2QzcwMC4xMzEgMTA1LjgxNyA3MDkuMjE4IDExNy4xNzYgNzIyLjk5MiAxMTcuMTc2WiIgZmlsbD0iIzAzMDgwQSIvPgo8cGF0aCBkPSJNNzg3LjYzOSA5Ny44NjcxQzc4Ny42MzkgMTA4LjY1OSA3OTIuNzUxIDExNi43NTIgODA0LjM5NSAxMTYuNzUyQzgxNS4wNDQgMTE2Ljc1MiA4MjEuODYgMTA5LjA4NSA4MjEuODYgOTcuNTgyOFY1NS40MTAzSDgzOC43NThWMTMxLjIzNkg4MjIuMjg2VjEyMS4wMTNDODE1LjA0NCAxMzAuODEgODA1LjEwNCAxMzIuNzk4IDc5OS4xNDIgMTMyLjc5OEM3ODAuMTE0IDEzMi43OTggNzcwLjc0MSAxMTkuMzA4IDc3MC43NDEgMTAxLjk4NVY1NS40MTAySDc4Ny42MzlWOTcuODY3MVoiIGZpbGw9IiMwMzA4MEEiLz4KPHBhdGggZD0iTTg3OC44MDUgMTA0LjExM0M4NzguODA1IDExMy40ODUgODgzLjQ5MSAxMTYuNzUgODkxLjg2OSAxMTYuNzVDODkzLjQzMSAxMTYuNzUgODk1LjEzNSAxMTYuNjA5IDg5Ny4yNjUgMTE2LjE4M1YxMzAuNTI0Qzg5NC4yODMgMTMxLjY2IDg5MC4zMDcgMTMyLjA4NiA4ODguMTc3IDEzMi4wODZDODcxLjg0NyAxMzIuMDg2IDg2MS45MDggMTIzLjU2NiA4NjEuOTA4IDEwNi44MTFWNzAuNjAxOEg4NDcuOTkyVjU1LjQwODJIODYxLjkwOFYzMS45Nzg1SDg3OC44MDVWNTUuNDA4Mkg4OTcuNDA3VjcwLjYwMThIODc4LjgwNVYxMDQuMTEzWiIgZmlsbD0iIzAzMDgwQSIvPgo8cGF0aCBkPSJNOTE3LjMxNiA5OC4yOTA2QzkxNy42MDEgMTA5LjkzNCA5MjguMzkyIDExOC4wMjggOTM5LjQ2OCAxMTguMDI4Qzk0OC42OTcgMTE4LjAyOCA5NTUuNTEzIDExNC42MiA5NTkuOTE2IDEwNi4yNDNMOTcyLjEyNyAxMTQuMzM2Qzk2NS41OTUgMTI2LjQwNSA5NTIuOTU4IDEzMi42NTQgOTM5Ljc1MiAxMzIuNjU0QzkxNy4zMTYgMTMyLjY1NCA4OTkuOTkzIDExNS43NTYgODk5Ljk5MyA5My4xNzg4Qzg5OS45OTMgNzEuNzM3MSA5MTYuMTggNTMuODQ1NyA5MzguMTkgNTMuODQ1N0M5NjEuNzYxIDUzLjg0NTcgOTc1LjEwOSA3MC4xNzUyIDk3NS4xMDkgOTMuMDM2NUM5NzUuMTA5IDkzLjc0NjggOTc1LjEwOSA5Ni40NDQ1IDk3NC44MjUgOTguMjkwNkg5MTcuMzE2Wk05MTguMTY4IDg1LjUxMDZIOTU3LjkyOEM5NTcuMzU5IDc0LjcxOTEgOTQ4LjY5NyA2OC4zMjkgOTM4LjE5IDY4LjMyOUM5MjcuODI0IDY4LjMyOSA5MTkuNzMxIDc1LjE0NTEgOTE4LjE2OCA4NS41MTA2WiIgZmlsbD0iIzAzMDgwQSIvPgo8cGF0aCBkPSJNMTAyNCA3Mi40NDg3QzEwMjIuNTggNzIuMTY0NCAxMDIwLjAyIDcyLjAyMjYgMTAxOS4xNyA3Mi4wMjI2QzEwMDYuMjUgNzIuMDIyNiA5OTkuNDM0IDc5LjY5MDMgOTk5LjQzNCA5Mi43NTQxVjEzMS4yMzVIOTgyLjUzNlY1NS40MDkxSDk5OS4wMDhWNjcuNDc4OEMxMDAzLjY5IDU4Ljk1ODkgMTAxMS42NSA1NC42OTg3IDEwMTkuODggNTQuNjk4N0MxMDIwLjg4IDU0LjY5ODcgMTAyMyA1NC44NDEyIDEwMjQgNTUuMTI0OFY3Mi40NDg3WiIgZmlsbD0iIzAzMDgwQSIvPgo8L3N2Zz4K', 'Together AI': 'data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0iVVRGLTgiPz4KPHN2ZyBpZD0iTGF5ZXJfMSIgZGF0YS1uYW1lPSJMYXllciAxIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAxMTQ2LjUyIDI0MS40MiI+CiAgPGc+CiAgICA8cGF0aCBkPSJNMzExLjEzLDk0LjI3aDEyLjQ5di00My4yaDE3LjJ2NDMuMmgxOS42NXYxNS4xNWgtMTkuNjV2ODEuMDdoLTE3LjJ2LTgxLjA3aC0xMi40OXYtMTUuMTVaIi8+CiAgICA8cGF0aCBkPSJNNDA3Ljk2LDkxLjgxYzI3LjQzLDAsNDkuOTUsMjIuNzIsNDkuOTUsNTAuNTdzLTIyLjUyLDUwLjU3LTQ5Ljk1LDUwLjU3LTQ5Ljk1LTIyLjczLTQ5Ljk1LTUwLjU3LDIyLjUyLTUwLjU3LDQ5Ljk1LTUwLjU3Wk00MDcuOTYsMTc2Ljk4YzE4LjYzLDAsMzMuMTctMTQuNzQsMzMuMTctMzQuNnMtMTQuNTQtMzQuNi0zMy4xNy0zNC42LTMzLjE3LDE0Ljc0LTMzLjE3LDM0LjYsMTQuNTQsMzQuNiwzMy4xNywzNC42WiIvPgogICAgPHBhdGggZD0iTTUxNC4xNiwyNDEuNDJjLTIzLjc1LDAtNDYuODgtMTYuNTgtNDYuODgtNDMuNjFoMTYuNzljMS40MywxOC4yMiwxNC4zMywyNy44NCwzMC4xLDI3Ljg0LDE4LjIyLDAsMzIuMTQtMTIuNjksMzIuMTQtMzMuOTl2LTE3Ljc2Yy02LjU1LDExLjg3LTIwLjg4LDE5LjA0LTMzLjc4LDE5LjA0LTI3LjQzLDAtNDguMzEtMjIuNTItNDguMzEtNTAuNTdzMjAuODgtNTAuNTcsNDguMzEtNTAuNTdjMTIuOSwwLDI3LjIzLDcuMTYsMzMuNzgsMTkuMDR2LTE2LjU4aDE3LjJ2OTcuNGMwLDI4Ljg3LTIyLjExLDQ5Ljc1LTQ5LjM0LDQ5Ljc1Wk01MTQuMzYsMTc2Ljk4YzE4LjYzLDAsMzMuMTctMTQuNzQsMzMuMTctMzQuNnMtMTQuNTQtMzQuNi0zMy4xNy0zNC42LTMzLjE3LDE0Ljc0LTMzLjE3LDM0LjYsMTQuNTQsMzQuNiwzMy4xNywzNC42WiIvPgogICAgPHBhdGggZD0iTTY1Ni40MSwxNTcuMTJsMTMuOTIsNy43OGMtOS42MiwxOC4wMi0yNiwyOC4wNS00NC44NCwyOC4wNS0yNy4wMiwwLTQ5LjEzLTIyLjczLTQ5LjEzLTUwLjU3czIyLjExLTUwLjU3LDQ5LjEzLTUwLjU3LDQ2Ljg4LDE5LjY1LDQ2Ljg4LDU0LjA1aC03OS40M2MxLjY0LDE4LjQzLDE1Ljc3LDMxLjEyLDMyLjU1LDMxLjEyczI0LjE2LTcuMTcsMzAuOTEtMTkuODZaTTU5My45NywxMzIuMTVoNjAuMTljLTIuMDUtMTMuNzItMTIuMjgtMjQuNzctMjguNjYtMjQuNzctMTUuMTUsMC0yNy40NCwxMC4wMy0zMS41MywyNC43N1oiLz4KICAgIDxwYXRoIGQ9Ik02NzQuMjMsOTQuMjdoMTIuNDl2LTQzLjJoMTcuMnY0My4yaDE5LjY1djE1LjE1aC0xOS42NXY4MS4wN2gtMTcuMnYtODEuMDdoLTEyLjQ5di0xNS4xNVoiLz4KICAgIDxwYXRoIGQ9Ik03NzIuNjYsMTA3LjE3Yy0xNS4xNSwwLTI1Ljc5LDExLjY3LTI1Ljc5LDMwLjcxdjUyLjYyaC0xNy4yVjUxLjA3aDE3LjJ2NTguMTVjNi41NS0xMC40NCwxNy4yLTE3LjQsMzEuNTMtMTcuNCwyMi4xMSwwLDMzLjk5LDE1Ljc3LDMzLjk5LDM0LjR2NjQuMjhoLTE3LjJ2LTU5Ljk4YzAtMTQuNzQtOC4zOS0yMy4zNC0yMi41Mi0yMy4zNFoiLz4KICAgIDxwYXRoIGQ9Ik05MDQuNzQsMTU3LjEybDEzLjkyLDcuNzhjLTkuNjIsMTguMDItMjYsMjguMDUtNDQuODQsMjguMDUtMjcuMDIsMC00OS4xMy0yMi43My00OS4xMy01MC41N3MyMi4xMS01MC41Nyw0OS4xMy01MC41Nyw0Ni44OCwxOS42NSw0Ni44OCw1NC4wNWgtNzkuNDNjMS42NCwxOC40MywxNS43NywzMS4xMiwzMi41NSwzMS4xMnMyNC4xNi03LjE3LDMwLjkxLTE5Ljg2Wk04NDIuMywxMzIuMTVoNjAuMTljLTIuMDUtMTMuNzItMTIuMjgtMjQuNzctMjguNjYtMjQuNzctMTUuMTUsMC0yNy40NCwxMC4wMy0zMS41MywyNC43N1oiLz4KICAgIDxwYXRoIGQ9Ik05ODUuOTUsMTEzLjFjLTMuMjgtMi44Ny04LjE5LTQuMy0xMy4xLTQuMy0xNC4zMywwLTIyLjUyLDEyLjQ5LTIyLjUyLDI5LjI4djUyLjQxaC0xNy4ydi05Ni4yMmgxNy4ydjE2LjM4YzQuNzEtMTAuNDQsMTQuMTMtMTguNDMsMjYuNjItMTguNDMsNi4xNCwwLDExLjY3LDIuMDUsMTUuMTUsNC43MWwtNi4xNCwxNi4xN1oiLz4KICAgIDxwYXRoIGQ9Ik0xMTA3LDk0LjI3djk2LjIyaC0xNy4ydi0xNi41OGMtNi41NSwxMS44Ny0yMC44OCwxOS4wNC0zMy43OCwxOS4wNC0yNy40NCwwLTQ4LjMxLTIyLjUyLTQ4LjMxLTUwLjU3czIwLjg4LTUwLjU3LDQ4LjMxLTUwLjU3YzEyLjksMCwyNy4yMyw3LjE2LDMzLjc4LDE5LjA0di0xNi41OGgxNy4yWk0xMDU3Ljg2LDE3Ni45OGMxOC42MywwLDMzLjE3LTE0Ljc0LDMzLjE3LTM0LjZzLTE0LjU0LTM0LjYtMzMuMTctMzQuNi0zMy4xNywxNC43NC0zMy4xNywzNC42LDE0LjU0LDM0LjYsMzMuMTcsMzQuNloiLz4KICAgIDxwYXRoIGQ9Ik0xMTQzLjY1LDk0LjI3djk2LjIyaC0xNy4ydi05Ni4yMmgxNy4yWiIvPgogICAgPHBhdGggZD0iTTExMjMuNTksNjAuNjhjMC02LjE0LDUuMzItMTEuNDcsMTEuNDYtMTEuNDdzMTEuNDYsNS4zMywxMS40NiwxMS40Ny01LjEyLDExLjQ2LTExLjQ2LDExLjQ2LTExLjQ2LTUuMTItMTEuNDYtMTEuNDZaIi8+CiAgICA8cGF0aCBkPSJNOTc1LjY0LDE4MC4yNmMwLTYuMTQsNS4zMi0xMS40NywxMS40Ni0xMS40N3MxMS40Niw1LjMzLDExLjQ2LDExLjQ3LTUuMTIsMTEuNDYtMTEuNDYsMTEuNDYtMTEuNDYtNS4xMi0xMS40Ni0xMS40NloiLz4KICA8L2c+CiAgPGc+CiAgICA8cGF0aCBkPSJNMjUwLjEsMzIuMzVDMjMyLjI0LDEuNDEsMTkyLjY4LTkuMTgsMTYxLjc0LDguNjhjLTE5LjQ5LDExLjI1LTMwLjg0LDMwLjk4LTMyLjE1LDUxLjg2bDY0LjUzLjA4djguMmgtNjQuNTNjLjYsOS42NiwzLjMxLDE5LjI2LDguNDgsMjguMjEsMTcuODYsMzAuOTQsNTcuNDIsNDEuNTQsODguMzYsMjMuNjcsMzAuOTQtMTcuODYsNDEuNTQtNTcuNDIsMjMuNjctODguMzZaIi8+CiAgICA8cGF0aCBkPSJNOC42OCwzMi40MkMtOS4xOCw2My4zNiwxLjQxLDEwMi45MSwzMi4zNSwxMjAuNzhjMTkuNDksMTEuMjUsNDIuMjQsMTEuMjIsNjAuOTksMS45MWwtMzIuMTktNTUuOTIsNy4xMS00LjA5LDMyLjI2LDU1Ljg4YzguMDYtNS4zNSwxNS4wMi0xMi41LDIwLjE5LTIxLjQ1LDE3Ljg2LTMwLjk0LDcuMjYtNzAuNS0yMy42OC04OC4zNkM2Ni4xLTkuMTIsMjYuNTQsMS40OCw4LjY4LDMyLjQyWiIvPgogICAgPHBhdGggZD0iTTEyOS4zNywyNDEuNDJjMzUuNzIsMCw2NC42OC0yOC45Niw2NC42OC02NC42OCwwLTIyLjUtMTEuNDEtNDIuMTktMjguODQtNTMuNzhsLTMyLjMzLDU1Ljg0LTcuMS00LjExLDMyLjI2LTU1Ljg4Yy04LjY2LTQuMzEtMTguMzMtNi43Ni0yOC42Ny02Ljc2LTM1LjcyLDAtNjQuNjgsMjguOTYtNjQuNjgsNjQuNjgsMCwzNS43MiwyOC45Niw2NC42OCw2NC42OCw2NC42OFoiLz4KICA8L2c+Cjwvc3ZnPg==', 'Cohere': 'data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMTkxOCIgaGVpZ2h0PSIzMjAiIHZpZXdCb3g9IjAgMCAxOTE4IDMyMCIgZmlsbD0ibm9uZSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj48ZyBpZD0id29yZG1hcmsiPjxwYXRoIGQ9Ik01NDAuMzQ3IDMxOS45MzdDNTg3Ljg4MiAzMTkuOTM3IDYyOS40ODIgMjk2LjE2OCA2NDUuOTI4IDI0OC4xODNDNjQ5LjEyMiAyMzguNTczIDY0NC41NDIgMjMyLjE4OCA2MzUuNDE1IDIzMi4xODhINjE3LjU4MkM2MDkuMzU4IDIzMi4xODggNjAzLjg3NyAyMzUuODMyIDYwMC4yIDI0My42MDVDNTg2LjA0MyAyNzEuNSA1NjYuMzcyIDI4MS41MjggNTQxLjcwMiAyODEuNTI4QzQ5Ny44MTIgMjgxLjUyOCA0NzAuODUyIDI1MC44OTIgNDcwLjg1MiAxOTkuNzEzQzQ3MC44NTIgMTQ4LjUzNSA0OTguNzQ3IDExNy45IDU0MC43NjcgMTE3LjlDNTY2LjM3MiAxMTcuOSA1ODcuMzk3IDEyOC44NjUgNjAwLjY1MiAxNTQuOTIyQzYwNC43OCAxNjIuNjkzIDYwOS43NzcgMTY2LjMzOCA2MTguMDMzIDE2Ni4zMzhINjM1Ljg2N0M2NDQuOTkzIDE2Ni4zMzggNjQ5LjU3MiAxNjAuNDAzIDY0Ni4zOCAxNTEuNjk3QzYyNy4xOTIgOTkuNTgzMyA1ODQuMjA1IDc5LjQ5MzMgNTQwLjM0NyA3OS40OTMzQzQ3NC4wNzcgNzkuNDkzMyA0MjQuNzA1IDEyOC40MTMgNDI0LjcwNSAxOTkuNzE1QzQyNC43MDUgMjcxLjAxNyA0NzEuNzg3IDMxOS45MzggNTQwLjM0NyAzMTkuOTM4VjMxOS45MzdaTTE3MzYuNDcgMTc4LjY4OEMxNzQyLjQgMTM5LjgzIDE3NjguOTEgMTE1LjYxIDE4MDUuMDMgMTE1LjYxQzE4NDEuMTUgMTE1LjYxIDE4NjguMTEgMTQwLjI4IDE4NzEuMjkgMTc4LjY4OEgxNzM2LjQ3Wk0xODA2Ljg3IDMxOS45MzdDMTg0OC45MiAzMTkuOTM3IDE4OTAuOTcgMzAwLjI5NyAxOTExLjU1IDI1NS45NTVDMTkxNi41NyAyNDUuNDQyIDE5MTIgMjM4LjEyMiAxOTAyLjg3IDIzOC4xMjJIMTg4NS45N0MxODc3Ljc1IDIzOC4xMjIgMTg3Mi43MiAyNDEuNzY1IDE4NjguNTkgMjQ5LjA4NUMxODU0Ljg4IDI3My4zMDMgMTgzMS4xMiAyODMuMzY1IDE4MDYuODkgMjgzLjM2NUMxNzY1LjI5IDI4My4zNjUgMTczOC4zMyAyNTUuMDIgMTczNS4xNSAyMDguODcySDE5MDIuOTFDMTkxMi4wMyAyMDguODcyIDE5MTggMjAzLjg0MiAxOTE4IDE5NC4yMzJDMTkxNi4xNiAxMjIuNDc4IDE4NjkuNTYgNzkuNTIzMyAxODA1LjA5IDc5LjUyMzNDMTc0MC42MyA3OS41MjMzIDE2ODkuNDUgMTI2LjE1NSAxNjg5LjQ1IDE5OS43NDVDMTY4OS40NSAyNzMuMzM1IDE3MzkuMjggMzE5Ljk2NyAxODA2LjkzIDMxOS45NjdMMTgwNi44NyAzMTkuOTM1VjMxOS45MzdaTTE1NDAuODUgMjA1LjY4SDE1NTUuOTVDMTU2NS4wNyAyMDUuNjggMTU3MC4xMSAyMDAuNjUgMTU3MS40OSAxOTEuMDM4QzE1ODAuMiAxMjkuMjgzIDE2MTYuMzUgMTIxLjA5MiAxNjU0Ljc5IDEyMi45M0MxNjYzLjAxIDEyMy4zMTcgMTY2OS43NSAxMTYuOTk3IDE2NjkuNzUgMTA4Ljc0Vjk0LjU4MzNDMTY2OS43NSA4NS40NTY3IDE2NjUuMTcgNzkuOTQzMyAxNjU2LjA0IDc5LjQ5MTdDMTYyMi4wMSA3OC4yMDE3IDE1OTEuNjggODkuODc1IDE1NzQuMTMgMTIyLjkzQzE1NzMuMTYgMTI0LjczNyAxNTcwLjQ1IDEyNC4yNTIgMTU3MC4yMyAxMjIuMjJMMTU2Ny4zOSA5Ny4yOTE3QzE1NjYuNDkgODguMTY1IDE1NjEuNDUgODMuNTg2NyAxNTUyLjI5IDgzLjU4NjdIMTQ4My4yOUMxNDc1LjIzIDgzLjU4NjcgMTQ2OC42NSA5MC4xMzMzIDE0NjguNjUgOTguMjI2N1YxMDUuOTk4QzE0NjguNjUgMTE0LjA2IDE0NzUuMiAxMjAuNjM4IDE0ODMuMjkgMTIwLjYzOEgxNTExLjY0QzE1MTkuNjkgMTIwLjYzOCAxNTI2LjI4IDEyNy4xODUgMTUyNi4yOCAxMzUuMjc4VjE5MS4wMzVDMTUyNi4yOCAxOTkuMDk4IDE1MzIuODMgMjA1LjY3NyAxNTQwLjkyIDIwNS42NzdIMTU0MC44NVYyMDUuNjhaTTE0NzkuMTYgMzE1LjM4OEgxNjIyLjIxQzE2MzEuMzMgMzE1LjM4OCAxNjM2Ljg1IDMwOS45MDcgMTYzNi44NSAzMDAuNzQ4VjI5Mi45NzdDMTYzNi44NSAyODMuODUgMTYzMS4zNyAyNzguMzM1IDE2MjIuMjEgMjc4LjMzNUgxNTg1LjY0QzE1NzYuNTIgMjc4LjMzNSAxNTcxIDI3Mi44NTMgMTU3MSAyNjMuNjk1VjIzOC41NDJDMTU3MSAyMjkuNDE1IDE1NjUuNTIgMjIzLjkgMTU1Ni4zNiAyMjMuOUgxNTQwLjgxQzE1MzEuNjkgMjIzLjkgMTUyNi4xNyAyMjkuMzgzIDE1MjYuMTcgMjM4LjU0MlYyNjMuNjk1QzE1MjYuMTcgMjcyLjgyMiAxNTIwLjY5IDI3OC4zMzUgMTUxMS41MyAyNzguMzM1SDE0NzkuMDlDMTQ2OS45NyAyNzguMzM1IDE0NjQuNDUgMjgzLjgxOCAxNDY0LjQ1IDI5Mi45NzdWMzAwLjc0OEMxNDY0LjQ1IDMwOS44NzUgMTQ2OS45MyAzMTUuMzg4IDE0NzkuMDkgMzE1LjM4OEgxNDc5LjE2Wk0xMjU4LjM5IDE3OC43MkMxMjY0LjMyIDEzOS44NjIgMTI5MC44MyAxMTUuNjQyIDEzMjYuOTUgMTE1LjY0MkMxMzYzLjA3IDExNS42NDIgMTM5MC4wMyAxNDAuMzEyIDEzOTMuMjEgMTc4LjcySDEyNTguMzlaTTEzMjguNzkgMzE5Ljk2OEMxMzcwLjg0IDMxOS45NjggMTQxMi44OSAzMDAuMzI4IDE0MzMuNDcgMjU1Ljk4N0MxNDM4LjQ5IDI0NS40NzUgMTQzMy45MiAyMzguMTUzIDE0MjQuNzkgMjM4LjE1M0gxNDA3Ljg5QzEzOTkuNjcgMjM4LjE1MyAxMzk0LjY0IDI0MS43OTcgMTM5MC41MSAyNDkuMTE4QzEzNzYuOCAyNzMuMzM3IDEzNTMuMDQgMjgzLjM5OCAxMzI4LjgyIDI4My4zOThDMTI4Ny4yMiAyODMuMzk4IDEyNjAuMjYgMjU1LjA1MiAxMjU3LjA3IDIwOC45MDNIMTQyNC44M0MxNDMzLjk1IDIwOC45MDMgMTQzOS45MiAyMDMuODczIDE0MzkuOTIgMTk0LjI2M0MxNDM4LjA4IDEyMi41MSAxMzkxLjQ4IDc5LjU1NjcgMTMyNy4wMSA3OS41NTY3QzEyNjIuNTQgNzkuNTU2NyAxMjExLjM3IDEyNi4xODggMTIxMS4zNyAxOTkuNzc4QzEyMTEuMzcgMjczLjM2OCAxMjYxLjE5IDMyMCAxMzI4Ljg1IDMyMEwxMzI4Ljc5IDMxOS45NjhaTTc5OS45NzggMzE5Ljk2OEM4NjguNTM4IDMxOS45NjggOTE3LjQ1OCAyNjkuMjQyIDkxNy40NTggMTk5Ljc0N0M5MTcuNDU4IDEzMC4yNTIgODY4LjUzOCA3OS41MjUgNzk5Ljk3OCA3OS41MjVDNzMxLjQxOCA3OS41MjUgNjgyLjQ5NyAxMzEuMTg3IDY4Mi40OTcgMTk5Ljc0N0M2ODIuNDk3IDIxNS43NDIgNjg1LjIzOCAyMzMuNTc1IDY5My40NjIgMjUzLjIxM0M2OTcuNTkgMjYyLjgyMyA3MDUuMzYgMjY0LjE3OCA3MTMuNTg1IDI1OC4yNDNMNzI2LjgzOCAyNDguNjMzQzczMy43MDggMjQzLjYwMyA3MzUuNTE1IDIzNy42NyA3MzMuMjIzIDIyOC45OTNDNzI5LjU4IDIxNy41NzggNzI4LjY0NSAyMDcuNTE3IDcyOC42NDUgMTk4Ljg0MkM3MjguNjQ1IDE1MC44NTcgNzU3LjQ0MiAxMTcuOTMyIDc5OS45NDcgMTE3LjkzMkM4NDIuNDUyIDExNy45MzIgODcxLjI0NyAxNTAuMzczIDg3MS4yNDcgMTk5Ljc0N0M4NzEuMjQ3IDI0OS4xMiA4NDIuOTAyIDI4MS41NiA4MDAuODUgMjgxLjU2Qzc4Ni4yMDggMjgxLjU2IDc3Mi41MDMgMjc4LjgxOCA3NTYuMDU3IDI2Ni40NjhDNzQ5LjE4NyAyNjAuOTg1IDc0Mi44MDMgMjYwLjA4MyA3MzUuNDgyIDI2NS41NjVMNzI1LjQyIDI3Mi44ODVDNzE3LjE5NyAyNzguODE4IDcxNi4yOTMgMjg3LjA0MiA3MjQuMDMzIDI5My40NkM3NDcuOCAzMTIuNjQ4IDc3NS4yMTIgMzE5Ljk2OCA3OTkuOTEzIDMxOS45NjhINzk5Ljk3OFpNOTc1LjQ3MyAzMTUuMzg4SDk5MC41NjVDOTk4LjYyOCAzMTUuMzg4IDEwMDUuMjEgMzA4Ljg0MyAxMDA1LjIxIDMwMC43NDhWMTkxLjUyM0MxMDA1LjIxIDE0NS4zNzcgMTAyOS44OCAxMTcuOTMzIDEwNjguMjggMTE3LjkzM0MxMTAzLjAyIDExNy45MzMgMTEyMy4xNCAxNDAuNzk3IDExMjMuMTQgMTgyLjg1VjMwMC43ODJDMTEyMy4xNCAzMDguODQ1IDExMjkuNjkgMzE1LjQyMyAxMTM3Ljc4IDMxNS40MjNIMTE1My4zMkMxMTYxLjM5IDMxNS40MjMgMTE2Ny45NiAzMDguODc3IDExNjcuOTYgMzAwLjc4MlYxNzUuNTNDMTE2Ny45NiAxMTMuODM4IDExMzYuNDMgNzkuNTU4MyAxMDgyLjk2IDc5LjU1ODNDMTA0Ni41NSA3OS41NTgzIDEwMjUuMDQgOTQuNDU2NyAxMDA4Ljk4IDExNS4xOTNDMTAwNy43NiAxMTYuNzczIDEwMDUuMjcgMTE1LjkwMyAxMDA1LjI3IDExMy45MzVWMTQuNjRDMTAwNS4xNyA2LjU0NSA5OTguNjI4IDAgOTkwLjU2NyAwSDk3NS40NzVDOTY3LjQxMyAwIDk2MC44MzUgNi41NDY2NyA5NjAuODM1IDE0LjY0VjMwMC43NDdDOTYwLjgzNSAzMDguODA4IDk2Ny4zODIgMzE1LjM4NyA5NzUuNDc1IDMxNS4zODdMOTc1LjQ3MyAzMTUuMzg4WiIgZmlsbD0iIzE3MTcxQyIgLz48L2c+PGcgaWQ9InN5bWJvbCI+PHBhdGggZD0iTTEwMy42NzQgMTkwLjUyOUMxMTIuMjg3IDE5MC41MjkgMTI5LjQyIDE5MC4wNTcgMTUzLjEwMyAxODAuMzA2QzE4MC43MDEgMTY4Ljk0NCAyMzUuNjA2IDE0OC4zMTggMjc1LjIxMyAxMjcuMTMyQzMwMi45MTQgMTEyLjMxNCAzMTUuMDU2IDkyLjcxNTIgMzE1LjA1NiA2Ni4zMjM1QzMxNS4wNTcgMjkuNjk0MiAyODUuMzY0IDEuMjIxMTFlLTA4IDI0OC43MzMgMS4yMjExMWUtMDhIOTUuMjY0MkM0Mi42NTE3IC0wLjAwMDgzMzMyMyAwIDQyLjY1MDkgMCA5NS4yNjQ0QzAgMTQ3Ljg3OCAzOS45MzQyIDE5MC41MjkgMTAzLjY3NCAxOTAuNTI5WiIgZmlsbD0iIzE3MTcxQyIgLz48cGF0aCBkPSJNMTI5LjYyOCAyNTYuMTY0QzEyOS42MjggMjMwLjM3MyAxNDUuMTU0IDIwNy4xMiAxNjguOTc0IDE5Ny4yMzNMMjE3LjMwNiAxNzcuMTc1QzI2Ni4xOTEgMTU2Ljg4NiAzMjAgMTkyLjgxMyAzMjAgMjQ1Ljc0MkMzMjAgMjg2Ljc1MiAyODYuNzUxIDMxOS45OTIgMjQ1Ljc0MiAzMTkuOTgxTDE5My40MTQgMzE5Ljk2NkMxNTguMTgzIDMxOS45NTcgMTI5LjYyOCAyOTEuMzk0IDEyOS42MjggMjU2LjE2M1YyNTYuMTY0WiIgZmlsbD0iIzE3MTcxQyIgLz48cGF0aCBkPSJNNTQuOTE3NSAyMDMuMDUzSDU0LjkxNjdDMjQuNTg2NyAyMDMuMDUzIDAgMjI3LjY0MSAwIDI1Ny45NzFWMjY1LjA4NEMwIDI5NS40MTMgMjQuNTg2NyAzMjAgNTQuOTE2NyAzMjBINTQuOTE3NUM4NS4yNDY3IDMyMCAxMDkuODM0IDI5NS40MTMgMTA5LjgzNCAyNjUuMDg0VjI1Ny45NzFDMTA5LjgzNCAyMjcuNjQxIDg1LjI0NzUgMjAzLjA1MyA1NC45MTc1IDIwMy4wNTNaIiBmaWxsPSIjMTcxNzFDIiAvPjwvZz48L3N2Zz4=', 'DeepInfra': 'data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iOTk2IiBoZWlnaHQ9IjE3MSIgdmlld0JveD0iMCAwIDk5NiAxNzEiIGZpbGw9Im5vbmUiIHhtbG5zPSJodHRwOi8vd3d3LnczLm9yZy8yMDAwL3N2ZyI+CjxwYXRoIGQ9Ik0xNi4zMDkxIDU1LjU1NTdDNy4zMjQ4IDU1LjU1NTcgMCA0OC4yMzA5IDAgMzkuMjQ2NkMwIDMwLjI2MjMgNy4zMjQ4IDIyLjkzNzUgMTYuMzA5MSAyMi45Mzc1QzI1LjI5MzQgMjIuOTM3NSAzMi42MTgyIDMwLjI2MjMgMzIuNjE4MiAzOS4yNDY2QzMyLjYxODIgNDguMjMwOSAyNS4yOTM0IDU1LjU1NTcgMTYuMzA5MSA1NS41NTU3Wk0xNi4zMDkxIDI5LjM0NjdDMTAuODcyNyAyOS4zNDY3IDYuNDA5MiAzMy44MTAyIDYuNDA5MiAzOS4yNDY2QzYuNDA5MiA0NC42ODI5IDEwLjg3MjcgNDkuMTQ2NSAxNi4zMDkxIDQ5LjE0NjVDMjEuNzQ1NSA0OS4xNDY1IDI2LjIwOSA0NC42ODI5IDI2LjIwOSAzOS4yNDY2QzI2LjIwOSAzMy44MTAyIDIxLjc0NTUgMjkuMzQ2NyAxNi4zMDkxIDI5LjM0NjdaIiBmaWxsPSIjMkEzMjc1Ii8+CjxwYXRoIGQ9Ik0xNi4zMDkxIDEwMS41NDZDNy4zMjQ4IDEwMS41NDYgMCA5NC4yMjEyIDAgODUuMjM2OUMwIDc2LjI1MjYgNy4zMjQ4IDY4LjkyNzcgMTYuMzA5MSA2OC45Mjc3QzI1LjI5MzQgNjguOTI3NyAzMi42MTgyIDc2LjI1MjYgMzIuNjE4MiA4NS4yMzY5QzMyLjYxODIgOTQuMjIxMiAyNS4yOTM0IDEwMS41NDYgMTYuMzA5MSAxMDEuNTQ2Wk0xNi4zMDkxIDc1LjMzNjlDMTAuODcyNyA3NS4zMzY5IDYuNDA5MiA3OS44MDA1IDYuNDA5MiA4NS4yMzY5QzYuNDA5MiA5MC42NzMyIDEwLjg3MjcgOTUuMTM2NyAxNi4zMDkxIDk1LjEzNjdDMjEuNzQ1NSA5NS4xMzY3IDI2LjIwOSA5MC42NzMyIDI2LjIwOSA4NS4yMzY5QzI2LjIwOSA3OS44MDA1IDIxLjc0NTUgNzUuMzM2OSAxNi4zMDkxIDc1LjMzNjlaIiBmaWxsPSIjMkEzMjc1Ii8+CjxwYXRoIGQ9Ik0xNi4zMDkxIDE0Ny41MTRDNy4zMjQ4IDE0Ny41MTQgMCAxNDAuMTg5IDAgMTMxLjIwNUMwIDEyMi4yMiA3LjMyNDggMTE0Ljg5NiAxNi4zMDkxIDExNC44OTZDMjUuMjkzNCAxMTQuODk2IDMyLjYxODIgMTIyLjIyIDMyLjYxODIgMTMxLjIwNUMzMi42MTgyIDE0MC4xODkgMjUuMjkzNCAxNDcuNTE0IDE2LjMwOTEgMTQ3LjUxNFpNMTYuMzA5MSAxMjEuMzA1QzEwLjg3MjcgMTIxLjMwNSA2LjQwOTIgMTI1Ljc2OCA2LjQwOTIgMTMxLjIwNUM2LjQwOTIgMTM2LjY0MSAxMC44NzI3IDE0MS4xMDQgMTYuMzA5MSAxNDEuMTA0QzIxLjc0NTUgMTQxLjEwNCAyNi4yMDkgMTM2LjY0MSAyNi4yMDkgMTMxLjIwNUMyNi4yMDkgMTI1Ljc2OCAyMS43NDU1IDEyMS4zMDUgMTYuMzA5MSAxMjEuMzA1WiIgZmlsbD0iIzJBMzI3NSIvPgo8cGF0aCBkPSJNMTQwLjMxMyA1NS41NTU3QzEzMS4zMjkgNTUuNTU1NyAxMjQuMDA0IDQ4LjIzMDkgMTI0LjAwNCAzOS4yNDY2QzEyNC4wMDQgMzAuMjYyMyAxMzEuMzI5IDIyLjkzNzUgMTQwLjMxMyAyMi45Mzc1QzE0OS4yOTggMjIuOTM3NSAxNTYuNjIyIDMwLjI2MjMgMTU2LjYyMiAzOS4yNDY2QzE1Ni42MjIgNDguMjMwOSAxNDkuMjk4IDU1LjU1NTcgMTQwLjMxMyA1NS41NTU3Wk0xNDAuMzEzIDI5LjM0NjdDMTM0Ljg3NyAyOS4zNDY3IDEzMC40MTMgMzMuODEwMiAxMzAuNDEzIDM5LjI0NjZDMTMwLjQxMyA0NC42ODI5IDEzNC44NzcgNDkuMTQ2NSAxNDAuMzEzIDQ5LjE0NjVDMTQ1Ljc1IDQ5LjE0NjUgMTUwLjIxMyA0NC42ODI5IDE1MC4yMTMgMzkuMjQ2NkMxNTAuMjEzIDMzLjgxMDIgMTQ1Ljc1IDI5LjM0NjcgMTQwLjMxMyAyOS4zNDY3WiIgZmlsbD0iIzJBMzI3NSIvPgo8cGF0aCBkPSJNMTQwLjMxMyAxMDEuNTQ2QzEzMS4zMjkgMTAxLjU0NiAxMjQuMDA0IDk0LjIyMTIgMTI0LjAwNCA4NS4yMzY5QzEyNC4wMDQgNzYuMjUyNiAxMzEuMzI5IDY4LjkyNzcgMTQwLjMxMyA2OC45Mjc3QzE0OS4yOTggNjguOTI3NyAxNTYuNjIyIDc2LjI1MjYgMTU2LjYyMiA4NS4yMzY5QzE1Ni42MjIgOTQuMjIxMiAxNDkuMjk4IDEwMS41NDYgMTQwLjMxMyAxMDEuNTQ2Wk0xNDAuMzEzIDc1LjMzNjlDMTM0Ljg3NyA3NS4zMzY5IDEzMC40MTMgNzkuODAwNSAxMzAuNDEzIDg1LjIzNjlDMTMwLjQxMyA5MC42NzMyIDEzNC44NzcgOTUuMTM2NyAxNDAuMzEzIDk1LjEzNjdDMTQ1Ljc1IDk1LjEzNjcgMTUwLjIxMyA5MC42NzMyIDE1MC4yMTMgODUuMjM2OUMxNTAuMjEzIDc5LjgwMDUgMTQ1Ljc1IDc1LjMzNjkgMTQwLjMxMyA3NS4zMzY5WiIgZmlsbD0iIzJBMzI3NSIvPgo8cGF0aCBkPSJNMTQwLjMxMyAxNDcuNTE0QzEzMS4zMjkgMTQ3LjUxNCAxMjQuMDA0IDE0MC4xODkgMTI0LjAwNCAxMzEuMjA1QzEyNC4wMDQgMTIyLjIyIDEzMS4zMjkgMTE0Ljg5NiAxNDAuMzEzIDExNC44OTZDMTQ5LjI5OCAxMTQuODk2IDE1Ni42MjIgMTIyLjIyIDE1Ni42MjIgMTMxLjIwNUMxNTYuNjIyIDE0MC4xODkgMTQ5LjI5OCAxNDcuNTE0IDE0MC4zMTMgMTQ3LjUxNFpNMTQwLjMxMyAxMjEuMzA1QzEzNC44NzcgMTIxLjMwNSAxMzAuNDEzIDEyNS43NjggMTMwLjQxMyAxMzEuMjA1QzEzMC40MTMgMTM2LjY0MSAxMzQuODc3IDE0MS4xMDQgMTQwLjMxMyAxNDEuMTA0QzE0NS43NSAxNDEuMTA0IDE1MC4yMTMgMTM2LjY0MSAxNTAuMjEzIDEzMS4yMDVDMTUwLjIxMyAxMjUuNzY4IDE0NS43NSAxMjEuMzA1IDE0MC4zMTMgMTIxLjMwNVoiIGZpbGw9IiMyQTMyNzUiLz4KPHBhdGggZD0iTTc4LjI4NTEgNzguNTg1OUM2OS4zMDA4IDc4LjU4NTkgNjEuOTc2IDcxLjI2MTIgNjEuOTc2IDYyLjI3NjlDNjEuOTc2IDUzLjI5MjYgNjkuMzAwOCA0NS45Njc4IDc4LjI4NTEgNDUuOTY3OEM4Ny4yNjk0IDQ1Ljk2NzggOTQuNTk0MiA1My4yOTI2IDk0LjU5NDIgNjIuMjc2OUM5NC41OTQyIDcxLjI2MTIgODcuMjY5NCA3OC41ODU5IDc4LjI4NTEgNzguNTg1OVpNNzguMjg1MSA1Mi4zNzdDNzIuODQ4NyA1Mi4zNzcgNjguMzg1MiA1Ni44NDA1IDY4LjM4NTIgNjIuMjc2OUM2OC4zODUyIDY3LjcxMzIgNzIuODQ4NyA3Mi4xNzY4IDc4LjI4NTEgNzIuMTc2OEM4My43MjE0IDcyLjE3NjggODguMTg1IDY3LjcxMzIgODguMTg1IDYyLjI3NjlDODguMTg1IDU2Ljg0MDUgODMuNzIxNCA1Mi4zNzcgNzguMjg1MSA1Mi4zNzdaIiBmaWxsPSIjMkEzMjc1Ii8+CjxwYXRoIGQ9Ik03OC4yODUxIDMyLjYxODJDNjkuMzAwOCAzMi42MTgyIDYxLjk3NiAyNS4yOTM0IDYxLjk3NiAxNi4zMDkxQzYxLjk3NiA3LjMyNDc4IDY5LjMwMDggMCA3OC4yODUxIDBDODcuMjY5NCAwIDk0LjU5NDIgNy4zMjQ3OCA5NC41OTQyIDE2LjMwOTFDOTQuNTk0MiAyNS4yOTM0IDg3LjI2OTQgMzIuNjE4MiA3OC4yODUxIDMyLjYxODJaTTc4LjI4NTEgNi40MDkxNkM3Mi44NDg3IDYuNDA5MTYgNjguMzg1MiAxMC44NzI3IDY4LjM4NTIgMTYuMzA5MUM2OC4zODUyIDIxLjc0NTQgNzIuODQ4NyAyNi4yMDkgNzguMjg1MSAyNi4yMDlDODMuNzIxNCAyNi4yMDkgODguMTg1IDIxLjc0NTQgODguMTg1IDE2LjMwOTFDODguMTg1IDEwLjg3MjcgODMuNzIxNCA2LjQwOTE2IDc4LjI4NTEgNi40MDkxNloiIGZpbGw9IiMyQTMyNzUiLz4KPHBhdGggZD0iTTc4LjI4NTEgMTI0LjU3NkM2OS4zMDA4IDEyNC41NzYgNjEuOTc2IDExNy4yNTEgNjEuOTc2IDEwOC4yNjdDNjEuOTc2IDk5LjI4MjggNjkuMzAwOCA5MS45NTggNzguMjg1MSA5MS45NThDODcuMjY5NCA5MS45NTggOTQuNTk0MiA5OS4yODI4IDk0LjU5NDIgMTA4LjI2N0M5NC41OTQyIDExNy4yNTEgODcuMjY5NCAxMjQuNTc2IDc4LjI4NTEgMTI0LjU3NlpNNzguMjg1MSA5OC4zNjcyQzcyLjg0ODcgOTguMzY3MiA2OC4zODUyIDEwMi44MzEgNjguMzg1MiAxMDguMjY3QzY4LjM4NTIgMTEzLjcwMyA3Mi44NDg3IDExOC4xNjcgNzguMjg1MSAxMTguMTY3QzgzLjcyMTQgMTE4LjE2NyA4OC4xODUgMTEzLjcwMyA4OC4xODUgMTA4LjI2N0M4OC4xODUgMTAyLjgzMSA4My43MjE0IDk4LjM2NzIgNzguMjg1MSA5OC4zNjcyWiIgZmlsbD0iIzJBMzI3NSIvPgo8cGF0aCBkPSJNNzguMjg1MSAxNzAuNTQ0QzY5LjMwMDggMTcwLjU0NCA2MS45NzYgMTYzLjIxOSA2MS45NzYgMTU0LjIzNUM2MS45NzYgMTQ1LjI1MSA2OS4zMDA4IDEzNy45MjYgNzguMjg1MSAxMzcuOTI2Qzg3LjI2OTQgMTM3LjkyNiA5NC41OTQyIDE0NS4yNTEgOTQuNTk0MiAxNTQuMjM1Qzk0LjU5NDIgMTYzLjIxOSA4Ny4yNjk0IDE3MC41NDQgNzguMjg1MSAxNzAuNTQ0Wk03OC4yODUxIDE0NC4zMzVDNzIuODQ4NyAxNDQuMzM1IDY4LjM4NTIgMTQ4Ljc5OSA2OC4zODUyIDE1NC4yMzVDNjguMzg1MiAxNTkuNjcxIDcyLjg0ODcgMTY0LjEzNSA3OC4yODUxIDE2NC4xMzVDODMuNzIxNCAxNjQuMTM1IDg4LjE4NSAxNTkuNjcxIDg4LjE4NSAxNTQuMjM1Qzg4LjE4NSAxNDguNzk5IDgzLjcyMTQgMTQ0LjMzNSA3OC4yODUxIDE0NC4zMzVaIiBmaWxsPSIjMkEzMjc1Ii8+CjxwYXRoIGQ9Ik01Mi4zNTkxIDU4LjQyNDlDNTEuNzI5NiA1OC40MjQ5IDUxLjA0MjkgNTguMzEwNSA1MC40MTM0IDU4LjAyNDNMMzkuODI2OCA1My43ODk3QzM3LjA4IDUyLjcwMjQgMzUuNzYzOSA0OS42MTIzIDM2Ljg1MTEgNDYuODY1NUMzNy45Mzg0IDQ0LjExODcgNDEuMDI4NSA0Mi44MDI1IDQzLjc3NTMgNDMuODg5OEw1NC4zNjE5IDQ4LjEyNDRDNTcuMTA4NyA0OS4yMTE3IDU4LjQyNDkgNTIuMzAxOCA1Ny4zMzc3IDU1LjA0ODZDNTYuNDc5MyA1Ny4xMDg3IDU0LjQ3NjQgNTguNDI0OSA1Mi4zNTkxIDU4LjQyNDlaIiBmaWxsPSIjNUE5OUQyIi8+CjxwYXRoIGQ9Ik01Mi4zNTkxIDEwMy41MzRDNTEuNzI5NiAxMDMuNTM0IDUxLjA0MjkgMTAzLjQyIDUwLjQxMzQgMTAzLjEzNEwzOS44MjY4IDk4Ljg5OTFDMzcuMDggOTcuODExOCAzNS43NjM5IDk0LjcyMTcgMzYuODUxMSA5MS45NzQ5QzM3LjkzODQgODkuMjI4MSA0MS4wMjg1IDg3LjkxMTkgNDMuNzc1MyA4OC45OTkyTDU0LjM2MTkgOTMuMjMzOEM1Ny4xMDg3IDk0LjMyMTEgNTguNDI0OSA5Ny40MTEzIDU3LjMzNzcgMTAwLjE1OEM1Ni40NzkzIDEwMi4yMTggNTQuNDc2NCAxMDMuNTM0IDUyLjM1OTEgMTAzLjUzNFoiIGZpbGw9IiM1QTk5RDIiLz4KPHBhdGggZD0iTTExNC42MjQgODAuOTkxM0MxMTMuOTk1IDgwLjk5MTMgMTEzLjMwOCA4MC44NzY5IDExMi42NzkgODAuNTkwOEwxMDIuMDM1IDc2LjM1NjFDOTkuMjg3OSA3NS4yNjg4IDk3Ljk3MTggNzIuMTc4NyA5OS4wNTkgNjkuNDMxOUMxMDAuMTQ2IDY2LjY4NTEgMTAzLjIzNiA2NS4zNjg5IDEwNS45ODMgNjYuNDU2MkwxMTYuNTcgNzAuNjkwOEMxMTkuMzE3IDcxLjc3ODEgMTIwLjYzMyA3NC44NjgyIDExOS41NDYgNzcuNjE1QzExOC42ODcgNzkuNjc1MSAxMTYuNjg0IDgwLjk5MTMgMTE0LjU2NyA4MC45OTEzSDExNC42MjRaIiBmaWxsPSIjNUE5OUQyIi8+CjxwYXRoIGQ9Ik0xMTQuNjI0IDM1Ljg4MTlDMTEzLjk5NSAzNS44ODE5IDExMy4zMDggMzUuNzY3NSAxMTIuNjc5IDM1LjQ4MTRMMTAyLjAzNSAzMS4yNDY3Qzk5LjI4NzkgMzAuMTU5NSA5Ny45NzE4IDI3LjA2OTMgOTkuMDU5IDI0LjMyMjVDMTAwLjE0NiAyMS41NzU3IDEwMy4yMzYgMjAuMjU5NiAxMDUuOTgzIDIxLjM0NjhMMTE2LjU3IDI1LjU4MTVDMTE5LjMxNyAyNi42Njg4IDEyMC42MzMgMjkuNzU4OSAxMTkuNTQ2IDMyLjUwNTdDMTE4LjY4NyAzNC41NjU4IDExNi42ODQgMzUuODgxOSAxMTQuNTY3IDM1Ljg4MTlIMTE0LjYyNFoiIGZpbGw9IiM1QTk5RDIiLz4KPHBhdGggZD0iTTExNC42MjQgMTI2LjA1NUMxMTMuOTk1IDEyNi4wNTUgMTEzLjMwOCAxMjUuOTQgMTEyLjY3OSAxMjUuNjU0TDEwMi4wMzUgMTIxLjQyQzk5LjI4NzkgMTIwLjMzMiA5Ny45NzE4IDExNy4yNDIgOTkuMDU5IDExNC40OTVDMTAwLjE0NiAxMTEuNzQ5IDEwMy4yMzYgMTEwLjQzMiAxMDUuOTgzIDExMS41MkwxMTYuNTcgMTE1Ljc1NEMxMTkuMzE3IDExNi44NDIgMTIwLjYzMyAxMTkuOTMyIDExOS41NDYgMTIyLjY3OUMxMTguNjg3IDEyNC43MzkgMTE2LjY4NCAxMjYuMDU1IDExNC41NjcgMTI2LjA1NUgxMTQuNjI0WiIgZmlsbD0iIzVBOTlEMiIvPgo8cGF0aCBkPSJNNDIuMDA5NCAxMjcuNjc4QzM5Ljg5MjEgMTI3LjY3OCAzNy44ODkyIDEyNi40MTkgMzcuMDMwOSAxMjQuMzAyQzM1Ljk0MzYgMTIxLjU1NSAzNy4yNTk3IDExOC40NjUgNDAuMDA2NSAxMTcuMzc3TDUwLjU5MzIgMTEzLjE0M0M1My4zNCAxMTIuMDU1IDU2LjQzMDEgMTEzLjM3MiA1Ny41MTc0IDExNi4xMThDNTguNjA0NyAxMTguODY1IDU3LjI4ODUgMTIxLjk1NSA1NC41NDE3IDEyMy4wNDNMNDMuOTU1MSAxMjcuMjc3QzQzLjMyNTYgMTI3LjU2MyA0Mi42Mzg5IDEyNy42NzggNDIuMDA5NCAxMjcuNjc4WiIgZmlsbD0iIzVBOTlEMiIvPgo8cGF0aCBkPSJNNDIuMDA5NCA4Mi44MjM0QzM5Ljg5MjEgODIuODIzNCAzNy44ODkyIDgxLjU2NDQgMzcuMDMwOSA3OS40NDcxQzM1Ljk0MzYgNzYuNzAwMyAzNy4yNTk3IDczLjYxMDEgNDAuMDA2NSA3Mi41MjI5TDUwLjU5MzIgNjguMjg4MkM1My4zNCA2Ny4yMDEgNTYuNDMwMSA2OC41MTcxIDU3LjUxNzQgNzEuMjYzOUM1OC42MDQ3IDc0LjAxMDcgNTcuMjg4NSA3Ny4xMDA4IDU0LjU0MTcgNzguMTg4MUw0My45NTUxIDgyLjQyMjhDNDMuMzI1NiA4Mi43MDg5IDQyLjYzODkgODIuODIzNCA0Mi4wMDk0IDgyLjgyMzRaIiBmaWxsPSIjNUE5OUQyIi8+CjxwYXRoIGQ9Ik00Mi4wMDk0IDM1Ljc0MzNDMzkuODkyMSAzNS43NDMzIDM3Ljg4OTIgMzQuNDg0MyAzNy4wMzA5IDMyLjM2N0MzNS45NDM2IDI5LjYyMDIgMzcuMjU5NyAyNi41MzAxIDQwLjAwNjUgMjUuNDQyOEw1MC41OTMyIDIxLjIwODJDNTMuMzQgMjAuMTIwOSA1Ni40MzAxIDIxLjQzNyA1Ny41MTc0IDI0LjE4MzhDNTguNjA0NyAyNi45MzA2IDU3LjI4ODUgMzAuMDIwOCA1NC41NDE3IDMxLjEwODFMNDMuOTU1MSAzNS4zNDI3QzQzLjMyNTYgMzUuNjI4OCA0Mi42Mzg5IDM1Ljc0MzMgNDIuMDA5NCAzNS43NDMzWiIgZmlsbD0iIzVBOTlEMiIvPgo8cGF0aCBkPSJNNTIuMzU5MSAxNTEuNzk4QzUxLjcyOTYgMTUxLjc5OCA1MS4wNDI5IDE1MS42ODQgNTAuNDEzNCAxNTEuMzk3TDM5LjgyNjggMTQ3LjE2M0MzNy4wOCAxNDYuMDc1IDM1Ljc2MzkgMTQyLjk4NSAzNi44NTExIDE0MC4yMzlDMzcuOTM4NCAxMzcuNDkyIDQxLjAyODUgMTM2LjE3NiA0My43NzUzIDEzNy4yNjNMNTQuMzYxOSAxNDEuNDk3QzU3LjEwODcgMTQyLjU4NSA1OC40MjQ5IDE0NS42NzUgNTcuMzM3NyAxNDguNDIyQzU2LjQ3OTMgMTUwLjQ4MiA1NC40NzY0IDE1MS43OTggNTIuMzU5MSAxNTEuNzk4WiIgZmlsbD0iIzVBOTlEMiIvPgo8cGF0aCBkPSJNMTAzLjk4NSA1OC40MjQ5QzEwMS44NjggNTguNDI0OSA5OS44NjUyIDU3LjE2NTkgOTkuMDA2OSA1NS4wNDg2Qzk3LjkxOTYgNTIuMzAxOCA5OS4yMzU3IDQ5LjIxMTcgMTAxLjk4MyA0OC4xMjQ0TDExMi41NjkgNDMuODg5OEMxMTUuMzE2IDQyLjgwMjUgMTE4LjQwNiA0NC4xMTg3IDExOS40OTMgNDYuODY1NUMxMjAuNTgxIDQ5LjYxMjMgMTE5LjI2NCA1Mi43MDI0IDExNi41MTggNTMuNzg5N0wxMDUuOTMxIDU4LjAyNDNDMTA1LjMwMiA1OC4zMTA1IDEwNC42MTUgNTguNDI0OSAxMDMuOTg1IDU4LjQyNDlaIiBmaWxsPSIjNUE5OUQyIi8+CjxwYXRoIGQ9Ik0xMDMuOTg1IDEwMy41MzRDMTAxLjg2OCAxMDMuNTM0IDk5Ljg2NTIgMTAyLjI3NSA5OS4wMDY5IDEwMC4xNThDOTcuOTE5NiA5Ny40MTEzIDk5LjIzNTcgOTQuMzIxMSAxMDEuOTgzIDkzLjIzMzhMMTEyLjU2OSA4OC45OTkyQzExNS4zMTYgODcuOTExOSAxMTguNDA2IDg5LjIyODEgMTE5LjQ5MyA5MS45NzQ5QzEyMC41ODEgOTQuNzIxNyAxMTkuMjY0IDk3LjgxMTggMTE2LjUxOCA5OC44OTkxTDEwNS45MzEgMTAzLjEzNEMxMDUuMzAyIDEwMy40MiAxMDQuNjE1IDEwMy41MzQgMTAzLjk4NSAxMDMuNTM0WiIgZmlsbD0iIzVBOTlEMiIvPgo8cGF0aCBkPSJNMTAzLjk4NSAxNTEuNzk4QzEwMS44NjggMTUxLjc5OCA5OS44NjUyIDE1MC41MzkgOTkuMDA2OSAxNDguNDIyQzk3LjkxOTYgMTQ1LjY3NSA5OS4yMzU3IDE0Mi41ODUgMTAxLjk4MyAxNDEuNDk3TDExMi41NjkgMTM3LjI2M0MxMTUuMzE2IDEzNi4xNzYgMTE4LjQwNiAxMzcuNDkyIDExOS40OTMgMTQwLjIzOUMxMjAuNTgxIDE0Mi45ODUgMTE5LjI2NCAxNDYuMDc1IDExNi41MTggMTQ3LjE2M0wxMDUuOTMxIDE1MS4zOTdDMTA1LjMwMiAxNTEuNjg0IDEwNC42MTUgMTUxLjc5OCAxMDMuOTg1IDE1MS43OThaIiBmaWxsPSIjNUE5OUQyIi8+CjxwYXRoIGQ9Ik0yODIuODYxIDBWMTM0LjM2NEgyNjIuODMyTDI2MS40MDEgMTIyLjQ2MUMyNTQuNzA2IDEzMi44MTkgMjQ0LjAwNSAxMzYuMzEgMjMzLjUzMyAxMzYuMzFDMjA4LjA2OCAxMzYuMzEgMTg4Ljk1NSAxMTkuNDg2IDE4OC45NTUgOTEuMDQ0OEMxODguOTU1IDYxLjIzMDYgMjA3LjcyNCA0NS43Nzk5IDIzMy4wMTggNDUuNzc5OUMyNDIuMTE2IDQ1Ljc3OTkgMjU2LjM2NSA1MC43MDEyIDI2MS40NTkgNTkuNjI4M1YxMS43MzExTDI4Mi44NjEgMFpNMjEwLjQxNCA5MC45ODc2QzIxMC40MTQgMTA2LjA5NSAyMjEuMjg3IDExNi40NTMgMjM0Ljk2MyAxMTYuNDUzQzI0OC42NCAxMTYuNDUzIDI2MC4wMjggMTA2LjYxIDI2MC4wMjggOTAuOTg3NkMyNjAuMDI4IDc1LjM2NTIgMjQ4LjQ2OCA2NS42OTQxIDIzNC45NjMgNjUuNjk0MUMyMjEuNDU4IDY1LjY5NDEgMjEwLjQxNCA3NS4zNjUyIDIxMC40MTQgOTAuOTg3NloiIGZpbGw9IiMwMTAxMDEiLz4KPHBhdGggZD0iTTMyMS42MDIgOTguNzA3NEMzMjMuMDMyIDEwOS40MDggMzMyLjMwMyAxMTcuMTM0IDM0Ny40MSAxMTcuMTM0QzM1NS4zMDcgMTE3LjEzNCAzNjUuNjY1IDExNC4xNTggMzcwLjU4NiAxMDkuMDY1TDM4NC4yNjMgMTIyLjU3QzM3NS4xMDcgMTMyLjAxMiAzNjAuMjI5IDEzNi41OSAzNDcuMDY3IDEzNi41OUMzMTcuMjUzIDEzNi41OSAyOTkuNTEzIDExOC4xNjQgMjk5LjUxMyA5MC40NjdDMjk5LjUxMyA2Mi43NzAyIDMxNy40MjQgNDUuMjAyMSAzNDUuNDY1IDQ1LjIwMjFDMzczLjUwNSA0NS4yMDIxIDM5Mi41MDMgNjMuMTEzNSAzODkuMTI3IDk4LjcwNzRIMzIxLjYwMlpNMzY4LjY0MSA4MS4wMjQ5QzM2Ny4yMSA2OS44MDg4IDM1OC40NTUgNjQuMjAwOCAzNDYuMjA4IDY0LjIwMDhDMzM0LjY0OSA2NC4yMDA4IDMyNS4xNSA2OS44MDg4IDMyMi4wMDIgODEuMDI0OUgzNjguNjk4SDM2OC42NDFaIiBmaWxsPSIjMDEwMTAxIi8+CjxwYXRoIGQ9Ik00MjMuOTI3IDk4LjcwNzRDNDI1LjM1NyAxMDkuNDA4IDQzNC42MjggMTE3LjEzNCA0NDkuNzM1IDExNy4xMzRDNDU3LjYzMiAxMTcuMTM0IDQ2Ny45OSAxMTQuMTU4IDQ3Mi45MTEgMTA5LjA2NUw0ODYuNTg4IDEyMi41N0M0NzcuNDMyIDEzMi4wMTIgNDYyLjU1NCAxMzYuNTkgNDQ5LjM5MiAxMzYuNTlDNDE5LjU3OCAxMzYuNTkgNDAxLjgzOCAxMTguMTY0IDQwMS44MzggOTAuNDY3QzQwMS44MzggNjIuNzcwMiA0MTkuNzQ5IDQ1LjIwMjEgNDQ3Ljc5IDQ1LjIwMjFDNDc1LjgzIDQ1LjIwMjEgNDk0LjgyOCA2My4xMTM1IDQ5MS40NTIgOTguNzA3NEg0MjMuOTI3Wk00NzAuOTA4IDgxLjAyNDlDNDY5LjQ3OCA2OS44MDg4IDQ2MC43MjIgNjQuMjAwOCA0NDguNDc2IDY0LjIwMDhDNDM2LjkxNyA2NC4yMDA4IDQyNy40MTggNjkuODA4OCA0MjQuMjcgODEuMDI0OUg0NzAuOTY2SDQ3MC45MDhaIiBmaWxsPSIjMDEwMTAxIi8+CjxwYXRoIGQ9Ik01MDcuOTI2IDE3MC40OTlWNDcuODY2Nkw1MjkuMzI4IDU5Ljc2OTRDNTM2LjAyMyA1MC4wOTgzIDU0Ny41ODMgNDUuOTIwOSA1NTcuMzY4IDQ1LjkyMDlDNTg0LjAzNSA0NS45MjA5IDYwMS43NzUgNjUuNzIwNyA2MDEuNzc1IDkxLjE4NThDNjAxLjc3NSAxMTYuNjUxIDU4NS44MDkgMTM2LjQ1MSA1NTguMTEyIDEzNi40NTFDNTQ5LjAxNCAxMzYuNDUxIDUzNS40NTEgMTMzLjY0NyA1MjkuMzI4IDEyNC4xNDdWMTcwLjQ0Mkg1MDcuOTI2VjE3MC40OTlaTTU4MC4zNzMgOTEuMTg1OEM1ODAuMzczIDc3LjY4MDcgNTcxLjI3NCA2Ni42MzYzIDU1NS44MjMgNjYuNjM2M0M1NDAuMzczIDY2LjYzNjMgNTMxLjI3NCA3Ny42ODA3IDUzMS4yNzQgOTEuMTg1OEM1MzEuMjc0IDEwNC42OTEgNTQxLjI4OCAxMTUuNzM1IDU1NS44MjMgMTE1LjczNUM1NzAuMzU4IDExNS43MzUgNTgwLjM3MyAxMDQuNjkxIDU4MC4zNzMgOTEuMTg1OFoiIGZpbGw9IiMwMTAxMDEiLz4KPHBhdGggZD0iTTY0MC45MiAxNS4xNzk4QzY0MC45MiAzMS44MzIyIDYxNS42ODQgMzEuODMyMiA2MTUuNjg0IDE1LjE3OThDNjE1LjY4NCAtMS40NzI2OCA2NDAuOTIgLTEuNDcyNjggNjQwLjkyIDE1LjE3OThaIiBmaWxsPSIjMkEzMjc1Ii8+CjxwYXRoIGQ9Ik02MzguOTcgNDcuNDc0Nkg2MTcuNTY4VjEzNC4zNDJINjM4Ljk3VjQ3LjQ3NDZaIiBmaWxsPSIjMkEzMjc1Ii8+CjxwYXRoIGQ9Ik03MjEuOTQ0IDEzNC4zNjNWODkuMDk4QzcyMS45NDQgNzUuOTM2MiA3MTQuNzM0IDY1LjkyMTkgNzAxLjA1NyA2NS45MjE5QzY4Ny4zOCA2NS45MjE5IDY3OC45NjggNzYuOTY2MyA2NzguOTY4IDkwLjEyOFYxMzQuMzYzSDY1Ny43MzhWNDcuNjY3Mkw2NzguMjgxIDU5LjM5ODJDNjg3LjAzNyA1MC44MTQ1IDY5NS44NDkgNDYuNDA4MiA3MDYuNzIyIDQ2LjQwODJDNzI3LjA5NCA0Ni40MDgyIDc0My40MDMgNjEuNjg3MiA3NDMuNDAzIDg4Ljg2OTFWMTM0LjMwNkg3MjIuMDAxTDcyMS45NDQgMTM0LjM2M1oiIGZpbGw9IiMyQTMyNzUiLz4KPHBhdGggZD0iTTc2OC44MTMgMTM0LjM2MVY2Ny44NjYxSDc1Mi42NzZWNDkuMDk2M0g3NjguODEzVjQzLjMxNjZDNzY4LjgxMyAyMC4xNDA1IDc4NC40MzYgOS40Mzk0NSA4MDEuNzc1IDkuNDM5NDVDODA5LjMyOSA5LjQzOTQ1IDgxNy4yMjYgMTEuOTAwMSA4MjQuMjA3IDE2LjQ3ODFMODE2LjMxIDMyLjQ0MzhDODExLjczMiAyOS40NjgxIDgwNy41NTUgMjcuODY1OCA4MDMuMTQ4IDI3Ljg2NThDNzk1Ljc2NiAyNy44NjU4IDc5MC4xNTggMzIuNzg3MiA3OTAuMTU4IDQzLjMxNjZWNDkuMDk2M0g4MTUuNjIzVjY3Ljg2NjFINzkwLjE1OFYxMzQuMzYxSDc2OC43NTZINzY4LjgxM1oiIGZpbGw9IiMyQTMyNzUiLz4KPHBhdGggZD0iTTg1Mi4xMzcgNTcuODUzMkM4NTguODMyIDQ3LjE1MjEgODY3Ljc2IDQ1LjU0OTggODc2LjUxNSA0NS41NDk4Qzg4NS4yNyA0NS41NDk4IDg5NC4wODMgNDkuMDQwNSA4OTguNzc2IDUzLjc5MDJMODg5LjEwNCA3Mi4zODgzQzg4NC42OTggNjguNzI1OSA4ODAuNjkyIDY2Ljc4MDIgODczLjY1NCA2Ni43ODAyQzg2Mi40MzggNjYuNzgwMiA4NTIuMDggNzIuNzMxNiA4NTIuMDggODguNjk3NFYxMzQuMzA2SDgzMC42NzhWNDcuODM4OEw4NTIuMDggNTcuODUzMkg4NTIuMTM3WiIgZmlsbD0iIzJBMzI3NSIvPgo8cGF0aCBkPSJNOTc0Ljc3IDU5Ljc1NjlMOTk2IDQ3Ljg1NDFWMTM0LjMyMUg5NzUuOEw5NzQuNzcgMTIxLjY3NEM5NjkuODQ4IDEzMS44NiA5NTYuMzQzIDEzNi43ODIgOTQ2LjcyOSAxMzYuOTUzQzkyMS4wOTMgMTM3LjEyNSA5MDIuMTUxIDEyMS4zMzEgOTAyLjE1MSA5MS4wMDE3QzkwMi4xNTEgNjAuNjcyNSA5MjEuOTUxIDQ1LjU2NTEgOTQ3LjI0NCA0NS43MzY4Qzk1OC44MDQgNDUuNzM2OCA5NjkuOTA1IDUxLjE3MzIgOTc0Ljc3IDU5Ljc1NjlaTTkyMy41NTMgOTEuMDAxN0M5MjMuNTUzIDEwNy40ODIgOTM0Ljk0MSAxMTcuMzI1IDk0OS4xOSAxMTcuMzI1Qzk4Mi44OTUgMTE3LjMyNSA5ODIuODk1IDY0Ljg0OTkgOTQ5LjE5IDY0Ljg0OTlDOTM0Ljk5OCA2NC44NDk5IDkyMy41NTMgNzQuNTIwOSA5MjMuNTUzIDkxLjAwMTdaIiBmaWxsPSIjMkEzMjc1Ii8+Cjwvc3ZnPgo=', 'FriendliAI': 'data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0iVVRGLTgiPz4KPHN2ZyBpZD0iTGF5ZXJfMSIgZGF0YS1uYW1lPSJMYXllciAxIiB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCA3MjAgMjQwIj4KICA8ZGVmcz4KICAgIDxzdHlsZT4KICAgICAgLmNscy0xIHsKICAgICAgICBmaWxsOiAjMDMxMjFlOwogICAgICB9CiAgICA8L3N0eWxlPgogIDwvZGVmcz4KICA8Zz4KICAgIDxwYXRoIGNsYXNzPSJjbHMtMSIgZD0iTTE4My44OSw4MC44N2g1MS4zN3YxMS4wN2gtMzguOHYyMS4wNmgzMS41NHYxMS4wN2gtMzEuNTR2MzUuMDZoLTEyLjU3di03OC4yNloiLz4KICAgIDxwYXRoIGNsYXNzPSJjbHMtMSIgZD0iTTI2Ny4xMSwxMTIuODljLTguMjQsMC0xNS44Miw3LjYtMTUuODIsMjUuMTh2MjEuMDZoLTExLjgxdi01Ni4zNGgxMS44MXYxMC43NWMyLjYtNi43MywxMC4xOS0xMS42MSwxNy4zNC0xMS42MSwyLjM4LDAsMy41OC4zMyw0LjEyLjMzdjExLjI5Yy0uODctLjIyLTIuOTMtLjY1LTUuNjQtLjY1WiIvPgogICAgPHBhdGggY2xhc3M9ImNscy0xIiBkPSJNMjgwLjc3LDgwLjU0aDEzLjIydjEzLjM1aC0xMy4yMnYtMTMuMzVaTTI4MS40MiwxMDIuOGgxMS44MXY1Ni4zNGgtMTEuODF2LTU2LjM0WiIvPgogICAgPHBhdGggY2xhc3M9ImNscy0xIiBkPSJNMzMxLjI3LDEwMS45M2MxNy40NSwwLDI2LjY2LDEzLjAzLDI2LjU1LDI3LjAzLDAsMi4xNy0uMjIsNC43OC0uMjIsNC43OGgtNDEuODNjMS4wOCwxMC4zMSw3LjI2LDE2LjE3LDE2LjM2LDE2LjE3LDYuOTQsMCwxMi40Ni0zLjI2LDEzLjc2LTkuMDFoMTEuNmMtMS45NSwxMi4yNy0xMi4yNSwxOS4xLTI1LjY4LDE5LjEtMTcuNzcsMC0yNy43NC0xMy43OC0yNy43NC0yOS4wOXM5LjQzLTI4Ljk4LDI3LjItMjguOThaTTM0NS4xNCwxMjQuNGMtLjU0LTcuNi01LjQyLTEzLjEzLTEzLjg3LTEzLjEzLTcuOTEsMC0xMy4yMiw0Ljg4LTE0Ljk1LDEzLjEzaDI4LjgzWiIvPgogICAgPHBhdGggY2xhc3M9ImNscy0xIiBkPSJNMzY4Ljc2LDEwMi44aDExLjgxdjkuNTVjMy45LTYuNCwxMC42Mi0xMC40MiwxOC42NC0xMC40MiwxMS45MiwwLDIwLjI3LDcuOTIsMjAuMjcsMjAuMDh2MzcuMTJoLTExLjgxdi0zNC41MmMwLTcuMDYtNC40NC0xMi4wNS0xMS42LTEyLjA1LTkuNjQsMC0xNS41LDguMjUtMTUuNSwyMS44MnYyNC43NWgtMTEuODF2LTU2LjM0WiIvPgogICAgPHBhdGggY2xhc3M9ImNscy0xIiBkPSJNNDI5Ljc3LDEzMC45MWMwLTE2LjkzLDEwLjA4LTI4Ljk4LDI2LjY2LTI4Ljk4LDcuMTUsMCwxMy43NiwzLjI2LDE3LjEyLDguMDN2LTI5Ljk2aDExLjgxdjc5LjEzaC0xMS44MXYtNy4yN2MtMi40OSw0LjU2LTkuMjEsOC4xNC0xNi45LDguMTQtMTYuOTEsMC0yNi44OC0xMi4xNi0yNi44OC0yOS4wOVpNNDc0LjQyLDEzMC45MWMwLTExLjI5LTYuNjEtMTguNjctMTYuMjUtMTguNjdzLTE2LjI2LDcuMzgtMTYuMjYsMTguNjcsNi41LDE4Ljc4LDE2LjI2LDE4Ljc4LDE2LjI1LTcuNDksMTYuMjUtMTguNzhaIi8+CiAgICA8cGF0aCBjbGFzcz0iY2xzLTEiIGQ9Ik00OTkuMjMsODBoMTEuODF2NzkuMTNoLTExLjgxdi03OS4xM1oiLz4KICAgIDxwYXRoIGNsYXNzPSJjbHMtMSIgZD0iTTUyNC4zNyw4MC41NGgxMy4yMnYxMy4zNWgtMTMuMjJ2LTEzLjM1Wk01MjUuMDIsMTAyLjhoMTEuODF2NTYuMzRoLTExLjgxdi01Ni4zNFoiLz4KICAgIDxwYXRoIGNsYXNzPSJjbHMtMSIgZD0iTTU3NC45OCw4MC44N2gxMy4zM2wzMC4zNCw3OC4yNmgtMTMuNTVsLTcuMDQtMTguNjdoLTMzLjI3bC02Ljk0LDE4LjY3aC0xMy4xMWwzMC4yMy03OC4yNlpNNTkzLjk1LDEyOS41bC0xMi41Ny0zMy4yMi0xMi40NiwzMy4yMmgyNS4wM1oiLz4KICAgIDxwYXRoIGNsYXNzPSJjbHMtMSIgZD0iTTYyNy40Myw4MC44N2gxMi41N3Y3OC4yNmgtMTIuNTd2LTc4LjI2WiIvPgogIDwvZz4KICA8Zz4KICAgIDxlbGxpcHNlIGNsYXNzPSJjbHMtMSIgY3g9IjkyLjI1IiBjeT0iOTIuMzEiIHJ4PSIxMi4yNSIgcnk9IjEyLjMxIi8+CiAgICA8ZWxsaXBzZSBjbGFzcz0iY2xzLTEiIGN4PSI5Mi4yNSIgY3k9IjE0Ny42OSIgcng9IjEyLjI1IiByeT0iMTIuMzEiLz4KICAgIDxwYXRoIGNsYXNzPSJjbHMtMSIgZD0iTTExNC40NiwxMDRjLjk1LS4xOCwyLjI2LS4zMywzLjgyLS4zOGg2Ljc5YzMuOTMsMCw3LjEyLTMuMiw3LjEyLTcuMTN2LTguMzZjMC0zLjkzLTMuMi03LjEzLTcuMTItNy4xM2gtOC4yOGMtMy45MywwLTcuMTIsMy4yLTcuMTIsNy4xM2wtLjI3LDQuOTZjLS4wNy44Ny0uMTgsMS44OS0uNCwzLS40NywyLjI5LTEuMjYsMy45My0xLjYyLDQuNiwwLDAtMS4wOSwyLjA5LTIuNTEsMy41Ni0uNTEuNTMtMS4wOSwxLjAyLTEuMDksMS4wMi0uMjIuMTgtLjQ3LjM4LS43My42LTIuNDksMS44Ny01LjEsMi40Ny01LjkzLDIuNjItLjk1LjItMy4xMy4yMi00LjAyLjI0aC00Ljk5Yy0zLjkzLDAtNy4xMiwzLjItNy4xMiw3LjE2djguMzNjMCwzLjk2LDMuMiw3LjE2LDcuMTIsNy4xNmg4LjQ4YzMuOTEsMCw3LjEyLTMuMjIsNy4xMi03LjE2di01Ljk4Yy0uMDctMi4wNy4wNy01LjkxLDEuODktOC40OSwxLjEzLTEuNiwyLjkzLTMuMDIsMy4yNC0zLjI3LjQ5LS4zOCwxLjM4LTEuMDcsMi42Ni0xLjYyLjI5LS4xMywxLjItLjQ5LDIuOTUtLjgydi0uMDRaIi8+CiAgICA8cGF0aCBjbGFzcz0iY2xzLTEiIGQ9Ik0xNTIuOTksODFoLTguNzJjLTMuODIsMC02LjksMy4wOS02LjksNi45MXY1Ljg5czAsNC4wOS0xLDcuMTNjLTEuMDcsMy4wMi0zLjc3LDUuNzYtNi40OCw2Ljc2LTMuMTcsMS4xNi02Ljg4LDEtOC43NywxaC01LjNjLTMuNzksMC02Ljg4LDMuMDktNi44OCw2LjkxdjguNzhjMCwzLjgyLDMuMDgsNi45MSw2Ljg4LDYuOTFoOC43NGMzLjc5LDAsNi44OC0zLjA5LDYuODgtNi45MWwuMDctMy42N2MtLjA0LTEuMzYuMDktNC4xNi43NS02LjIuMjQtLjc2LjczLTIuMTYsMS44NC0zLjY5LjgtMS4wOSwxLjU4LTEuNzgsMi4zNy0yLjUxLDEuNDQtMS4yOSwyLjY2LTIuMDQsMy0yLjIyLjczLS40NCwyLTEuMiwzLjc5LTEuNzYsMS42LS40OSwyLjgtLjU4LDQuODQtLjcxLDEuMi0uMDksMi44Ni0uMTMsNC44Ni0uMDIsMy44MiwwLDYuOS0zLjA5LDYuOS02Ljkxdi04Ljc4YzAtMy44Mi0zLjA4LTYuOTEtNi45LTYuOTFoLjAyWiIvPgogIDwvZz4KPC9zdmc+', 'WRITER': 'data:image/svg+xml;base64,PD94bWwgdmVyc2lvbj0iMS4wIiBlbmNvZGluZz0iVVRGLTgiPz4KPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIyOTQiIGhlaWdodD0iOTUiIHZpZXdCb3g9IjAgMCAyOTQgOTUiIGZpbGw9Im5vbmUiPgogIDxwYXRoIGQ9Ik0xMS4xMjk0IDk0Ljg4ODlMMC45OTUxMTcgMEgxOS41MDEzTDI0Ljc4ODggNTkuODcxN0wzMC4wNzYyIDBINDcuNzAxMkw1Mi43NjgzIDU5Ljg3MTdMNTcuODM1NSAwSDc2LjU2Mkw2Ni4yMDczIDk0Ljg4ODlINDMuNTE1M0wzOC43Nzg1IDQ5LjE1NjZMMzQuMjYyMiA5NC44ODg5SDExLjEyOTRaIiBmaWxsPSJibGFjayI+PC9wYXRoPgogIDxwYXRoIGQ9Ik04MS45MzQyIDBIMTExLjAxNUMxMTUuNjQyIDAgMTE5LjIwNCAxLjA2NzgyIDEyMS43IDMuMjAzNDZDMTI0LjI3MSA1LjI2NTQ2IDEyNS45OTcgOC4yMTExOCAxMjYuODc4IDEyLjA0MDZDMTI3Ljc1OSAxNS43OTY0IDEyOC4yIDIwLjYyIDEyOC4yIDI2LjUxMTRDMTI4LjIgMzEuODg3NCAxMjcuNTAyIDM2LjA4NSAxMjYuMTA3IDM5LjEwNDRDMTI0LjcxMSA0Mi4xMjM3IDEyMi4yODggNDQuMjIyNiAxMTguODM2IDQ1LjQwMDhDMTIxLjcgNDUuOTkgMTIzLjc1NyA0Ny40MjYgMTI1LjAwNSA0OS43MDlDMTI2LjMyNyA1MS45OTE5IDEyNi45ODggNTUuMDg0OSAxMjYuOTg4IDU4Ljk4OEwxMjYuNzY4IDk0Ljg4ODlIMTA4LjI2MVY1Ny43NzI5QzEwOC4yNjEgNTUuMTIxNyAxMDcuNzQ3IDUzLjQyNzkgMTA2LjcxOSA1Mi42OTE1QzEwNS42OTEgNTEuOTU1MSAxMDMuODE4IDUxLjU4NjggMTAxLjEwMSA1MS41ODY4Vjk0Ljg4ODlIODEuOTM0MlYwWk0xMDUuNzI4IDM1LjEyNzdDMTA4LjM3MiAzNS4xMjc3IDEwOS42OTMgMzIuMjU1NiAxMDkuNjkzIDI2LjUxMTRDMTA5LjY5MyAyNC4wMDc2IDEwOS41ODMgMjIuMTI5NyAxMDkuMzYzIDIwLjg3NzhDMTA5LjE0MyAxOS42MjU4IDEwOC43MzkgMTguNzc4OSAxMDguMTUxIDE4LjMzNzFDMTA3LjU2NCAxNy44MjE2IDEwNi43MTkgMTcuNTYzOCAxMDUuNjE4IDE3LjU2MzhIMTAxLjIxMVYzNS4xMjc3SDEwNS43MjhaIiBmaWxsPSJibGFjayI+PC9wYXRoPgogIDxwYXRoIGQ9Ik0xMzMuNTQ5IDk0Ljg4ODlWMEgxNTEuODM1Vjk0Ljg4ODlIMTMzLjU0OVoiIGZpbGw9ImJsYWNrIj48L3BhdGg+CiAgPHBhdGggZD0iTTE2Ny41MzkgOTQuODg4OVYxOC4yMjY2SDE1Ni4zMDNWMEgxOTcuNzIyVjE4LjIyNjZIMTg2LjQ4NlY5NC44ODg5SDE2Ny41MzlaIiBmaWxsPSJibGFjayI+PC9wYXRoPgogIDxwYXRoIGQ9Ik0yMDMuMDYzIDk0Ljg4ODlWMEgyNDAuOTU2VjE4LjMzNzFIMjIyLjM0VjM2Ljc4NDZIMjQwLjE4NVY1NC42Nzk4SDIyMi4zNFY3Ni40NDEzSDI0Mi4xNjhWOTQuODg4OUgyMDMuMDYzWiIgZmlsbD0iYmxhY2siPjwvcGF0aD4KICA8cGF0aCBkPSJNMjQ2LjgwNSAwSDI3NS44ODZDMjgwLjUxMyAwIDI4NC4wNzQgMS4wNjc4MiAyODYuNTcxIDMuMjAzNDZDMjg5LjE0MiA1LjI2NTQ2IDI5MC44NjcgOC4yMTExOCAyOTEuNzQ5IDEyLjA0MDZDMjkyLjYzIDE1Ljc5NjQgMjkzLjA3IDIwLjYyIDI5My4wNyAyNi41MTE0QzI5My4wNyAzMS44ODc0IDI5Mi4zNzMgMzYuMDg1IDI5MC45NzggMzkuMTA0NEMyODkuNTgyIDQyLjEyMzcgMjg3LjE1OSA0NC4yMjI2IDI4My43MDcgNDUuNDAwOEMyODYuNTcxIDQ1Ljk5IDI4OC42MjggNDcuNDI2IDI4OS44NzYgNDkuNzA5QzI5MS4xOTggNTEuOTkxOSAyOTEuODU5IDU1LjA4NDkgMjkxLjg1OSA1OC45ODhMMjkxLjYzOCA5NC44ODg5SDI3My4xMzJWNTcuNzcyOUMyNzMuMTMyIDU1LjEyMTcgMjcyLjYxOCA1My40Mjc5IDI3MS41OSA1Mi42OTE1QzI3MC41NjIgNTEuOTU1MSAyNjguNjg5IDUxLjU4NjggMjY1Ljk3MiA1MS41ODY4Vjk0Ljg4ODlIMjQ2LjgwNVYwWk0yNzAuNTk5IDM1LjEyNzdDMjczLjI0MiAzNS4xMjc3IDI3NC41NjQgMzIuMjU1NiAyNzQuNTY0IDI2LjUxMTRDMjc0LjU2NCAyNC4wMDc2IDI3NC40NTQgMjIuMTI5NyAyNzQuMjM0IDIwLjg3NzhDMjc0LjAxNCAxOS42MjU4IDI3My42MSAxOC43Nzg5IDI3My4wMjIgMTguMzM3MUMyNzIuNDM1IDE3LjgyMTYgMjcxLjU5IDE3LjU2MzggMjcwLjQ4OSAxNy41NjM4SDI2Ni4wODJWMzUuMTI3N0gyNzAuNTk5WiIgZmlsbD0iYmxhY2siPjwvcGF0aD4KPC9zdmc+Cg=='}
    support_brand_sources={'Runpod': 'https://www.runpod.io/brandkit', 'OpenRouter': 'https://openrouter.ai/brand', 'Together AI': 'https://www.together.ai/brand', 'Cohere': 'https://cohere.com/newsroom', 'DeepInfra': 'https://deepinfra.com/media-center', 'FriendliAI': 'https://friendli.ai/brand-resources', 'WRITER': 'https://writer.com/newsroom/'}
    support_illustration_note={'en': 'The illustrated symbols are original, generic research motifs, not company logos or endorsements.', 'tr': 'Çizimli simgeler özgün, genel araştırma temalarıdır; şirket logosu veya destek onayı değildir.', 'ko': '그림 기호는 자체 제작한 일반 연구 모티프로, 기업 로고나 지원 승인을 의미하지 않습니다.', 'fr': 'Les pictogrammes sont des illustrations originales de recherche, et non des logos d’entreprises ou des marques de soutien.', 'zh': '插图符号是原创的通用研究图案，而非公司标志或支持背书。'}
    support_icons={
        "model": '<svg class="bvl-support-illustration" viewBox="0 0 104 52" width="104" height="52" aria-hidden="true" focusable="false"><g fill="none" stroke="#222222" stroke-width="1.4"><path d="M29 14h-9v-7H7m22 18H15m14 12H20v8H7m68-31h9V7h13M75 25h14m-14 12h9v8h13"/><rect x="29" y="5" width="46" height="42" rx="6" fill="#ffffff" stroke="#222222"/><rect x="37" y="12" width="30" height="28" rx="3" stroke="#222222"/><path d="M42 19h20M42 26h20M42 33h20" stroke="#222222"/></g><g fill="#222222"><circle cx="7" cy="7" r="2"/><circle cx="7" cy="45" r="2"/><circle cx="97" cy="7" r="2"/><circle cx="97" cy="45" r="2"/><circle cx="15" cy="25" r="2"/><circle cx="89" cy="25" r="2"/></g></svg>',
        "research": '<svg class="bvl-support-illustration" viewBox="0 0 104 52" width="104" height="52" aria-hidden="true" focusable="false"><g fill="none" stroke="#222222" stroke-width="1.4"><path d="M14 9h18l7 6h12m-37-6v33h18l7-6h12m2-21h12l7-6h18v33H72l-7-6H53"/><rect x="44" y="17" width="16" height="18" rx="2" fill="#ffffff" stroke="#222222"/><path d="M47 23h10m-10 6h10" stroke="#222222"/><circle cx="14" cy="9" r="3" fill="#ffffff" stroke="#222222"/><circle cx="14" cy="42" r="3" fill="#ffffff" stroke="#222222"/><circle cx="90" cy="9" r="3" fill="#ffffff" stroke="#222222"/><circle cx="90" cy="42" r="3" fill="#ffffff" stroke="#222222"/><path d="M52 5v9m0 24v9" stroke="#222222"/></g></svg>'
    }
    support_declined_label={'en': 'Request declined', 'tr': 'Destek talebimiz reddedildi', 'ko': '지원 요청 거절', 'fr': 'Demande de soutien refusée', 'zh': '资助请求遭拒'}
    support_provider_reasons={
      "Moonshot AI": {
        "en": "On 29 December 2026, Kimi confirmed that complimentary API credits, free research quotas and dedicated sponsorship for independent researchers are not currently offered. No project credits were awarded; no paid service was accepted.",
        "tr": "29 Aralık 2026 tarihinde Kimi, bağımsız araştırmacılara şu anda ücretsiz API kredisi, araştırma kotası veya özel sponsorluk sunmadığını bildirdi. Projeye kredi tahsis edilmedi; ücretli hizmet kabul edilmedi.",
        "ko": "2026년 12월 29일 Kimi는 현재 독립 연구자를 위한 무료 API 크레딧, 연구 사용량 또는 별도 후원 프로그램을 제공하지 않는다고 확인했습니다. 프로젝트 크레딧은 지급되지 않았으며 유료 서비스도 수락하지 않았습니다.",
        "fr": "Le 29 décembre 2026, Kimi a confirmé ne proposer actuellement aucun crédit API gratuit, quota de recherche gratuit ni programme de soutien dédié aux chercheurs indépendants. Aucun crédit n’a été attribué au projet et aucun service payant n’a été accepté.",
        "zh": "2026年12月29日，Kimi 确认目前不向独立研究人员提供免费 API 额度、免费研究配额或专门赞助。本项目未获额度，也未接受付费服务。"
      },
      "ModelBest / OpenBMB": {
        "en": "On 28 December 2026, the MiniCPM Spark Initiative Academic Research Track confirmed that the project passed preliminary review. The academic scholarship decision is not final. Separate MiniCPM API credit registration is blocked by a mainland China mobile-number requirement; an alternative verification route has been requested. No API credits have been allocated or accessed.",
        "tr": "28 Aralık 2026 tarihinde MiniCPM Spark Initiative Akademik Araştırma Programı, projenin ön değerlendirmeyi geçtiğini doğruladı. Akademik burs kararı henüz kesinleşmedi. Ayrı MiniCPM API kredisi kaydı Çin ana karasına ait cep telefonu numarası şartı nedeniyle tamamlanamadı; alternatif doğrulama yolu talep edildi. API kredisi tahsis edilmedi veya kullanılmadı.",
        "ko": "2026년 12월 28일 MiniCPM Spark Initiative 학술 연구 트랙에서 본 프로젝트의 예비 심사 통과를 확인했습니다. 학술 장학금 결정은 아직 최종 확정되지 않았습니다. 별도의 MiniCPM API 크레딧 등록은 중국 본토 휴대전화 번호 요건으로 완료되지 않아 대체 인증 방법을 요청했습니다. API 크레딧은 아직 배정되거나 사용되지 않았습니다.",
        "fr": "Le 28 décembre 2026, le volet recherche académique de l’initiative MiniCPM Spark a confirmé que le projet avait franchi la présélection. La décision finale relative à la bourse académique n’a pas encore été prise. L’inscription distincte aux crédits API MiniCPM est bloquée par l’exigence d’un numéro de téléphone mobile de Chine continentale ; une autre méthode de vérification a été demandée. Aucun crédit API n’a été attribué ni utilisé.",
        "zh": "2026年12月28日，MiniCPM 火种计划学术研究赛道确认本项目已通过初审。学术奖学金尚未最终确定。单独申请 MiniCPM API 额度时，因需中国大陆手机号码而无法完成注册，已请求其他验证方式。尚未分配或使用 API 额度。"
      },
      "ModelScope": {
        "en": "Following the MiniCPM preliminary review, this project is eligible to request up to 10,000 ModelScope credits, valid for three months from activation. The account profile and email verification are complete; resource registration is pending. No programme credits have been received or activated. Ordinary account rewards are not project-specific support.",
        "tr": "MiniCPM ön değerlendirmesi sonrasında proje, etkinleştirme tarihinden itibaren üç ay geçerli en fazla 10.000 ModelScope kredisi talep edebiliyor. Hesap profili ve e-posta doğrulaması tamamlandı; kaynak kaydı bekliyor. Programa ait kredi alınmadı veya etkinleştirilmedi. Genel hesap ödülleri projeye özel destek değildir.",
        "ko": "MiniCPM 예비 심사 후 본 프로젝트는 활성화일부터 3개월간 유효한 최대 10,000 ModelScope 크레딧을 신청할 수 있습니다. 계정 프로필과 이메일 인증은 완료했으며 리소스 등록은 대기 중입니다. 프로그램 크레딧은 아직 수령하거나 활성화하지 않았습니다. 일반 계정 보상은 프로젝트 전용 지원이 아닙니다.",
        "fr": "À la suite de la présélection MiniCPM, le projet peut demander jusqu’à 10 000 crédits ModelScope, valables trois mois à compter de leur activation. Le profil du compte et la vérification de l’adresse électronique sont achevés ; l’enregistrement des ressources est en attente. Aucun crédit du programme n’a été reçu ni activé. Les récompenses ordinaires du compte ne constituent pas un soutien spécifique au projet.",
        "zh": "通过 MiniCPM 初审后，本项目可申请最多 10,000 魔搭魔粒，有效期自激活起三个月。账户资料已完善，邮箱已验证；资源登记尚未完成。计划提供的魔粒尚未收到或激活。普通账户奖励不属于项目专属资助。"
      },
      "AMD Developer Cloud": {
        "en": "The global AMD AI Developer Program profile and ROCm training registration are complete; 100 profile points were earned. A general US$100 cloud-credit offer is available to eligible members but has not been activated. It is not a confirmed project grant. The separate China-region developer ID has not been verified.",
        "tr": "AMD AI Developer Program küresel hesap profili ve ROCm eğitim kaydı tamamlandı; 100 profil puanı kazanıldı. Uygun üyelere yönelik genel 100 ABD dolarlık bulut kredisi teklifi mevcut, ancak etkinleştirilmedi. Bu, doğrulanmış bir proje hibesi değildir. Çin bölgesine ait ayrı geliştirici kimliği doğrulanmadı.",
        "ko": "글로벌 AMD AI Developer Program 프로필과 ROCm 교육 등록을 완료하고 프로필 포인트 100점을 획득했습니다. 자격 있는 회원에게 제공되는 일반 100달러 클라우드 크레딧은 아직 활성화하지 않았습니다. 프로젝트 보조금이 확정된 것은 아닙니다. 중국 지역 별도 개발자 ID는 확인되지 않았습니다.",
        "fr": "Le profil du programme mondial AMD AI Developer Program et l’inscription à la formation ROCm sont complétés ; 100 points de profil ont été obtenus. Une offre générale de 100 USD de crédits cloud est disponible pour les membres éligibles, mais n’a pas été activée. Il ne s’agit pas d’une subvention confirmée pour le projet. L’identifiant développeur distinct pour la région Chine n’a pas été vérifié.",
        "zh": "AMD AI Developer Program 全球账户资料与 ROCm 培训报名已完成，获得 100 个个人资料积分。符合条件的会员可获得通用 100 美元云额度，但尚未激活。这并非已确认的项目资助。中国地区单独的开发者 ID 尚未核实。"
      },
      "Groq": {
        "en": "On 28 December 2026, Groq stated that its shared infrastructure was at capacity and additional complimentary research allocation was not available. It indicated that reserved enterprise capacity starts at US$176,000 annually; this is a separate enterprise commitment, not a BVL cost estimate, award or accepted paid service. Groq indicated it could notify us when more capacity becomes available. No additional research credits were awarded.",
        "tr": "28 Aralık 2026 tarihinde Groq, ortak altyapısının tam kapasitede olduğunu ve ek ücretsiz araştırma tahsisinin mümkün olmadığını bildirdi. Ayrılmış kurumsal kapasitenin yıllık 176.000 ABD dolarından başladığını belirtti; bu ayrı bir kurumsal taahhüttür, BVL maliyet tahmini, hibe veya kabul edilmiş ücretli hizmet değildir. Kapasite açıldığında bildirim yapabileceğini iletti. Ek araştırma kredisi verilmedi.",
        "ko": "2026년 12월 28일 Groq는 공유 인프라가 최대 용량에 도달해 추가 무료 연구 할당이 불가능하다고 안내했습니다. 전용 기업용 예약 용량은 연간 176,000달러부터 시작한다고 설명했으며, 이는 별개의 기업용 계약으로 BVL의 비용 추정, 지원금 또는 수락한 유료 서비스가 아닙니다. 추가 용량이 확보되면 알릴 수 있다고 안내했습니다. 추가 연구 크레딧은 지급되지 않았습니다.",
        "fr": "Le 28 décembre 2026, Groq a indiqué que son infrastructure mutualisée avait atteint sa capacité maximale et qu’aucune allocation de recherche gratuite supplémentaire n’était disponible. La capacité réservée aux entreprises correspond à un engagement distinct à partir de 176 000 USD par an ; il ne s’agit ni d’une estimation du coût du BVL, ni d’une subvention, ni d’un service payant accepté. Groq a indiqué pouvoir nous informer lorsque de nouvelles capacités seraient disponibles. Aucun crédit de recherche supplémentaire n’a été accordé.",
        "zh": "2026年12月28日，Groq 表示其共享基础设施已达到容量上限，暂时无法提供额外免费研究额度。专属企业预留容量的独立年度承诺从176,000美元起，这并非 BVL 项目成本估算、资助或已接受的付费服务。Groq 表示可在容量增加后通知我们。本次未获额外研究额度。"
      },
      "Cerebras": {
        "en": "On 28 December 2026, support explained that no initiative matching our complimentary research-access request was currently available. No credits were allocated through this enquiry.",
        "tr": "28 Aralık 2026 tarihinde destek ekibi, ücretsiz araştırma erişimi talebimize uygun bir girişimin şu anda mevcut olmadığını bildirdi. Bu başvuru üzerinden kredi tahsis edilmedi.",
        "ko": "2026년 12월 28일 지원팀은 무상 연구 접근 요청에 해당하는 지원 사업이 현재 없다고 안내했습니다. 이 문의를 통해 크레딧은 배정되지 않았습니다.",
        "fr": "Le 28 décembre 2026, le service d’assistance a indiqué qu’aucune initiative correspondant à notre demande d’accès gratuit à la recherche n’était actuellement disponible. Aucun crédit n’a été attribué à la suite de cette demande.",
        "zh": "2026年12月28日，支持团队说明目前没有与我们的免费研究访问请求相符的支持计划。本次咨询未获得额度。"
      },
      "Verda": {
        "en": "On 28 December 2026, support stated that no free-credit programme was currently offered. No credits were allocated through this enquiry.",
        "tr": "28 Aralık 2026 tarihinde destek ekibi, şu anda ücretsiz kredi programı sunulmadığını bildirdi. Bu başvuru üzerinden kredi tahsis edilmedi.",
        "ko": "2026년 12월 28일 지원팀은 현재 무료 크레딧 프로그램을 제공하지 않는다고 안내했습니다. 이 문의를 통해 크레딧은 배정되지 않았습니다.",
        "fr": "Le 28 décembre 2026, le service d’assistance a indiqué qu’aucun programme de crédits gratuits n’était actuellement proposé. Aucun crédit n’a été attribué à la suite de cette demande.",
        "zh": "2026年12月28日，支持团队说明目前不提供免费额度计划。本次咨询未获得额度。"
      }
    }
    support_groups='' 
    for code in (12,0,1,2,3,4,9,11,5,8,10,6,7):
        status=support["rows"][code]
        entries=[record for record in support_providers if record[1]==code]
        if not entries:
            continue
        group_tone='confirmed' if code==12 else 'muted' if code in (6,7,8,10) else 'pending'
        count_label={'en':('record' if len(entries)==1 else 'records'),'tr':'kayıt','ko':'건','fr':('dossier' if len(entries)==1 else 'dossiers'),'zh':'条'}.get(lang,'record' if len(entries)==1 else 'records')
        support_groups+='<details class="bvl-support-group" data-support-group="'+str(code)+'" data-support-tone="'+group_tone+'"><summary><span class="bvl-support-group-title">'+e(status)+'</span><span class="bvl-support-group-count">'+str(len(entries))+' '+e(count_label)+'</span><svg aria-hidden="true" class="bvl-support-group-arrow" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M6 9l6 6 6-6"/></svg></summary><div class="bvl-support-grid">'
        for provider,_,source,models,record_date,family in entries:
            brand=support_brand_assets.get(provider)
            logo_html='<img src="'+e(brand)+'" alt="" width="148" height="44">' if brand else ''
            brand_header=('<div class="bvl-support-brand bvl-support-brand-logo" aria-label="'+e(support['brand_id'])+'">'+logo_html+'</div><h3>'+e(provider)+'</h3>') if brand else '<div class="bvl-support-brand bvl-support-brand-text">'+support_icons["model" if models or family else "research"]+'<h3>'+e(provider)+'</h3></div>'
            tone='confirmed' if code==12 else 'muted' if code in (6,7,8,10) else 'pending'
            support_groups+='<article class="bvl-support-provider" data-support-tone="'+tone+'">'+brand_header+'<p class="bvl-support-status-label">'+e(support_declined_label[lang] if code==6 else status)+'</p><p>'+e(support_provider_reasons[provider][lang] if provider in support_provider_reasons else support['reasons'][code])+'</p><p class="bvl-support-award">'+e(support['award_na'] if code in (6,7,8,10,11) else support['amount_unknown'])+'</p><details><summary>'+e(support["coverage"])+'</summary><p>'+e(support["source"])+'</p><p>'+e(support['record_date'])+': '+e(record_date)+'</p>'
            if brand and provider in support_brand_sources:
                support_groups+='<p><a href="'+e(support_brand_sources[provider])+'" target="_blank" rel="noopener noreferrer">'+e({'en':'Official brand source','tr':'Resmî logo kaynağı','ko':'공식 로고 출처','fr':'Source officielle du logo','zh':'官方标志来源'}.get(lang,'Official brand source'))+' ↗</a></p>'
            if family:
                support_groups+='<p>'+e(support['named_family'])+' <strong>'+e(family)+'</strong></p>'
            if source:
                support_groups+='<p><a href="'+e(source)+'" target="_blank" rel="noopener noreferrer">'+e(support["source_link"])+'</a></p>'
            if models:
                support_groups+='<ul class="bvl-support-models">'
                for model,model_source in models:
                    support_groups+='<li><strong>'+e(model)+'</strong><p>'+e(support["model_notverified"])+'</p>'+('<a href="'+e(model_source)+'" target="_blank" rel="noopener noreferrer">'+e(support["model_link"])+'</a>' if model_source else '')+'</li>'
                support_groups+='</ul>'
            else:
                support_groups+='<p>'+e(support["no_model"])+'</p>'
            support_groups+='</details></article>'
        support_groups+='</div></details>'
    group_hint={'en':'Select any status bar to see its individual records.','tr':'Firma ve model kayıtlarını görmek için ilgili durum başlığına tıklayın.','ko':'상태 항목을 선택하면 개별 기록을 볼 수 있습니다.','fr':'Sélectionnez un statut pour afficher les dossiers individuels.','zh':'选择状态栏可查看各条记录。'}.get(lang,'Select any status bar to see its individual records.')
    support_content='<p class="bvl-support-date">'+e(support["date"])+'</p><div class="bvl-support-overview"><article><h2>'+e(support["founder"])+'</h2><p><a href="https://www.cagdasinal.com.tr/" target="_blank" rel="noopener noreferrer">Çağdaş İNAL ↗</a></p><p>'+e(support["history"])+'</p><p>'+e(support["development"])+'</p></article><article><h2>'+e(support_budget_copy[lang][0])+'</h2><p class="bvl-support-amount">'+e({"en":"US$3,000","tr":"3.000 ABD doları","ko":"3,000달러","fr":"3 000 USD","zh":"3,000 美元"}[lang])+'</p><p>'+e(support_budget_copy[lang][1])+'</p></article><article class="bvl-support-programme-budget"><h2>'+e(support_budget_copy[lang][2])+'</h2><p class="bvl-support-amount">'+e(support_budget_copy[lang][3])+'</p><p>'+e(support_budget_copy[lang][4])+'</p><p>'+e(support_budget_copy[lang][5])+'</p><p>'+e(support_budget_copy[lang][6])+'</p></article></div><section class="bvl-support-cta"><h2>'+e(support['support_research'])+'</h2><div class="bvl-support-cta-grid"><article><h3>'+e(support['financial'])+'</h3><a href="https://manifund.org/projects/dynamic-decision-authority--phase-1-review-reliability-lab" target="_blank" rel="noopener noreferrer">'+e(support['financial_copy'])+' ↗</a></article><article><h3>'+e(support['technical'])+'</h3><a href="https://github.com/cagdasinalaof/bibliographic-verification-lab/discussions" target="_blank" rel="noopener noreferrer">'+e(support['technical_copy'])+' ↗</a></article><article><h3>'+e(support['collab'])+'</h3><a href="https://www.cagdasinal.com.tr/" target="_blank" rel="noopener noreferrer">'+e(support['collab_copy'])+' ↗</a></article></div></section><section class="bvl-support-confirmed"><h2>'+e(support["measured"])+'</h2><p>'+e(support["measured_note"])+'</p></section><section class="bvl-support-confirmed"><h2>'+e(support["confirmed"])+'</h2><p>'+e(support["zero"])+'</p></section><section><h2>'+e(support["status"])+'</h2><p>'+e(support["disclaimer"])+'</p><p>'+e(support["brand_note"])+'</p><p class="bvl-support-illustration-legend">'+e(support_illustration_note[lang])+'</p>'+'<p class="bvl-support-group-hint">'+e(group_hint)+'</p>'+support_groups+'<p>'+e(support["note"])+'</p></section><section><h2>'+e(support["fund"])+'</h2><p>'+e(support["fundbody"])+'</p><p><a href="https://manifund.org/projects/dynamic-decision-authority--phase-1-review-reliability-lab" target="_blank" rel="noopener noreferrer">Manifund ↗</a></p></section>'
    home,menu={"en":("Laboratory","Menu"),"tr":("Laboratuvar","Menü"),"ko":("실험실","메뉴"),"fr":("Laboratoire","Menu"),"zh":("实验室","菜单")}.get(lang,("Laboratory","Menu"))
    items=[("lab",home),("about",c["about"]),("results",c["results"]),("dataset",ds_copy[0]),("protocol",protocol_copy[0]),("support",support["menu"])]
    trigger='<button type="button" id="bvl-menu-toggle" aria-label="'+e(menu)+'" aria-expanded="false" aria-controls="bvl-menu-items"><svg aria-hidden="true" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 6h18M3 12h18M3 18h18"/></svg></button><nav id="bvl-menu-items" class="bvl-project-buttons" data-bvl-locale="'+e({"zh":"zh-Hans"}.get(lang,lang))+'" aria-label="'+e(menu)+'">'+''.join('<button type="button" class="bvl-project-open" data-project-page="'+key+'" aria-controls="'+("bvl-lab-content" if key=="lab" else "bvl-"+key+"-page")+'">'+e(label)+'</button>' for key,label in items)+'</nav>'
    up={"en":"Back to top","tr":"Yukarı çık","ko":"맨 위로","fr":"Haut de page","zh":"返回顶部"}.get(lang,"Back to top")
    top='<button type="button" id="bvl-scroll-top" title="'+e(up)+'" aria-label="'+e(up)+'"><svg aria-hidden="true" viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20V4M5 11l7-7 7 7"/></svg></button>'
    header=logo_masthead().removesuffix("</div>")+trigger+'</div>'+top
    motion_label={"en":"Pause map animation","tr":"Harita animasyonunu duraklat","ko":"지도 애니메이션 일시정지","fr":"Mettre en pause l’animation de la carte","zh":"暂停图谱动画"}.get(lang,"Pause map animation")
    map_html=BVL_MINDMAP_HTML.get(lang,BVL_MINDMAP_HTML["en"])
    map_html=map_html.replace('<div class="bvl-mm-network">','<button type="button" id="bvl-map-pause" aria-pressed="false">'+e(motion_label)+'</button><div class="bvl-mm-network">',1)
    content=dialog("about",c["title"],about+map_html+public_budget_html(lang,"about"))+dialog("results",c["rtitle"],results)+dialog("dataset",ds_copy[1],ds_content)+dialog("protocol",protocol_copy[1],protocol)+dialog("support",support["title"],support_content)
    return header if part=="header" else content if part=="content" else header+content

def ui_copy(lang):
    return {
        'en': ('local','hosted API','Not configured','View archived results (no model calls)'),
        'tr': ('yerel','bar\u0131nd\u0131r\u0131lan API','Yap\u0131land\u0131r\u0131lmad\u0131','Ar\u015fivlenmi\u015f sonu\u00e7lar\u0131 g\u00f6r (model \u00e7a\u011fr\u0131s\u0131 yap\u0131lmaz)'),
        'ko': ('\ub85c\uceec','\ud638\uc2a4\ud305 API','\uad6c\uc131\ub418\uc9c0 \uc54a\uc74c','\ubcf4\uad00\ub41c \uacb0\uacfc \ubcf4\uae30 (\ubaa8\ub378 \ud638\ucd9c \uc5c6\uc74c)'),
        'fr': ('local','API h\u00e9berg\u00e9e','Non configur\u00e9e','Consulter les r\u00e9sultats archiv\u00e9s (sans appel de mod\u00e8le)'),
        'zh': ('\u672c\u5730','\u6258\u7ba1 API','\u672a\u914d\u7f6e','\u67e5\u770b\u5386\u53f2\u7ed3\u679c\uff08\u4e0d\u8c03\u7528\u6a21\u578b\uff09')
    }.get(lang, ('local','hosted API','Not configured','View archived results (no model calls)'))

def project_pages_js():
    # Shared navigation stays inline, and survives language and membership re-renders.
    return """() => {
        if (document.documentElement.dataset.bvlProjectPages === '1') return [];
        document.documentElement.dataset.bvlProjectPages='1';
        const html=document.documentElement;
        const views=new Set(['lab','about','results','dataset','protocol','support']);
        const route=()=>{const v=location.hash.replace(/^#bvl-/,'');return views.has(v)?v:'lab';};
        html.dataset.bvlView=route();
        const localeNames={en:'Language',tr:'Dil',ko:'언어',fr:'Langue','zh-Hans':'语言'};
        const focusToggle=(id)=>document.getElementById(id)?.focus({preventScroll:true});
        let initialRoute=html.dataset.bvlView!=='lab';
        let budgetDisclosureIntent=false,budgetJumpIntent=false,budgetDisclosureNode=null;
        const select=(view)=>{
           html.dataset.bvlView=view;
           for(const b of document.querySelectorAll('#bvl-menu-items [data-project-page]')){
              if(b.dataset.projectPage===view){b.setAttribute('aria-current','page');const label=b.textContent.trim();if(label)document.title=label+' | Bibliographic Verification Lab';}else b.removeAttribute('aria-current');
           }
        };
        const refresh=()=>{
          select(html.dataset.bvlView);
          const locale=document.getElementById('bvl-menu-items')?.dataset.bvlLocale;
          if(locale && localeNames[locale]) {html.lang=locale;const toggle=document.getElementById('bvl-lang-toggle'); if(toggle){toggle.setAttribute('aria-label',localeNames[locale]);const span=toggle.querySelector('span');if(span&&span.textContent!==localeNames[locale])span.textContent=localeNames[locale];}}
          document.getElementById('bvl-menu-toggle')?.setAttribute('aria-expanded',html.dataset.bvlMenu==='1'?'true':'false');
          document.getElementById('bvl-lang-toggle')?.setAttribute('aria-expanded',html.dataset.bvlLang==='1'?'true':'false');
          for(const status of document.querySelectorAll('.bvl-status')){status.setAttribute('role','status');status.setAttribute('aria-live','polite');}
          const pause=document.getElementById('bvl-map-pause');if(pause){pause.setAttribute('aria-pressed',html.dataset.bvlMapPaused==='1'?'true':'false');}
          const globe=document.getElementById('bvl-globe-pause');if(globe){globe.setAttribute('aria-pressed',html.dataset.bvlGlobePaused==='1'?'true':'false');}
          const disclosure=document.getElementById('bvl-budget-breakdown');
          if(disclosure && disclosure!==budgetDisclosureNode){
            budgetDisclosureNode=disclosure;
            if(html.dataset.bvlView==='about' && budgetDisclosureIntent){
              disclosure.open=true;
              if(budgetJumpIntent)requestAnimationFrame(()=>{
                if(html.dataset.bvlView!=='about'||!budgetDisclosureIntent||document.getElementById('bvl-budget-breakdown')!==disclosure)return;
                const summary=document.getElementById('bvl-budget-breakdown-heading');
                summary?.focus({preventScroll:true});summary?.scrollIntoView({block:'start',inline:'nearest',behavior:'instant'});
              });
            }
          }
          if(initialRoute && document.getElementById('bvl-'+html.dataset.bvlView+'-title')){initialRoute=false;requestAnimationFrame(()=>showRoute(html.dataset.bvlView));}
        };
        let pending=false;
        new MutationObserver(()=>{if(!pending){pending=true;requestAnimationFrame(()=>{pending=false;refresh();});}}).observe(document.body,{childList:true,subtree:true});
        refresh();
        const scrollStatus=()=>{html.dataset.bvlScrolled=(window.scrollY>220||document.documentElement.scrollTop>220)?'1':'0';};
        const toTop=()=>{window.scrollTo({top:0,behavior:'instant'});document.scrollingElement?.scrollTo({top:0,behavior:'instant'});document.querySelector('.bvl-masthead')?.scrollIntoView({block:'start',inline:'nearest',behavior:'instant'});};
        const focusHeader=()=>{const trigger=document.getElementById('bvl-menu-toggle');if(trigger && getComputedStyle(trigger).display!=='none'){trigger.focus({preventScroll:true});return;}document.querySelector('#bvl-menu-items [aria-current="page"]')?.focus({preventScroll:true});};
        // A long Support page changes the host iframe height asynchronously.
        // Use native scrolling only; never access or modify the parent document.
        let routeScrollEpoch=0;
        const cancelRouteScroll=()=>{routeScrollEpoch++;};
        for(const eventName of ['pointerdown','touchstart','wheel','keydown']){
          document.addEventListener(eventName,cancelRouteScroll,{passive:true,capture:true});
        }
        function showRoute(view, budgetRequested=false){
          const epoch=++routeScrollEpoch;
          if(view!=='about'){budgetDisclosureIntent=false;budgetJumpIntent=false;}
          else if(budgetRequested){budgetDisclosureIntent=true;budgetJumpIntent=true;}
          select(views.has(view)?view:'lab');
          html.dataset.bvlMenu='0';html.dataset.bvlLang='0';refresh();
          requestAnimationFrame(()=>{
            if(epoch!==routeScrollEpoch)return;
            if(html.dataset.bvlView==='lab'){focusHeader();toTop();return;}
            const budget=budgetRequested && html.dataset.bvlView==='about';
            if(budget){const disclosure=document.getElementById('bvl-budget-breakdown');if(disclosure){budgetDisclosureNode=disclosure;disclosure.open=true;}}
            const heading=budget?document.getElementById('bvl-budget-breakdown-heading'):document.getElementById('bvl-'+html.dataset.bvlView+'-title');
            if(!budget)heading?.setAttribute('tabindex','-1');
            heading?.focus({preventScroll:true});
            const isSupport=html.dataset.bvlView==='support';
            heading?.scrollIntoView({block:'start',inline:'nearest',behavior:budget||isSupport||window.matchMedia('(prefers-reduced-motion: reduce)').matches?'instant':'smooth'});
            if((budget||isSupport) && window.parent!==window){
              // Host iframe-resizer can update its height after initial layout.
              // A bounded correction accounts for that update; user interaction cancels it.
              // Observe only our iframe viewport. Layout-driven corrections remain
              // bounded to four seconds, and any deliberate interaction cancels them.
              let settledTimer;
              const active=()=>epoch===routeScrollEpoch&&html.dataset.bvlView===(budget?'about':'support');
              const align=()=>{
                if(!active())return;
                document.getElementById(budget?'bvl-budget-breakdown-heading':'bvl-support-title')?.scrollIntoView({block:'start',inline:'nearest',behavior:'instant'});
              };
              const onResize=()=>{
                if(!active())return;
                clearTimeout(settledTimer);
                settledTimer=setTimeout(align,180);
              };
              window.addEventListener('resize',onResize,{passive:true});
              for(const delay of [150,400,850,1600,2500,3800])setTimeout(align,delay);
              setTimeout(()=>{window.removeEventListener('resize',onResize);clearTimeout(settledTimer);},4000);
            }
          });
        }
        const navigate=(view,budgetRequested=false)=>{if(!views.has(view))return;if(route()!==view)history.pushState(null,'',view==='lab'?location.pathname+location.search:'#bvl-'+view);showRoute(view,budgetRequested);};
        addEventListener('popstate',()=>showRoute(route()));
        addEventListener('hashchange',()=>showRoute(route()));
        window.addEventListener('scroll',scrollStatus,{passive:true});scrollStatus();
        document.addEventListener('click',event=>{
           const e=event.target instanceof Element?event.target:null;
           if(e?.closest('#bvl-budget-breakdown-heading')){const disclosure=document.getElementById('bvl-budget-breakdown');if(disclosure){budgetDisclosureNode=disclosure;budgetDisclosureIntent=!disclosure.open;budgetJumpIntent=false;}return;}
           if(e?.closest('#bvl-budget-open')){navigate('about',true);return;}
           if(e?.closest('#bvl-globe-pause')){html.dataset.bvlGlobePaused=html.dataset.bvlGlobePaused==='1'?'0':'1';refresh();return;}
           if(e?.closest('#bvl-map-pause')){html.dataset.bvlMapPaused=html.dataset.bvlMapPaused==='1'?'0':'1';refresh();return;}
           if(e?.closest('#bvl-scroll-top')){html.dataset.bvlMenu='0';html.dataset.bvlLang='0';refresh();toTop();focusHeader();return;}
           if(e?.closest('#bvl-menu-toggle')){html.dataset.bvlMenu=html.dataset.bvlMenu==='1'?'0':'1';html.dataset.bvlLang='0';refresh();}
           if(e?.closest('#bvl-lang-toggle')){html.dataset.bvlLang=html.dataset.bvlLang==='1'?'0':'1';html.dataset.bvlMenu='0';refresh();}
        });
        document.addEventListener('change',event=>{if(event.target instanceof Element&&event.target.closest('.bvl-language')){const wasOpen=html.dataset.bvlLang==='1';html.dataset.bvlLang='0';refresh();if(wasOpen)focusToggle('bvl-lang-toggle');}});
        document.addEventListener('keydown',event=>{if(event.key==='Escape'){const menu=html.dataset.bvlMenu==='1',lang=html.dataset.bvlLang==='1';if(!menu&&!lang)return;html.dataset.bvlMenu='0';html.dataset.bvlLang='0';refresh();focusToggle(menu?'bvl-menu-toggle':'bvl-lang-toggle');}});
        const filter=(root)=>{
           const d=root.querySelector('[data-archive-date]')?.value??'', m=Array.from(root.querySelector('[data-archive-model]')?.selectedOptions??[],x=>x.value);
           let visible=0;
           for(const row of root.querySelectorAll('[data-archive-summary] tbody tr')){
             const yes=(!d||row.cells[0].textContent===d)&&(!m.length||m.includes(row.cells[1].textContent));
             row.hidden=!yes;if(yes)visible++;
           }
           root.querySelector('[data-archive-empty]').hidden=visible>0;
        };
        document.addEventListener('change',event=>{if(event.target instanceof Element&&event.target.matches('[data-archive-date],[data-archive-model]'))filter(event.target.closest('.bvl-project-page'));});
        document.addEventListener('click',event=>{const hit=event.target instanceof Element?event.target.closest('[data-archive-clear]'):null;if(hit){const root=hit.closest('.bvl-project-page');root.querySelector('[data-archive-date]').value='';for(const o of root.querySelector('[data-archive-model]').options)o.selected=false;filter(root);}});
        document.addEventListener('click',(event)=>{
           const hit=event.target instanceof Element ? event.target.closest('.bvl-project-open,.bvl-archive-download') : null;
           if(!hit) return;
           if(hit.classList.contains('bvl-project-open')){
              navigate(hit.dataset.projectPage);
           } else if(hit.classList.contains('bvl-archive-download')){
              const archiveNode=hit.closest('[data-member-archive]');
              if(!archiveNode)return;
              const archive=JSON.parse(archiveNode.dataset.memberArchive);
              let body,type,ext;
              if(hit.dataset.format==='csv'){
                const q=(x)=>{const v=String(x??'');const key=v.normalize('NFKC').replace(/^[\\p{White_Space}\\p{Cc}\\p{Cf}]+/u,'');return '"'+(/^[=+@-]/.test(key)?"'"+v:v).replace(/"/g,'""')+'"';};
                const rows=[archive.summary_columns,...archive.summary,[],archive.case_columns,...archive.provider_cases,[],['separate_repeat_json'],[JSON.stringify(archive.separate_repeat)]];
                body=rows.map(r=>r.map(q).join(',')).join('\\r\\n');
                type='text/csv;charset=utf-8';ext='csv';
              } else {body=JSON.stringify(archive,null,2);type='application/json';ext='json';}
              const url=URL.createObjectURL(new Blob([body],{type}));
              const a=document.createElement('a');a.href=url;a.download='bvl-research-archive.'+ext;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
           }
        });
        return [];
    }"""

def project_member_status(state):
    # A transient network failure never authorizes any private content.
    if not valid_session(state):return "denied",None
    from hashlib import sha256
    key=sha256(("bvl-local-only-v1:"+state["token"]).encode()).hexdigest()[:24]
    try:
        data=session_request("status","Bearer "+state["token"])
        if not isinstance(data,dict) or data.get("username")!=state.get("username"):return "denied",None
        return "verified",key
    except GatewayError as exc:
        if str(exc) in ("timeout","network_failure","gateway_unavailable","gateway_not_configured","http_error"):
            return "unknown",key
        return "denied",None
    except Exception:return "denied",None

def project_member_key(state):
    status,key=project_member_status(state)
    return key if status=="verified" else None

def project_member_refresh(state,lang,previous=None,force=False):
    status,key=project_member_status(state)
    previous_key=previous.get("key") if isinstance(previous,dict) else previous
    if status=="unknown" and previous_key!=key:
        status,key="denied",None
    current={"status":status,"key":key}
    if not force and current==previous:return gr.skip(),gr.skip(),gr.skip()
    authorized=key if status=="verified" else None
    suspended=key if status=="unknown" else None
    return project_pages_html(lang,authorized,"header"),project_pages_html(lang,authorized,"content",suspended_key=suspended),current
def validate_member_records(records):
    if not isinstance(records,list) or not 0<=len(records)<=150:raise ValueError("records")
    clean=[];ids=set();pairs=set()
    for row in records:
        if not isinstance(row,list) or len(row)!=7 or not all(isinstance(x,str) for x in row):raise ValueError("fields")
        out=[]
        for i,v in enumerate(row):
            v=v.strip()
            if i==0:
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,49}",v):raise ValueError("id")
            elif v in ("","-"): v="-"
            elif v[0] in "=+@-" or any(ord(x)<32 or ord(x)==127 for x in v):raise ValueError("field")
            elif i in (1,4):
                if len(v)>200 or ";" in v or re.search(r"\bhttps?://",v,re.I):raise ValueError("title")
                # Split at whitespace and @ once; no backtracking on uncontrolled titles.
                # Preserve the old word-boundary/dotted-address semantics (Unicode word chars).
                for token in v.split():
                    parts=token.split("@")
                    for left,right in zip(parts,parts[1:]):
                        dot=right.find(".",1)
                        if dot!=-1 and any(ch.isalnum() or ch=="_" for ch in left) and any(ch.isalnum() or ch=="_" for ch in right[dot+1:]):
                            raise ValueError("title")
            elif not re.fullmatch(r"[0-9]{1,12}",v):raise ValueError("integer")
            out.append(v)
        canonical=tuple(None if v=="-" else " ".join(v.split()).casefold() if i in (1,4) else int(v) for i,v in enumerate(out[1:],1))
        if out[0] in ids or canonical in pairs:raise ValueError("duplicates")
        ids.add(out[0]);pairs.add(canonical);clean.append(out)
    return clean

def dataset_storage(state,command):
    # Server-side validation plus authenticated Worker ownership checks. No client-supplied owner.
    member_view=project_member_key(state)
    result={"ok":False,"member_view":member_view}
    if not member_view:return json.dumps(result)
    try:
        if not isinstance(command,str) or len(command)>80000:return json.dumps(result)
        requested=json.loads(command)
        action=requested.get("action")
        if action not in ("save","load","delete"):return json.dumps(result)
        result["action"]=action
        payload={}
        if action=="save":
            if requested.get("synthetic_only") is not True:return json.dumps(result)
            payload={"records":validate_member_records(requested.get("records")),"synthetic_only":True}
            if not payload["records"]:return json.dumps(result)
        target=configured_url()
        if not target:return json.dumps(result)
        data=quota_transport(target.rsplit("/compare",1)[0]+"/session/datasets/"+action,payload,"Bearer "+state["token"])
        if not isinstance(data,dict) or data.get("ok") is not True:return json.dumps(result)
        if project_member_key(state)!=member_view:return json.dumps(result)
        if action=="load":result["records"]=validate_member_records(data.get("records"))
        if action=="save":result["records_count"]=data.get("records_count")
        result["ok"]=True
        return json.dumps(result,ensure_ascii=False)
    except Exception:return json.dumps(result)
def dataset_storage_result_js():
    return """(value) => {try {document.dispatchEvent(new CustomEvent('bvl-dataset-storage-result',{detail:JSON.parse(value)}));} catch (_) {} return [];}"""


ACADEMIC_CSS += """
/* Header navigation and full-page, keyboard-accessible project views. */
.gradio-container #bvl-metrics-glossary dl{margin:12px 0 20px}
.gradio-container #bvl-metrics-glossary dt{font-weight:700;margin:16px 0 3px;color:var(--bvl-ink)}
.gradio-container #bvl-metrics-glossary dd{margin:0 0 10px;line-height:1.65;overflow-wrap:anywhere;color:var(--bvl-ink)}

.gradio-container .bvl-masthead {flex-wrap:wrap}
.gradio-container .bvl-project-buttons {display:flex;align-items:center;flex-wrap:wrap;gap:10px;margin-inline-start:clamp(34px,6vw,116px)}
.gradio-container .bvl-project-open,.gradio-container .bvl-project-back,.gradio-container .bvl-archive-download {display:inline-flex;align-items:center;justify-content:center;width:auto!important;padding:8px 16px;border:1px solid var(--bvl-line);border-radius:7px;background:var(--bvl-bg);color:var(--bvl-ink);font:inherit;font-size:.9rem;font-weight:700;line-height:1.4;cursor:pointer;min-height:40px;box-sizing:border-box}
.gradio-container .bvl-project-open:hover,.gradio-container .bvl-project-back:hover,.gradio-container .bvl-archive-download:hover {border-color:var(--bvl-accent);background:var(--bvl-accent-tint)}
.gradio-container .bvl-project-open:focus-visible,.gradio-container .bvl-project-back:focus-visible,.gradio-container .bvl-archive-download:focus-visible {outline:2px solid var(--bvl-focus);outline-offset:3px}
.gradio-container .bvl-project-dialog {position:fixed;inset:0;width:100vw;max-width:none;height:100dvh;max-height:none;margin:0;border:0;border-radius:0;background:var(--bvl-bg);color:var(--bvl-ink);padding:0;overflow:auto;overscroll-behavior:contain}
.gradio-container .bvl-project-dialog:not([open]) {display:none}
.gradio-container .bvl-project-dialog::backdrop {background:var(--bvl-bg)}
.gradio-container .bvl-project-inner {box-sizing:border-box;width:min(100%,1120px);min-height:100%;margin:auto;padding:clamp(20px,4vw,54px);background:var(--bvl-paper);border-inline:1px solid var(--bvl-line)}
.gradio-container .bvl-project-inner h1 {margin:18px 0 22px!important;font-size:clamp(1.55rem,3vw,2.4rem)!important;line-height:1.25!important;letter-spacing:-.025em;color:var(--bvl-ink)!important}
.gradio-container .bvl-project-inner h2 {font-size:1.13rem!important;margin:24px 0 10px!important;color:var(--bvl-ink)!important}
.gradio-container .bvl-project-inner p {font-size:1rem;line-height:1.7;max-width:95ch;margin:0 0 18px!important;color:var(--bvl-ink)}
.gradio-container .bvl-project-inner section {border-top:1px solid var(--bvl-line);padding-top:4px}
.gradio-container .bvl-project-links {display:flex;gap:12px;flex-wrap:wrap;margin-top:22px}
.gradio-container .bvl-project-links a {font-weight:650;color:var(--bvl-ink);text-decoration:underline;text-underline-offset:3px}
.gradio-container .bvl-archive-scroll {overflow:auto;max-width:100%;border:1px solid var(--bvl-line);border-radius:7px;margin:14px 0 20px}
.gradio-container .bvl-archive-scroll table {width:100%;border-collapse:collapse;text-align:start;white-space:normal;margin:0!important;font-size:.9rem;color:var(--bvl-ink)}
.gradio-container .bvl-archive-scroll th,.gradio-container .bvl-archive-scroll td {padding:12px 14px;border-bottom:1px solid var(--bvl-line);text-align:start;vertical-align:top;white-space:normal;overflow-wrap:anywhere}
.gradio-container .bvl-archive-scroll th {background:var(--bvl-accent-tint);font-weight:700}
@media(max-width:750px){.gradio-container .bvl-project-buttons {margin-inline-start:0;gap:8px;flex-basis:100%}.gradio-container .bvl-project-open{padding:7px 12px;min-height:38px}.gradio-container .bvl-archive-scroll table{min-width:580px}}

.gradio-container .bvl-project-lock {padding:20px;border:1px solid var(--bvl-line);border-radius:8px;background:var(--bvl-bg);margin:16px 0}
.gradio-container .bvl-project-locked-preview {filter:blur(4px);pointer-events:none;display:grid;gap:10px;padding:12px}
.gradio-container .bvl-project-locked-preview i {display:block;width:85%;height:16px;background:var(--bvl-line);border-radius:6px}
.gradio-container .bvl-project-locked-preview i:nth-child(2) {width:63%}
.gradio-container .bvl-project-locked-preview i:nth-child(3) {width:78%}
.gradio-container .bvl-archive-filters {display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:12px 0}
.gradio-container .bvl-archive-filters label {display:flex;flex-direction:column;gap:4px;font-weight:650}
.gradio-container .bvl-archive-filters select,.gradio-container .bvl-archive-filters button {border:1px solid var(--bvl-line);background:var(--bvl-bg);padding:8px;border-radius:6px;color:var(--bvl-ink);max-width:100%}
.gradio-container .bvl-archive-filters select {width:min(390px,70vw)}
.gradio-container .bvl-project-buttons {gap:8px;flex:0 1 auto}
.gradio-container .bvl-project-open {padding:7px 12px;min-height:38px}
.gradio-container .bvl-dataset-bridge {display:none!important}
.gradio-container .bvl-dataset-storage {padding:12px;border:1px solid var(--bvl-line);border-radius:8px;margin:15px 0}
.gradio-container .bvl-dataset-form {display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:12px 0}
.gradio-container .bvl-dataset label {display:block;font-size:.9rem;font-weight:600;color:var(--bvl-ink)}
.gradio-container .bvl-dataset input:not([type=file]),.gradio-container .bvl-dataset select {display:block;width:100%;box-sizing:border-box;padding:10px;margin:5px 0 12px;border:1px solid var(--bvl-line);border-radius:6px;background:var(--bvl-bg);color:var(--bvl-ink)}
.gradio-container .bvl-dataset button,.gradio-container .bvl-dataset-upload {display:inline-flex;align-items:center;justify-content:center;padding:8px 12px;border:1px solid var(--bvl-line);border-radius:7px;background:var(--bvl-bg);color:var(--bvl-ink);font:inherit;font-size:.9rem;cursor:pointer;min-height:38px}
.gradio-container .bvl-dataset-upload input {display:block;max-width:240px;margin-left:8px}
.gradio-container .bvl-dataset fieldset {border:1px solid var(--bvl-line);border-radius:8px;margin:20px 0;padding:15px}
.gradio-container .bvl-dataset-status {padding:8px;font-weight:650;color:var(--bvl-ink)}

"""

ACADEMIC_CSS += """

/* Shared page frame: only the content below the counters changes. */
.gradio-container .bvn-copy .bvl-badge-pair{display:flex;align-items:center;flex-wrap:wrap;gap:8px;margin:0 0 14px}.gradio-container .bvn-copy .bvl-badge-pair .bvl-prototype-badge{margin:0}.gradio-container .bvn-copy .bvl-beta-svg{display:inline-block;vertical-align:middle;flex-shrink:0;width:97.5px;height:30px}
.gradio-container .bvn-copy .bvl-prototype-badge{display:inline-flex;align-items:center;max-width:100%;border:1px solid #d8b76b;background:#2a3440;color:#ffe3a3!important;font-size:.78rem;font-weight:700;letter-spacing:.015em;padding:6px 10px;border-radius:5px;margin:0 0 14px;line-height:1.4}

.gradio-container .bvl-budget-counter{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:0;border:1px solid #927442;border-radius:9px;margin:12px 0 18px;background:#101d32;overflow:hidden;color:#f5edd8!important}
.gradio-container .bvl-budget-counter>div{min-width:0;padding:12px 16px;display:flex;flex-direction:column;gap:5px;box-sizing:border-box}
.gradio-container .bvl-budget-counter .bvl-budget-target{border-right:1px solid #675636}
.gradio-container .bvl-budget-counter strong{color:#ffe2a4!important;font-size:clamp(1.1rem,2vw,1.5rem)!important;line-height:1.25;font-weight:750!important;overflow-wrap:anywhere}
.gradio-container .bvl-budget-counter span{color:#f5edd8!important;font-size:.91rem;line-height:1.4}
.gradio-container .bvl-budget-counter a,.gradio-container .bvl-budget-counter a:visited{color:#ffe2a4!important;text-decoration:underline;text-underline-offset:.17em;align-self:start}
.gradio-container .bvl-budget-counter a:focus-visible{outline:2px solid #e0bf6e;outline-offset:3px}
.gradio-container .bvl-budget-counter .bvl-budget-external{grid-column:1/-1;border-top:1px solid #675636;background:#17283d;padding:9px 16px}
.gradio-container .bvl-budget-counter .bvl-budget-external strong{font-size:.94rem!important}
.gradio-container .bvl-budget-counter .bvl-budget-external span{font-size:.84rem}
@media(max-width:420px){.gradio-container .bvl-budget-counter>div{padding:9px 10px}.gradio-container .bvl-budget-counter .bvl-budget-founder{padding-inline-end:53px}.gradio-container .bvl-budget-counter span{font-size:.84rem}.gradio-container .bvl-budget-counter strong{font-size:1.03rem!important}.gradio-container .bvl-budget-counter .bvl-budget-external{padding:9px 10px}}


.gradio-container #bvl-budget-open{align-self:start;min-height:38px;padding:6px 9px;margin-top:3px;border:1px solid #b99956;border-radius:5px;background:#233958!important;color:#ffe2a4!important;font-size:.84rem!important;font-weight:650;text-align:left;white-space:normal;cursor:pointer;line-height:1.35}
.gradio-container #bvl-budget-open:hover,.gradio-container #bvl-budget-open:focus-visible{background:#344c6d!important;outline:2px solid #e0bf6e;outline-offset:2px}
.gradio-container #bvl-budget-breakdown{margin:16px 0 0;border:1px solid var(--bvl-line);border-radius:7px;background:var(--bvl-paper);padding:0!important}
.gradio-container #bvl-author-motivation{border-left:3px solid #b99956;padding:8px 16px 12px;margin:8px 0 18px;overflow-wrap:anywhere}
.gradio-container #bvl-author-motivation .bvl-author-note{font-weight:650;letter-spacing:.015em}
.gradio-container #bvl-author-motivation a{color:#263e54!important;text-decoration:underline;text-underline-offset:3px}
.dark .gradio-container #bvl-author-motivation a{color:#f3d897!important}
.gradio-container #bvl-quality-evidence{margin:16px 0;border:1px solid #a98a4b;border-radius:7px;overflow-wrap:anywhere}
.gradio-container #bvl-quality-evidence>summary{padding:12px 14px!important;min-height:44px;background:#182d4d;color:#f9edda!important;font-weight:700;cursor:pointer;border-radius:6px}
.gradio-container #bvl-quality-evidence>summary:focus-visible{outline:3px solid #c9a55f;outline-offset:3px}
.gradio-container .bvl-quality-body{padding:10px 16px 16px}
.gradio-container .bvl-quality-body li{margin:8px 0;line-height:1.55}
.gradio-container .bvl-quality-digests dd{margin:4px 0 10px!important;overflow-wrap:anywhere;word-break:break-all}
.gradio-container .bvl-quality-digests dt{font-weight:650}
.gradio-container .bvl-quality-links{margin-top:12px;display:flex;flex-wrap:wrap;gap:8px 24px;list-style:none;padding:0}
.gradio-container .bvl-quality-links a{font-weight:650;text-decoration:underline;text-underline-offset:3px;color:#263e54!important}
.dark .gradio-container .bvl-quality-links a{color:#f3d897!important}
.gradio-container #bvl-budget-breakdown>summary{padding:12px 14px!important;min-height:44px;background:#182d4d;color:#f9edda!important;font-weight:700;cursor:pointer;border-radius:6px}
.gradio-container #bvl-budget-breakdown>summary:focus-visible{outline:3px solid #c9a55f;outline-offset:3px}
.gradio-container #bvl-budget-breakdown>p{margin:12px 14px!important}
.gradio-container .bvl-budget-table-scroll{overflow-x:auto;margin:12px;max-width:calc(100% - 24px);border:1px solid var(--bvl-line);border-radius:5px}
.gradio-container .bvl-budget-table-scroll:focus-visible{outline:2px solid var(--bvl-focus)}
.gradio-container .bvl-budget-table{border-collapse:collapse;width:100%;min-width:560px;font-size:.91rem!important}
.gradio-container .bvl-budget-table caption{padding:10px;text-align:left;font-weight:750;background:#182d4d;color:#f9edda!important}
.gradio-container .bvl-budget-table :is(th,td){text-align:left;vertical-align:top;padding:9px 11px;border:1px solid var(--bvl-line);color:var(--bvl-ink)!important}
.gradio-container .bvl-budget-table td{text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
.gradio-container .bvl-budget-table .bvl-budget-total :is(th,td){font-weight:750;background:#182d4d!important;color:#ffe2a4!important}
.gradio-container .bvl-budget-table-hint{display:none;font-size:.84rem;color:var(--bvl-ink)!important}@media(max-width:700px){.gradio-container .bvl-budget-table-hint{display:block}}


.gradio-container .bvn-copy #bvl-globe-pause{min-height:44px;width:auto!important;display:inline-flex;align-items:center;justify-content:center;padding:6px 12px;margin:0 0 10px;border:1px solid #a68a52;border-radius:6px;background:#132337;color:#f5deb0!important;font:inherit;font-size:.84rem!important;text-align:left;cursor:pointer}
.gradio-container .bvn-copy #bvl-globe-pause[aria-pressed="true"]{color:#ffe3a3!important;border-color:#edcb81}
.gradio-container .bvn-copy #bvl-globe-pause:focus-visible{outline:2px solid #edcb81;outline-offset:3px}
html[data-bvl-globe-paused="1"] .bvn-svg,html[data-bvl-globe-paused="1"] .bvn-svg *{animation-play-state:paused!important}


.gradio-container #bvl-infographic{margin:20px 0 26px}
.gradio-container .bvl-infographic-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;align-items:start}.gradio-container .bvl-infographic-grid>.bvl-infographic-detail[open]{grid-column:1/-1}.gradio-container .bvl-infographic-grid>.bvl-infographic-detail{min-width:0}
.gradio-container .bvl-infographic-detail{border:1px solid var(--bvl-line);border-radius:9px;background:var(--bvl-paper);padding:0!important}
.gradio-container .bvl-infographic-detail>summary{display:flex;flex-direction:column;align-items:center;gap:12px;list-style:none;cursor:zoom-in;padding:14px!important;min-height:44px;color:var(--bvl-ink)!important}
.gradio-container .bvl-infographic-detail>summary::-webkit-details-marker{display:none}
.gradio-container .bvl-infographic-detail>summary:focus-visible{outline:3px solid #c9a55f;outline-offset:3px}
.gradio-container .bvl-infographic-detail>summary>span{overflow-wrap:anywhere;max-width:100%;box-sizing:border-box;color:#ffe2a4!important;background:#182d4d;border:1px solid #b99956;border-radius:5px;padding:7px 12px;font-weight:650;text-align:center}
.gradio-container .bvl-infographic-detail>summary img{display:block;width:min(100%,300px);max-width:100%;height:auto;object-fit:contain;border:1px solid #a98a4b;border-radius:5px}
.gradio-container .bvl-infographic-detail[open]>summary{cursor:zoom-out}
.gradio-container .bvl-infographic-detail[open]>summary img{width:min(100%,1530px)}
.gradio-container #bvl-infographic .bvl-infographic-caption{padding:12px 2px 0;color:var(--bvl-ink)!important;font-size:.92rem!important}

/* Shared native banner follows the approved muted gold/navy palette in every locale and theme. */
.gradio-container .bvn-copy .bvn-author,.gradio-container .bvn-copy .bvn-eyebrow{color:#edcb81!important}
.gradio-container .bvn-feature{--bvn-signal:#edcb81;border-top-color:#b58a3f!important}
.gradio-container .bvn-key-reference,.gradio-container .bvn-key-review{border-color:#edcb81!important}
.gradio-container .bvn-svg .bvn-path{stroke:#b98f48!important}
.gradio-container .bvn-svg .bvn-signal{stroke:#ffe9a7!important}
.gradio-container .bvn-svg .bvn-reference,.gradio-container .bvn-svg .bvn-reference-ring,.gradio-container .bvn-svg .bvg-reference-reticle{stroke:#edcb81!important}
.gradio-container .bvn-svg :is(.bvn-junctions,.bvg-earth-signal-node,.bvg-sat-signal-node){fill:#edcb81!important;stroke:#634b2d!important}
.gradio-container #bvl-scroll-top {position:fixed!important;right:max(18px,env(safe-area-inset-right));bottom:max(120px,calc(env(safe-area-inset-bottom) + 120px));width:44px!important;height:44px;display:inline-flex!important;align-items:center;justify-content:center;border:1px solid var(--bvl-line);border-radius:9px;background:var(--bvl-paper);color:var(--bvl-ink);z-index:80;box-shadow:0 4px 16px rgba(0,0,0,.22);cursor:pointer}
.gradio-container #bvl-scroll-top:hover,.gradio-container #bvl-scroll-top:focus-visible {border-color:var(--bvl-accent);background:var(--bvl-accent-tint);outline:2px solid var(--bvl-focus);outline-offset:2px}
@media(max-width:750px){.gradio-container #bvl-scroll-top {right:10px;bottom:max(160px,calc(env(safe-area-inset-bottom) + 160px))}}
.gradio-container .bvl-project-page,.gradio-container #bvl-lab-content {scroll-margin-top:20px}
.gradio-container .bvl-masthead {justify-content:flex-start;gap:clamp(8px,1vw,18px)}
.gradio-container .bvl-project-buttons {margin-inline-start:auto;justify-content:flex-end;gap:6px}
.gradio-container .bvl-project-open {border:1px solid transparent;background:transparent;padding:7px 10px;white-space:nowrap;min-height:44px;min-width:44px}
.gradio-container .bvl-project-open[aria-current="page"] {border-color:var(--bvl-accent);background:var(--bvl-accent-tint);color:var(--bvl-ink)}
.gradio-container #bvl-menu-toggle,.gradio-container #bvl-lang-toggle,.gradio-container .bvl-lang-trigger {display:none!important}
.gradio-container #bvl-project-content,.gradio-container .bvl-project-page {display:none!important}
html:is([data-bvl-view="about"],[data-bvl-view="results"],[data-bvl-view="dataset"],[data-bvl-view="protocol"],[data-bvl-view="support"]) .gradio-container #bvl-project-content {display:block!important}
html:is([data-bvl-view="about"],[data-bvl-view="results"],[data-bvl-view="dataset"],[data-bvl-view="protocol"],[data-bvl-view="support"]) .gradio-container #bvl-lab-content {display:none!important}
html[data-bvl-view="about"] .gradio-container #bvl-about-page,html[data-bvl-view="results"] .gradio-container #bvl-results-page,html[data-bvl-view="dataset"] .gradio-container #bvl-dataset-page,html[data-bvl-view="protocol"] .gradio-container #bvl-protocol-page,html[data-bvl-view="support"] .gradio-container #bvl-support-page {display:block!important}
.gradio-container .bvl-project-inner {width:100%;min-height:0;border:1px solid var(--bvl-line);border-top:3px solid var(--bvl-accent);border-radius:8px;padding:clamp(16px,3vw,44px);margin:0}
@media(max-width:1250px){
  .gradio-container #bvl-menu-toggle,.gradio-container #bvl-lang-toggle {display:inline-flex!important;align-items:center;justify-content:center;width:44px;height:44px;border:1px solid var(--bvl-line);border-radius:7px;background:var(--bvl-bg);color:var(--bvl-ink);cursor:pointer;flex:0 0 auto}
  .gradio-container #bvl-menu-toggle {margin-inline-start:auto;}
  .gradio-container #bvl-lang-toggle {width:auto!important;padding:0 12px;gap:8px;font-size:.9rem;font-weight:700;white-space:nowrap}
  .gradio-container .bvl-wordmark {flex:1 1 auto;min-width:0}
  .gradio-container #bvl-menu-items {display:none!important;flex-basis:100%;margin:4px 0 0;align-items:stretch;flex-direction:column}
  html[data-bvl-menu="1"] .gradio-container #bvl-menu-items {display:flex!important}
  .gradio-container #bvl-menu-items button {width:100%!important;justify-content:flex-start;white-space:normal}
  .gradio-container .bvl-lang-trigger {display:block!important;padding:0!important}
  .gradio-container #bvl-language-picker {display:none!important}
  html[data-bvl-lang="1"] .gradio-container #bvl-language-picker {display:block!important}
}

"""

# Scoped graph styling is appended after existing project-page CSS.
ACADEMIC_CSS += "\n" + '.bvl-mm{--mm-gold:#edcb81;--mm-line:#557486;--mm-panel:#102334;--mm-panel2:#132d3d;--mm-ink:#e8f2ff;box-sizing:border-box;color:var(--mm-ink);background:radial-gradient(ellipse at 15% 45%,#1b3448 0%,#0b1c2b 50%,#081523 100%);border:1px solid #496071;border-radius:20px;padding:24px;overflow:hidden;isolation:isolate;font-family:system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}\n.bvl-mm *, .bvl-mm *::before,.bvl-mm *::after{box-sizing:border-box}\n.bvl-mm .bvl-mm-head h2{color:var(--mm-gold);font-size:clamp(19px,2.5vw,27px);margin:0 0 9px;font-weight:760;letter-spacing:.015em}\n.bvl-mm .bvl-mm-head p{color:#b6c7d6;margin:0 0 30px;line-height:1.55;font-size:14px}\n.bvl-mm-network{display:grid;grid-template-columns:minmax(150px,23%) minmax(0,1fr);align-items:stretch;gap:34px}\n.bvl-mm-root{display:grid;place-items:center;position:relative}\n.bvl-mm-root::after{position:absolute;content:"";left:100%;width:35px;height:2px;top:50%;background:var(--mm-gold);box-shadow:0 0 7px #edcb8140}\n.bvl-mm-rootnode{position:relative;width:100%;padding:22px 15px;text-align:center;background:linear-gradient(145deg,#173349,#203847);border:1.5px solid var(--mm-gold);box-shadow:0 0 24px #edcb811d;border-radius:15px;line-height:1.35;font-size:clamp(15px,1.7vw,20px);color:#fff}\n.bvl-mm-root-icon{display:block;color:var(--mm-gold);font-size:23px;line-height:1.3;margin-bottom:5px}\n.bvl-mm-branches{position:relative;display:grid;gap:10px;padding-left:24px;min-width:0}\n.bvl-mm-branches::before{content:"";position:absolute;left:0;top:28px;bottom:28px;width:2px;background:linear-gradient(var(--mm-line),var(--mm-gold) 50%,var(--mm-line));opacity:.85}\n.bvl-mm-branch{display:block;position:relative;min-width:0;min-height:56px;border:0!important;padding:0!important;margin:0!important;background:none!important}\n.bvl-mm-branch::before{position:absolute;content:"";left:-24px;width:24px;top:50%;height:2px;background:var(--mm-line);z-index:0}\n.bvl-mm-branch[open]::before{background:var(--mm-gold);box-shadow:0 0 9px #edcb8170}\n.bvl-mm-branch summary{list-style:none;display:flex;align-items:center;gap:10px;min-height:56px;width:100%;padding:10px 13px;cursor:pointer;border:1px solid #567181;background:linear-gradient(145deg,var(--mm-panel2),var(--mm-panel));border-radius:11px;color:var(--mm-ink);font-weight:650;font-size:14px;line-height:1.4;position:relative;z-index:1;overflow-wrap:anywhere;touch-action:manipulation}\n.bvl-mm-branch summary::-webkit-details-marker{display:none}\n.bvl-mm-branch summary:hover{border-color:var(--mm-gold)}\n.bvl-mm-branch summary:focus-visible{outline:3px solid var(--mm-gold);outline-offset:3px}\n.bvl-mm-index{color:var(--mm-gold);font-size:11px;font-weight:700;letter-spacing:.09em;flex:0 0 auto}\n.bvl-mm-title{min-width:0;flex:1}\n.bvl-mm-toggle{flex:0 0 18px;display:grid;place-items:center;width:18px;height:18px;border:1px solid #b8c7d4;border-radius:50%;color:#fff;font-size:13px;line-height:1}\n.bvl-mm-toggle::before{content:"+"}.bvl-mm-branch[open] .bvl-mm-toggle::before{content:"−"}\n.bvl-mm-branch[open] summary{border-color:var(--mm-gold);box-shadow:0 0 14px #edcb8125;width:42%;position:absolute;top:50%;transform:translateY(-50%);background:linear-gradient(145deg,#203e52,#14293b)}\n.bvl-mm-children{display:grid!important;gap:9px;position:relative;margin:0 0 0 48%!important;padding:0 0 0 25px!important;list-style:none!important;min-height:56px}\n.bvl-mm-branch:not([open]) .bvl-mm-children{display:none!important}\n.bvl-mm-children::before{content:"";position:absolute;left:0;top:16px;bottom:16px;width:1.5px;background:var(--mm-line)}\n.bvl-mm-children::after{content:"";position:absolute;left:-12%;width:12%;top:50%;height:1.5px;background:var(--mm-gold);box-shadow:0 0 6px #edcb8160;animation:bvl-mm-signal 3s ease-in-out infinite}\n.bvl-mm-children li{position:relative;list-style:none!important;padding:11px 13px!important;margin:0!important;background:#123343;border:1px solid #486a70;border-radius:9px;line-height:1.45;font-size:13px;color:#e9f1f5;overflow-wrap:anywhere}\n.bvl-mm-children li::before{content:"";position:absolute;left:-25px;width:25px;height:1.5px;top:50%;background:var(--mm-line)}\n.bvl-mm-children li::after{content:"";position:absolute;left:-3px;top:calc(50% - 3px);width:6px;height:6px;border-radius:50%;background:var(--mm-gold)}\n@keyframes bvl-mm-signal{0%,100%{opacity:.65;box-shadow:0 0 5px #edcb8145}50%{opacity:1;box-shadow:0 0 10px #edcb8170}}\n@media(max-width:800px){.bvl-mm{padding:16px;border-radius:14px}.bvl-mm-network{display:block}.bvl-mm-root{display:block;padding:0 0 25px;max-width:350px}.bvl-mm-root::after{left:23px;top:auto;bottom:0;height:25px;width:2px}.bvl-mm-branches{margin-left:23px;padding-left:17px;gap:12px}.bvl-mm-branches::before{top:0;bottom:27px}.bvl-mm-branch::before{left:-17px;width:17px;top:28px}.bvl-mm-branch[open] summary{position:relative;top:auto;transform:none;width:100%}.bvl-mm-children{margin:10px 0 0 14px!important;padding-left:19px!important}.bvl-mm-children::before{top:0;bottom:16px}.bvl-mm-children::after{top:-10px;left:0;width:1.5px;height:10px}.bvl-mm-children li::before{left:-19px;width:19px}.bvl-mm-branch summary{font-size:14px}.bvl-mm-children li{font-size:13px}}\n@media(prefers-reduced-motion:reduce){.bvl-mm-children::after{animation:none}}\n\n.gradio-container .bvl-project-inner .bvl-mm{margin:24px 0;padding:24px;border:1px solid #476b80;background:repeating-linear-gradient(90deg,#549ed00c 0 1px,transparent 1px 48px),repeating-linear-gradient(0deg,#549ed00a 0 1px,transparent 1px 48px),radial-gradient(ellipse at 15% 45%,#1b3448 0%,#0b1c2b 50%,#081523 100%)}\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-head h2{color:var(--mm-gold)!important;margin:0 0 9px!important;font-size:clamp(19px,2.5vw,27px)!important}\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-head p{color:#b6c7d6;margin:0 0 30px!important;line-height:1.55;font-size:14px}\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-rootnode strong{color:#fff!important}\n.bvl-mm-branch summary{border-color:#527f98}\n.bvl-mm-branch summary:hover{box-shadow:0 0 12px #4cc8ff46}\n.bvl-mm-children li{border-color:#38769a;background:#102c40}\n.bvl-mm-children li::before{background:linear-gradient(90deg,#557486,#56bde5)}\n@media(max-width:800px){.gradio-container .bvl-project-inner .bvl-mm{padding:16px}}\n'

ACADEMIC_CSS += "\n" + '\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-branch summary{display:flex!important;list-style:none!important;align-items:center!important;gap:10px!important;padding:10px 13px!important;color:var(--mm-ink)!important}\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-index{display:block!important;color:var(--mm-gold)!important;font-size:11px!important;flex:0 0 auto!important;margin:0!important}\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-title{display:block!important;flex:1!important;min-width:0!important;margin:0!important}\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-toggle{display:grid!important;place-items:center!important;width:18px!important;height:18px!important;border:1px solid #b8c7d4!important;border-radius:50%!important;flex:0 0 18px!important;margin:0!important}\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-rootnode{border:1.5px solid var(--mm-gold)!important}\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-root-icon{display:block!important;color:var(--mm-gold)!important}\n'

ACADEMIC_CSS += "\n" + '\n.gradio-container .bvl-project-inner .bvl-mm{position:relative;overflow:hidden;background:radial-gradient(ellipse at 8% 54%,#153c59 0%,#0e2539 34%,#071522 78%);box-shadow:inset 0 1px 0 #7bb8dd35,0 20px 50px #030b1550}\n.bvl-mm::before{content:"";position:absolute;z-index:-1;left:-32%;right:-32%;top:-15%;height:120%;transform:perspective(650px) rotateX(48deg);transform-origin:center 42%;background:repeating-linear-gradient(90deg,#43b6ee24 0 1px,transparent 1px 67px),repeating-linear-gradient(0deg,#43b6ee23 0 1px,transparent 1px 67px);mask-image:linear-gradient(transparent 0%,#0008 30%,#000d 65%,transparent 100%);pointer-events:none}\n.bvl-mm .bvl-mm-head{position:relative;border-bottom:1px solid #4780a15e;margin-bottom:27px;padding-bottom:16px}\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-head p{margin-bottom:0!important}\n.bvl-mm-network{position:relative}\n.bvl-mm-rootnode{background:linear-gradient(135deg,#0b1d2e,#163c51 55%,#132a42);box-shadow:0 0 34px #edcb8130,inset 0 0 22px #53c8ff18}\n.bvl-mm-rootnode::before{content:"";position:absolute;inset:-7px;border:1px solid #d7b66f48;border-radius:19px;pointer-events:none}\n.bvl-mm-root-icon{font-size:29px;filter:drop-shadow(0 0 8px #edcb8180)}\n.bvl-mm-root::after{background:linear-gradient(90deg,#edcb81,#83d9ff);box-shadow:0 0 9px #79ddff66}\n.bvl-mm-branches::before{background:linear-gradient(#3b6482,#60c4f0 40%,#f0ca79 57%,#315c79);box-shadow:0 0 7px #56bde54a}\n.bvl-mm-branch summary{background:linear-gradient(135deg,#0e2941,#112235 70%);box-shadow:inset 0 1px 0 #8fceff17,0 3px 11px #020b1540}\n.bvl-mm-branch[open] summary{background:linear-gradient(135deg,#23465d,#122b43 70%);box-shadow:0 0 12px #f0c77a50,inset 0 0 10px #4bc8ff26}\n.bvl-mm-children li{background:linear-gradient(135deg,#112f49,#123245);box-shadow:inset 0 1px 0 #5bc9fa29,0 3px 9px #030c1544}\n.bvl-mm-children li::after{box-shadow:0 0 8px #f3cb86b0}\n.bvl-mm-children::after{background:repeating-linear-gradient(90deg,#edcb81 0 12px,#50d5ff 12px 17px,#edcb81 17px 30px);background-size:60px 100%;animation:bvl-mm-flow 3.5s linear infinite;box-shadow:0 0 8px #76dfff80}\n@keyframes bvl-mm-flow{from{background-position:60px 0}to{background-position:0 0}}\n@media(prefers-reduced-motion:reduce){.bvl-mm-children::after{animation:none!important}}\n@media(max-width:800px){.bvl-mm::before{opacity:.4}.bvl-mm-children::after{background:var(--mm-gold);animation:none}}\n\n.bvl-mm .bvl-mm-head h2{letter-spacing:.032em}\n@media(min-width:950px){\n.bvl-mm-network{display:grid;grid-template-columns:minmax(0,1fr) minmax(175px,.52fr) minmax(0,1fr);grid-auto-rows:auto;gap:30px 60px;align-items:start;padding:12px 0 22px}\n.bvl-mm-root{grid-column:2;grid-row:1/span 4;position:relative;align-self:stretch;display:grid;place-items:center}\n.bvl-mm-root::before{content:"";position:absolute;top:26px;bottom:26px;left:50%;width:2px;background:linear-gradient(transparent,#56cafe 19%,#ecca83 50%,#56cafe 81%,transparent);box-shadow:0 0 10px #53b8f1a0;z-index:0}\n.bvl-mm-root::after{display:none}\n.bvl-mm-rootnode{width:100%;min-height:180px;aspect-ratio:1;display:flex;flex-direction:column;align-items:center;justify-content:center;border-radius:50%!important;z-index:3;padding:24px 20px;box-shadow:0 0 35px #40b8f04b,inset 0 0 28px #efce7d28}\n.bvl-mm-rootnode::before{border-radius:50%!important;inset:-8px;border:1px solid #6fc9f567!important}\n.bvl-mm-rootnode::after{content:"";position:absolute;inset:-17px;border:1px dashed #d8b76a83;border-radius:50%;pointer-events:none;animation:bvl-mm-rotate 32s linear infinite}\n.bvl-mm-branches{display:contents}\n.bvl-mm-branches::before{display:none}\n.bvl-mm-branch{min-height:0!important;align-self:start}\n.bvl-mm-branch:nth-child(odd){grid-column:1}\n.bvl-mm-branch:nth-child(even){grid-column:3}\n.bvl-mm-branch:nth-child(1),.bvl-mm-branch:nth-child(2){grid-row:1}\n.bvl-mm-branch:nth-child(3),.bvl-mm-branch:nth-child(4){grid-row:2}\n.bvl-mm-branch:nth-child(5),.bvl-mm-branch:nth-child(6){grid-row:3}\n.bvl-mm-branch:nth-child(7){grid-row:4}\n.bvl-mm-branch::before{top:32px;width:calc(60px + 24%);height:2px;background:linear-gradient(90deg,#3b81ab,#74d5ff 70%,#f2ce87);box-shadow:0 0 7px #4cc7ff50;z-index:0}\n.bvl-mm-branch:nth-child(odd)::before{left:100%}\n.bvl-mm-branch:nth-child(even)::before{left:auto;right:100%;transform:scaleX(-1)}\n.bvl-mm-branch[open]::before{background:repeating-linear-gradient(90deg,#edcb81 0 12px,#4fe5ff 12px 17px,#edcb81 17px 30px);background-size:60px 100%;animation:bvl-mm-flow 3.5s linear infinite}\n.bvl-mm-branch summary,.bvl-mm-branch[open] summary{width:100%;min-height:66px;position:relative;top:auto;transform:none;letter-spacing:.01em;text-wrap:balance}\n.bvl-mm-branch summary{border-radius:9px!important;border-color:#4da5cf;background:linear-gradient(135deg,#173b57,#0d2338 80%)}\n.bvl-mm-branch[open] summary{border-color:#edcb81}\n.bvl-mm-children{margin:0 10px 0 23px!important;padding:18px 0 0 21px!important;gap:10px;min-height:0}\n.bvl-mm-children::before{left:0;top:0;bottom:24px;background:linear-gradient(#60c6f0,#edcb81)}\n.bvl-mm-children::after{display:none}\n.bvl-mm-children li::before{left:-21px;width:21px}\n.bvl-mm-children li{padding:10px 12px!important;font-size:13px;line-height:1.45}\n}\n@keyframes bvl-mm-rotate{from{transform:rotate(0deg)}to{transform:rotate(360deg)}}\n@media(prefers-reduced-motion:reduce){.bvl-mm-rootnode::after,.bvl-mm-branch[open]::before{animation:none!important}}\n\n@media(min-width:950px){\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-network{display:grid!important}\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-root{display:grid!important}\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-rootnode{display:flex!important}\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-branches{display:contents!important}\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-branch summary{width:100%!important}\n}\n'

ACADEMIC_CSS += "\n" + '\n.bvl-mm .bvl-mm-atom{display:block;flex:none;width:min(114px,80%);height:auto;overflow:visible;filter:drop-shadow(0 0 7px #35baff44);margin:0 auto 2px}\n.bvl-mm-atom-orbits{transform-box:view-box;transform-origin:50% 50%;animation:bvl-mm-orbital-rotation 36s linear infinite}\n@keyframes bvl-mm-orbital-rotation{to{transform:rotate(360deg)}}\n.bvl-mm-root-icon{margin:0!important;line-height:1!important}\n.bvl-mm .bvl-mm-rootnode{min-height:200px;padding:16px 18px;font-size:clamp(14px,1.6vw,20px)}\n.bvl-mm-rootnode::after{animation:none!important;opacity:.7}\n.bvl-mm-branch[open]::before{animation:none!important;background:linear-gradient(90deg,#3b81ab,#74d5ff 70%,#e6c486)!important;box-shadow:0 0 9px #4cc7ff50!important}\n@media(min-width:950px){\n.bvl-mm-branch::before{width:calc(60px + 26%)}\n.bvl-mm-branch[open]::after{content:"";position:absolute;top:29px;width:14px;height:7px;border-radius:2px;background:#dff9ff;box-shadow:0 0 8px #42d9ff,0 0 15px #36a5ff;opacity:0;z-index:2;pointer-events:none}\n.bvl-mm-branch:nth-child(odd)[open]::after{left:100%;animation:bvl-mm-packet-left 2.5s ease-in-out 2}\n.bvl-mm-branch:nth-child(even)[open]::after{right:100%;animation:bvl-mm-packet-right 2.5s ease-in-out 2}\n.bvl-mm-rootnode{aspect-ratio:auto;min-height:200px;}\n}\n@keyframes bvl-mm-packet-left{0%{left:calc(100% + 60px + 26%);opacity:0}12%{opacity:1}87%{opacity:1}100%{left:100%;opacity:0}}\n@keyframes bvl-mm-packet-right{0%{right:calc(100% + 60px + 26%);opacity:0}12%{opacity:1}87%{opacity:1}100%{right:100%;opacity:0}}\n.bvl-mm-branch[open] .bvl-mm-children li{animation:bvl-mm-child-edge 2.4s ease-in-out 2;border-color:#477d9c}\n.bvl-mm-branch[open] .bvl-mm-children li:nth-child(2){animation-delay:.28s}\n.bvl-mm-branch[open] .bvl-mm-children li:nth-child(3){animation-delay:.56s}\n.bvl-mm-branch[open] .bvl-mm-children li::before{background:linear-gradient(90deg,#4e85a7,#75ddff,#e3c780);background-size:200% 100%;animation:bvl-mm-child-path 2.4s linear 2}\n.bvl-mm-branch[open] .bvl-mm-children li:nth-child(2)::before{animation-delay:.28s}\n.bvl-mm-branch[open] .bvl-mm-children li:nth-child(3)::before{animation-delay:.56s}\n@keyframes bvl-mm-child-edge{0%,100%{border-color:#477d9c;box-shadow:inset 0 1px 0 #5bc9fa29,0 3px 9px #030c1544}52%{border-color:#dfc57c;box-shadow:inset 0 0 8px #4bc8ff26,0 0 8px #edcb8130}}\n@keyframes bvl-mm-child-path{from{background-position:-200% 0}to{background-position:200% 0}}\n@media(max-width:949px){.bvl-mm .bvl-mm-rootnode{min-height:0}.bvl-mm .bvl-mm-atom{width:100px}}\n@media(prefers-reduced-motion:reduce){.bvl-mm-atom-orbits,.bvl-mm-branch[open]::after,.bvl-mm-branch[open] .bvl-mm-children li,.bvl-mm-branch[open] .bvl-mm-children li::before{animation:none!important}}\n\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-concept-caption{color:#8fb1c9!important;font-size:12px!important;margin-top:7px!important}\n'

ACADEMIC_CSS += "\n" + '\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-credit{display:flex!important;justify-content:flex-end!important;align-items:center!important;padding-top:13px!important;margin-top:17px!important;border-top:1px solid #416b8460}\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-credit a{font-size:11px!important;line-height:1.5!important;font-weight:600!important;letter-spacing:.035em;color:#e9ca83!important;text-decoration:none!important;text-align:right}\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-credit a:hover{text-decoration:underline!important;text-underline-offset:3px}\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-credit a:focus-visible{outline:2px solid #e9ca83;outline-offset:3px;border-radius:2px}\n'

ACADEMIC_CSS += "\n" + '\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-rootnode{box-sizing:border-box!important;width:min(100%,220px)!important;aspect-ratio:1 / 1!important;height:auto!important;min-height:0!important;max-height:none!important;border-radius:50%!important;display:flex!important;flex-direction:column;align-items:center;justify-content:center;padding:18px!important}\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-rootnode::before{border-radius:50%!important}\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-rootnode strong{max-width:100%;overflow-wrap:anywhere;font-size:clamp(14px,1.5vw,19px)!important;line-height:1.32}\n.gradio-container #bvl-shared-credit{width:100%;display:block!important}\n@media(max-width:949px){\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-rootnode{width:min(100%,194px)!important;padding:14px!important;margin:0}\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-root{display:block!important}\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-root::after{display:block;left:23px;width:calc(min(97px,50%) - 23px);height:25px;bottom:0;top:auto;background:none;border-right:2px solid #edcb81;border-bottom:2px solid #edcb81;border-radius:0 0 4px 0;box-shadow:none}\n.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-rootnode::before{inset:-5px}\n}\n'

ACADEMIC_CSS += """
/* The map always has a dark backdrop, independent of the Gradio theme. */
.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-branch :is(summary,.bvl-mm-title,.bvl-mm-toggle,li,li span){color:var(--mm-ink)!important}
.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-branch .bvl-mm-index{color:var(--mm-gold)!important}
.gradio-container .bvl-project-inner .bvl-mm .bvl-mm-head p{color:#d8e5f0!important}
.gradio-container .bvl-project-inner .bvl-mm #bvl-map-pause{min-height:44px;padding:6px 12px;margin:0 0 14px;width:auto;border:1px solid #8eabbd;border-radius:7px;background:#132d3d;color:var(--mm-ink)!important;font:inherit;font-size:.85rem;cursor:pointer}
.gradio-container .bvl-project-inner .bvl-mm #bvl-map-pause[aria-pressed="true"]{border-color:var(--mm-gold);color:var(--mm-gold)!important}
.gradio-container .bvl-project-inner .bvl-mm #bvl-map-pause:focus-visible{outline:2px solid var(--mm-gold);outline-offset:3px}
html[data-bvl-map-paused="1"] .bvl-mm,html[data-bvl-map-paused="1"] .bvl-mm *,html[data-bvl-map-paused="1"] .bvl-mm *::before,html[data-bvl-map-paused="1"] .bvl-mm *::after{animation-play-state:paused!important}
.gradio-container #bvl-scroll-top{right:max(40px,calc((100vw - 1520px)/2 + 24px),env(safe-area-inset-right))}
@media(max-width:750px){.gradio-container #bvl-scroll-top{right:max(16px,env(safe-area-inset-right))}}
@media(prefers-reduced-motion:reduce){.bvl-mm,.bvl-mm *,.bvl-mm *::before,.bvl-mm *::after{animation:none!important}}
"""

ACADEMIC_CSS += """
/* Public transparency panel: neutral status text, no funding claims encoded by colour. */
.gradio-container .bvl-support-date{font-weight:650;color:var(--bvl-ink);margin-bottom:20px!important}
.gradio-container .bvl-support-overview{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin-bottom:20px}
.gradio-container .bvl-support-overview article,.gradio-container .bvl-support-confirmed{border:1px solid var(--bvl-line);border-top:3px solid #b58a3f;border-radius:8px;padding:16px;background:var(--bvl-paper)}
.gradio-container .bvl-support-programme-budget{grid-column:1/-1}
.gradio-container .bvl-support-overview article h2{margin-top:0!important}
.gradio-container .bvl-support-amount{font-size:1.55rem!important;font-weight:750!important;line-height:1.2!important}
 .gradio-container .bvl-support-provider{border:1px solid var(--bvl-line);border-inline-start:3px solid var(--bvl-accent);border-radius:8px;padding:14px 16px;margin:12px 0;background:var(--bvl-paper)}
html .gradio-container #bvl-support-page .bvl-project-inner :is(a[href],a[href]:visited,a[href]:hover,a[href]:focus-visible){color:#263e54!important;text-decoration:underline;text-decoration-color:#b58a3f;text-underline-offset:3px}
html.dark .gradio-container #bvl-support-page .bvl-project-inner :is(a[href],a[href]:visited,a[href]:hover,a[href]:focus-visible),html .dark .gradio-container #bvl-support-page .bvl-project-inner :is(a[href],a[href]:visited,a[href]:hover,a[href]:focus-visible),html .gradio-container.dark #bvl-support-page .bvl-project-inner :is(a[href],a[href]:visited,a[href]:hover,a[href]:focus-visible){color:#f3d897!important;text-decoration-color:#edcb81}
.gradio-container .bvl-support-provider h3{margin:0 0 5px!important;font-size:1.1rem!important;color:var(--bvl-ink)!important;overflow-wrap:anywhere}
  .gradio-container .bvl-support-provider[data-support-tone="pending"]{border-inline-start-color:#557b9a}
.gradio-container .bvl-support-provider[data-support-tone="muted"]{border-inline-start-color:#858c96}
.gradio-container .bvl-support-provider[data-support-tone="confirmed"]{border-color:#c89b4b;border-width:2px}
.gradio-container .bvl-support-cta-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:12px 0 20px}
.gradio-container .bvl-support-cta-grid article{border:1px solid var(--bvl-line);border-top:2px solid #b58a3f;border-radius:7px;padding:12px;min-width:0;overflow-wrap:anywhere;background:var(--bvl-paper)}
.gradio-container .bvl-support-cta-grid h3{margin:0 0 8px!important;font-size:1.05rem!important;color:var(--bvl-ink)!important}
@media(max-width:700px){.gradio-container .bvl-support-cta-grid{grid-template-columns:1fr}}
/* Native, keyboard-operable disclosure keeps the initial support view compact. */
.gradio-container #bvl-support-page .bvl-support-group{margin:9px 0!important;padding:0!important;border:1px solid var(--bvl-line)!important;border-inline-start:4px solid #557b9a!important;border-radius:8px;background:var(--bvl-paper);overflow:visible}
.gradio-container #bvl-support-page .bvl-support-group[data-support-tone="muted"]{border-inline-start-color:#858c96!important}
.gradio-container #bvl-support-page .bvl-support-group[data-support-tone="confirmed"]{border-color:#c89b4b!important}
.gradio-container #bvl-support-page .bvl-support-group>summary{display:grid!important;grid-template-columns:minmax(0,1fr) auto 20px;align-items:center;gap:12px;min-height:44px;padding:8px 13px!important;box-sizing:border-box;cursor:pointer;color:#f5e4c3!important;background:#182d4d!important;border-radius:7px;list-style:none;touch-action:manipulation}
.gradio-container #bvl-support-page .bvl-support-group>summary::-webkit-details-marker{display:none}
.gradio-container #bvl-support-page .bvl-support-group>summary:focus-visible{outline:3px solid #c9a55f;outline-offset:3px}
.gradio-container #bvl-support-page .bvl-support-group>summary:hover{background:#254268!important;box-shadow:inset 0 0 0 1px #b58a3f}
.gradio-container #bvl-support-page .bvl-support-group-title{color:#f9edda!important;font-size:1rem;font-weight:700;line-height:1.4;overflow-wrap:anywhere}
.gradio-container #bvl-support-page .bvl-support-group-count{color:#f6dba1!important;background:#213956!important;border:1px solid #8499ad;border-radius:100px;padding:3px 8px;font-size:.83rem;font-weight:650;white-space:nowrap}
.gradio-container #bvl-support-page .bvl-support-group-arrow{color:#f6dba1!important}
.gradio-container #bvl-support-page .bvl-support-group[open]>summary{border-bottom:1px solid var(--bvl-line)}
.gradio-container #bvl-support-page .bvl-support-group[open]>summary .bvl-support-group-arrow{transform:rotate(180deg)}
.gradio-container #bvl-support-page .bvl-support-group:not([open])>.bvl-support-grid{display:none!important}
.gradio-container #bvl-support-page .bvl-support-group[open]>.bvl-support-grid{padding:16px;background:var(--bvl-paper);border-inline:1px solid var(--bvl-line);border-radius:0 0 7px 7px}
.gradio-container #bvl-support-page .bvl-support-group-hint{margin:16px 0 8px!important;font-size:.92rem;color:var(--bvl-ink)!important}
@media(max-width:450px){.gradio-container #bvl-support-page .bvl-support-group>summary{gap:7px;padding:7px 9px!important}.gradio-container #bvl-support-page .bvl-support-group[open]>.bvl-support-grid{padding:8px}}
.gradio-container .bvl-support-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;align-items:start}
.gradio-container .bvl-support-grid>.bvl-support-provider{min-width:0;margin:0}
.gradio-container .bvl-support-brand{display:flex;align-items:center;justify-content:center;min-height:84px;margin:0 0 12px;border:1px solid #a98a4b;border-radius:6px;background:#122b43;color:#f2d18f!important;font-size:1.5rem;font-weight:800;letter-spacing:.08em;padding:15px;box-sizing:border-box}
.gradio-container .bvl-support-brand img{width:148px;max-width:80%;height:44px;object-fit:contain;display:block}.gradio-container .bvl-support-brand-text{letter-spacing:0;text-align:center;flex-direction:column;gap:6px;min-height:110px;background:#fff!important;border-color:#a98a4b!important;color:#171717!important}.gradio-container .bvl-support-illustration{display:block;flex:none;width:65px;max-width:100%;height:33px}.gradio-container .bvl-support-illustration-legend{font-size:.9rem;color:var(--bvl-ink)!important}.gradio-container .bvl-support-brand-text h3{color:#171717!important;font-size:1.08rem!important;font-weight:700;margin:0!important;overflow-wrap:anywhere;line-height:1.35}
.gradio-container .bvl-support-brand span{color:#f2d18f!important;font-weight:800}
.gradio-container .bvl-support-brand-logo{background:#fff!important}
@media(max-width:1150px){.gradio-container .bvl-support-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
.gradio-container .bvl-support-award{font-size:.88rem!important;margin:0 0 10px!important;color:var(--bvl-ink)!important}
@media(max-width:700px){.gradio-container .bvl-support-grid{grid-template-columns:1fr}}
.gradio-container .bvl-support-status-label{font-weight:650;color:var(--bvl-ink)!important;margin:0 0 10px!important}
.gradio-container .bvl-support-provider summary{cursor:pointer;min-height:44px;display:list-item;color:var(--bvl-ink)!important}
.gradio-container .bvl-support-provider summary:focus-visible{outline:2px solid var(--bvl-focus);outline-offset:3px}
.gradio-container .bvl-support-models{padding:0!important;list-style:none!important}
.gradio-container .bvl-support-models li{border-top:1px solid var(--bvl-line);padding:9px 0;margin:0;color:var(--bvl-ink)!important}
.gradio-container .bvl-support-models li p{margin:6px 0!important}

.gradio-container .bvl-support-status>div{display:grid;grid-template-columns:minmax(0,37%) minmax(0,1fr);padding:12px;border:1px solid var(--bvl-line);border-radius:6px;gap:12px;background:var(--bvl-paper)}
.gradio-container .bvl-support-status dt{font-weight:700;color:var(--bvl-ink);overflow-wrap:anywhere}
.gradio-container .bvl-support-status dd{margin:0!important;min-width:0;color:var(--bvl-ink);overflow-wrap:anywhere}
@media(max-width:700px){.gradio-container .bvl-support-overview,.gradio-container .bvl-support-status>div{grid-template-columns:1fr}}
"""

def shared_footer_js():
    return '() => {\n  if (document.documentElement.dataset.bvlFrameworkCreditObserver === \'1\') return [];\n  document.documentElement.dataset.bvlFrameworkCreditObserver = \'1\';\n  const html=document.documentElement;\n  const id=\'bvl-framework-credit\';\n  let pending=false;\n  const reconcile=()=>{\n    const source=document.querySelector(\'#bvl-shared-credit .bvl-credit-line\');\n    const panel=document.getElementById(\'bvl-public-page\');\n    const footer=document.querySelector(\'.gradio-container footer[aria-label="Gradio footer navigation"]\');\n    const native=footer && footer.querySelector(\'a.built-with[href*="gradio.app"]\') && footer.querySelector(\'button.settings\');\n    let target=document.getElementById(id);\n    const visible=panel && !panel.hidden && getComputedStyle(panel).display!==\'none\';\n    if (!source || !native || !visible) {\n      if(target)target.remove();\n      if(html.dataset.bvlFrameworkCredit===\'1\')delete html.dataset.bvlFrameworkCredit;\n      return;\n    }\n    if(target && target.parentElement!==footer){target.remove();target=null;}\n    if(!target){target=document.createElement(\'div\');target.id=id;footer.appendChild(target);}\n    const line=target.firstElementChild;\n    if(!line || line.outerHTML!==source.outerHTML) target.replaceChildren(source.cloneNode(true));\n    if(footer.lastElementChild!==target)footer.appendChild(target);\n    if(html.dataset.bvlFrameworkCredit!==\'1\')html.dataset.bvlFrameworkCredit=\'1\';\n  };\n  const schedule=()=>{if(pending)return;pending=true;requestAnimationFrame(()=>{pending=false;reconcile();});};\n  reconcile();\n  new MutationObserver(schedule).observe(document.body,{childList:true,subtree:true,attributes:true,characterData:true,attributeFilter:[\'hidden\',\'style\',\'class\']});\n  return [];\n}'

ACADEMIC_CSS += "\n" + '\n.gradio-container footer[aria-label="Gradio footer navigation"]:has(>#bvl-framework-credit){flex-wrap:wrap!important;row-gap:4px!important}\n.gradio-container footer[aria-label="Gradio footer navigation"]>#bvl-framework-credit{order:999!important;flex:0 0 100%!important;width:100%!important;max-width:100%!important;min-width:0!important;box-sizing:border-box!important;border-top:1px solid #be9b5f!important;background:#102337!important;padding:3px 8px!important;margin-top:4px!important;text-align:center!important}\n.gradio-container #bvl-framework-credit .bvl-credit-line{color:#dce5ee!important;font-size:12px!important;line-height:1.45!important;padding:0!important;font-weight:500!important}\n.gradio-container #bvl-framework-credit .bvl-credit-line a{color:#e8c881!important;text-decoration:none!important}\n.gradio-container #bvl-framework-credit .bvl-credit-line a:hover{text-decoration:underline!important}\nhtml[data-bvl-framework-credit="1"] .gradio-container #bvl-shared-credit{display:none!important}\n@media(max-width:640px){.gradio-container #bvl-framework-credit{padding:3px 5px!important}.gradio-container #bvl-framework-credit .bvl-credit-line{font-size:11px!important;overflow-wrap:anywhere}}\n'

def shared_banner_values(lang):
    t=lambda key: tr(key,lang)
    from html import escape
    badge={"en":"Early-stage research prototype","tr":"Erken aşama araştırma prototipi","ko":"초기 연구 프로토타입","fr":"Prototype de recherche préliminaire","zh":"早期研究原型"}.get(lang,"Early-stage research prototype")
    banner=evidence_network_html(lang,t('title'),t('intro'))
    marker='<span class="bvn-author">Çağdaş İNAL</span>'
    beta_label={"en":"BETA status","tr":"BETA durumu","ko":"BETA 상태","fr":"Statut BETA","zh":"BETA 状态"}.get(lang,"BETA status")
    beta_svg='<svg class="bvl-beta-svg" xmlns="http://www.w3.org/2000/svg" width="78" height="24" viewBox="0 0 78 24" role="img" aria-label="BETA status"><title>BETA status</title><path d="M5.5 0.5H76L77.5 2V18.5L72.5 23.5H2L0.5 22V5.5Z" fill="#0B162C" stroke="#A3884D" stroke-width="1"/><path d="M0.5 9V5.5L5.5 0.5H9.5M77.5 15V18.5L72.5 23.5H68.5" fill="none" stroke="#E0BF6E" stroke-width="1.25" stroke-linecap="square"/><path d="M6.5 9H11L13 11H15M8.5 15H11L13 13H15" fill="none" stroke="#A3884D" stroke-width="1" stroke-linecap="square"/><circle cx="6.5" cy="9" r="1" fill="#E0BF6E"/><circle cx="8.5" cy="15" r="0.9" fill="#A3884D"/><circle cx="17" cy="12" r="2.25" fill="#0B162C" stroke="#E0BF6E" stroke-width="1"/><circle cx="17" cy="12" r="0.85" fill="#E0BF6E"/><line x1="23.5" y1="6" x2="23.5" y2="18" stroke="#A3884D" stroke-opacity="0.55" stroke-width="1"/><text x="51" y="15.8" text-anchor="middle" fill="#E0BF6E" font-family="ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, \'Liberation Mono\', monospace" font-size="11.5" font-weight="700" letter-spacing="1.6">BETA</text></svg>'.replace("BETA status",escape(beta_label))
    banner=banner.replace(marker,marker+'<span class="bvl-badge-pair"><span class="bvl-prototype-badge">'+escape(badge)+'</span>'+beta_svg+'</span>',1)
    banner=banner.replace('<p class="bvn-disclaimer">',public_globe_motion_html(lang)+'<p class="bvn-disclaimer">',1)
    return consent_html(lang), banner+public_budget_html(lang), bvl_hero(lang)

# Reserve the existing footer credit row before its framework handoff. The
# app fallback remains available if a future framework omits its footer.
ACADEMIC_CSS += """
.gradio-container footer[aria-label="Gradio footer navigation"]{
  flex-wrap:wrap!important;row-gap:4px!important;min-height:58px;box-sizing:border-box
}
html:has(.gradio-container footer[aria-label="Gradio footer navigation"]) .gradio-container #bvl-shared-credit{
  display:none!important
}
@media(max-width:640px){
  .gradio-container footer[aria-label="Gradio footer navigation"]{min-height:80px}
}
"""

with gr.Blocks(title='Bibliographic Verification Lab',analytics_enabled=False) as app:
    project_masthead=gr.HTML(project_pages_html("en",part="header"),elem_classes=["bvl-shell"])
    project_member_state=gr.State(value=None)
    with gr.Column(elem_classes=["bvl-dataset-bridge"]):
        dataset_bridge_in=gr.Textbox(value="",elem_id="bvl-ds-bridge-in",show_label=False)
        dataset_bridge_trigger=gr.Button("Dataset storage",elem_id="bvl-ds-bridge-trigger")
        dataset_bridge_out=gr.Textbox(value="",show_label=False)
    session_state=gr.State(value=None,time_to_live=1800,delete_callback=session_delete)
    with gr.Row(elem_classes=["bvl-topline"]):
        with gr.Column(scale=3,min_width=0,elem_classes=["bvl-language-column"]):
            gr.HTML('<button type="button" id="bvl-lang-toggle" aria-label="Language / Dil / 언어 / Langue / 语言" aria-expanded="false" aria-controls="bvl-language-picker"><svg aria-hidden="true" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7"><circle cx="12" cy="12" r="9"/><ellipse cx="12" cy="12" rx="4" ry="9"/><path d="M3 12h18"/></svg><span>Language</span></button>',elem_classes=["bvl-lang-trigger"])
            language=gr.Radio(choices=[tuple(row) for row in LANGUAGES],value='en',label='Language / Dil / 언어 / Langue / 语言',interactive=True,elem_id='bvl-language-picker',elem_classes=['bvl-language'])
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
        # Real initial English content, not an empty container awaiting a load
        # callback. Language changes still use the same five-locale renderer.
        initial_consent, initial_banner, initial_hero = shared_banner_values("en")
        privacy_view=gr.HTML(initial_consent,elem_classes=["bvl-shell"])
        banner_view=gr.HTML(initial_banner,elem_classes=["bvl-shell"])
        hero_view=gr.HTML(initial_hero,elem_classes=["bvl-shell"])
        language.change(shared_banner_values,inputs=language,outputs=[privacy_view,banner_view,hero_view],queue=False,api_name=False)
        project_content=gr.HTML(project_pages_html("en",part="content"),elem_classes=["bvl-shell"],elem_id="bvl-project-content")
        with gr.Column(elem_id="bvl-lab-content"):
            @gr.render(inputs=[language,suite_state,own_state,models],triggers=[app.load,language.change])
            def interface(lang,last_suite,last_own,selection):
                saved_suite=suite_display(last_suite,lang)
                saved_own=own_display(last_own,lang)
                selection=selection if isinstance(selection,list) else list(MODELS)
                remote_count=len(hosted_selected(selection))
                permitted=bool(selection) and remote_count<=MAX_HOSTED_MODELS
                t=lambda key: tr(key,lang)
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
                        with gr.Accordion("Hugging Face "+ui_copy(lang)[0]+" · "+str(len(MODELS)),open=True,elem_classes=["lab-provider"]):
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
                        with gr.Accordion("Hugging Face "+ui_copy(lang)[1]+" · "+str(len(hf_choices))+" · "+ui_copy(lang)[2],open=False,elem_classes=["lab-provider"]):
                            gr.CheckboxGroup(choices=hf_choices,value=[],label=ui_copy(lang)[2],interactive=False)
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
                        gr.HTML('<button type="button" class="bvl-project-open bvl-archive-cta" data-project-page="results" aria-controls="bvl-results-page">'+ui_copy(lang)[3]+'</button>')
                        chart=gr.HTML(value=saved_suite[1],elem_classes=['bvl-chart'],key='suite-chart',preserved_by_key=[])
                        comparison=gr.Dataframe(value=saved_suite[2],headers=[t(k) for k in ['Model','Status','N','Correct','Accuracy','Macro F1','Missed conflicts','False conflict flags','Missed reviews','Invalid','Seconds']],interactive=False,elem_classes=["bvl-table"],key="suite-comparison",preserved_by_key=[])
                        table=gr.Dataframe(value=saved_suite[3],headers=[t(k) for k in ['Model']+HEADERS],interactive=False,elem_classes=["bvl-table"],key="suite-cases",preserved_by_key=[])
                        gr.Markdown('### '+t('matrix'),elem_classes=['bvl-section'])
                        matrix=gr.Dataframe(value=saved_suite[4],headers=[t(k) for k in ['Model','Reference','MATCH','REVIEW','CONFLICT','INVALID']],interactive=False,elem_classes=["bvl-table"],key="suite-matrix",preserved_by_key=[])
                        with gr.Row():
                            csv_file=gr.File(value=saved_suite[6],label=t('csv'),interactive=False,key='suite-csv',preserved_by_key=[])
                            json_file=gr.File(value=saved_suite[7],label=t('json'),interactive=False,key='suite-json',preserved_by_key=[])
                        metrics=gr.JSON(value=saved_suite[5],label=t('metrics'),elem_classes=['bvl-json'],key='suite-metrics',preserved_by_key=[])
                        gr.Markdown('### '+science_ui(lang)[0]+'\n\n'+science_ui(lang)[1],elem_classes=['bvl-section'])
                        audit=gr.Dataframe(value=saved_suite[8],headers=science_ui(lang)[2],interactive=False,elem_classes=["bvl-table"],key="suite-audit",preserved_by_key=[])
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
                        gr.Markdown('### '+science_ui(lang)[0]+'\n\n'+science_ui(lang)[1],elem_classes=['bvl-section'])
                        own_audit=gr.Dataframe(value=saved_own[2],headers=science_ui(lang)[2],interactive=False,elem_classes=["bvl-table"],key="own-audit",preserved_by_key=[])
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
        shared_credit=gr.HTML(credit_html("en"),elem_classes=["bvl-credit-shared"],elem_id="bvl-shared-credit")
    admin_outputs=[admin_page_state,records_panel,public_panel,records_data]
    logout_btn.click(admin_logout,inputs=[session_state,language],outputs=[session_state,account_message,*account_outputs,*admin_outputs],queue=True,concurrency_id="bvl-admin-view",concurrency_limit=1,api_name=False)
    for control in (records_btn,refresh_records):
        control.click(admin_view,inputs=[session_state,language],outputs=admin_outputs,queue=True,concurrency_id="bvl-admin-view",concurrency_limit=1,api_name=False)
    back_to_lab.click(admin_close,outputs=admin_outputs,queue=True,concurrency_id="bvl-admin-view",concurrency_limit=1,api_name=False)
    language.change(lambda lang:gr.update(value=ac(lang)["back"]),inputs=language,outputs=back_to_lab,queue=False,api_name=False)
    language.change(admin_locale,inputs=[session_state,language,admin_page_state],outputs=admin_outputs,queue=True,concurrency_id="bvl-admin-view",concurrency_limit=1,api_name=False)
    timer.tick(admin_guard,inputs=[session_state,admin_page_state],outputs=admin_outputs,queue=True,concurrency_id="bvl-admin-view",concurrency_limit=1,api_name=False)
    language.change(lambda state,lang,previous:project_member_refresh(state,lang,previous,True),inputs=[session_state,language,project_member_state],outputs=[project_masthead,project_content,project_member_state],queue=False,api_name=False)
    session_state.change(project_member_refresh,inputs=[session_state,language,project_member_state],outputs=[project_masthead,project_content,project_member_state],queue=False,api_name=False)
    timer.tick(project_member_refresh,inputs=[session_state,language,project_member_state],outputs=[project_masthead,project_content,project_member_state],queue=False,api_name=False)
    dataset_bridge_call=dataset_bridge_trigger.click(dataset_storage,inputs=[session_state,dataset_bridge_in],outputs=dataset_bridge_out,queue=False,api_name=False)
    dataset_bridge_call.then(fn=None,inputs=dataset_bridge_out,outputs=None,js=dataset_storage_result_js(),queue=False,api_name=False).then(lambda:("",""),outputs=[dataset_bridge_in,dataset_bridge_out],queue=False,api_name=False)
    session_state.change(lambda:("",""),outputs=[dataset_bridge_in,dataset_bridge_out],queue=False,api_name=False)
    app.load(fn=None,inputs=None,outputs=None,js=project_pages_js(),queue=False,api_name=False)
    app.load(fn=None,inputs=None,outputs=None,js=dataset_manager_js(),queue=False,api_name=False)
    language.change(credit_html,inputs=language,outputs=shared_credit,queue=False,api_name=False)
    app.load(fn=None,inputs=None,outputs=None,js=shared_footer_js(),queue=False,api_name=False)
app.queue(max_size=8).launch(ssr_mode=False,css=ACADEMIC_CSS+"\n"+Path(__file__).with_name("analytics_consent.css").read_text(encoding="utf-8"),head=consent_head()+discovery_head()+globe_head(),app_kwargs=discovery_app_kwargs())
