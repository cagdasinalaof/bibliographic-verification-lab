import csv
import json
import re
import tempfile
import time
from collections import Counter
from pathlib import Path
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
    first_remote=bool(set(hosted_selected(selected))-set(hosted_selected(previous)))
    permitted=bool(selected) and count<=MAX_HOSTED_MODELS
    return (selected,gr.update(visible=first_remote and permitted),gr.update(value="6" if remote else size,interactive=not remote),
            "","",False,notice,gr.update(visible=not remote,interactive=permitted),gr.update(visible=remote,interactive=permitted),notice)


from access_forms import access_form
def modal_text(lang,index):
    texts={
        "en":("Protected model access","Review access & run","Sign in and run comparison","Back to model selection","Request access","Access applications are not open yet. No personal data is collected."),
        "tr":("Korumalı model erişimi","Erişimi incele ve çalıştır","Giriş yap ve karşılaştır","Model seçimine dön","Erişim başvurusu","Erişim başvuruları henüz açık değil. Kişisel veri toplanmaz."),
        "ko":("보호된 모델 접근","접근 검토 및 실행","로그인 및 비교 실행","모델 선택으로 돌아가기","접근 신청","아직 신청을 받지 않습니다. 개인정보를 수집하지 않습니다."),
        "fr":("Accès protégé aux modèles","Vérifier l’accès et exécuter","Se connecter et comparer","Revenir à la sélection","Demander un accès","Les demandes ne sont pas encore ouvertes. Aucune donnée personnelle n'est collectée."),
        "zh":("受保护的模型访问","审核访问并运行","登录并运行比较","返回模型选择","申请访问","访问申请暂未开放。不收集个人数据。")}
    return texts.get(lang,texts["en"])[index]


def close_modal():
    return gr.update(visible=False),"","",False


def modal_prepare(size,selected,username,password,confirm,lang):
    return (*gateway_ui_prepare(size,selected,username,password,confirm,lang),gr.update(visible=False))


def t_batch(lang,count,local_count=3):
    copies={
        "en":("Selected local: {l} · Hosted: {n}. Estimated API calls: {c}. Daily cap: 60. Select at most 10 hosted models per run; smaller remaining quota may stop the batch."),
        "tr":("Seçili yerel: {l} · Uzak: {n}. Tahmini API çağrısı: {c}. Günlük sınır: 60. Koşu başına en fazla 10 uzak model; kalan kota yetersizse koşu durur."),
        "ko":("로컬: {l} · 호스팅: {n}. 예상 API 호출: {c}. 일일 한도: 60. 실행당 최대 10개 모델; 남은 할당량이 부족하면 중단됩니다."),
        "fr":("Locaux : {l} · Hébergés : {n}. Appels estimés : {c}. Limite quotidienne : 60. Maximum 10 modèles par exécution ; le quota restant peut interrompre le lot."),
        "zh":("本地：{l} · 托管：{n}。预计 API 调用：{c}。每日上限：60。每次最多 10 个托管模型；剩余额度不足则停止。")}
    return copies.get(lang,copies["en"]).format(l=local_count,n=count,c=count*6)


def group_buttons(group,choices,lang):
    names={"en":("Select all","Clear"),"tr":("Tümünü seç","Temizle"),"ko":("모두 선택","지우기"),"fr":("Tout sélectionner","Effacer"),"zh":("全选","清除")}
    a,b=names.get(lang,names["en"])
    with gr.Row():
        choose=gr.Button(a,size="sm",elem_classes=["bvl-action"])
        clear=gr.Button(b,size="sm",elem_classes=["bvl-action"])
    choose.click(lambda:choices,outputs=group,queue=False,api_name=False)
    clear.click(lambda:[],outputs=group,queue=False,api_name=False)


def run_suite(size,selected,lang,remote_bundle=None):
    # Only approved local/hosted IDs enter exports; never route a custom prompt to the gateway.
    selected=[m for m in MODELS+remote_choices() if m in (selected or [])]
    if not selected:
        raise gr.Error(tr('choose',lang))
    remote=hosted_selected(selected)
    if remote and str(size)!="6":
        raise gr.Error(tr('hosted_six_only',lang))
    run_folder=Path(tempfile.mkdtemp(prefix='catalogue_suite_'))
    all_rows=[]; completed_rows=[]; reports=[]; comparison=[]; matrices=[]
    for index,model_id in enumerate(selected,1):
        try:
            if model_id in MODELS:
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
                    report={"status":"failed","model":model_id,"source":"protected_gateway","error":"partial_response",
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
        yield (summary_text,chart_html(reports,lang),comparison,display_rows,display_matrices,reports,str(csv_path),str(json_path),pairs)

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

with gr.Blocks(title='Bibliographic Verification Lab',analytics_enabled=False) as app:
    gr.HTML('<div class="bvl-masthead"><span class="bvl-mark" aria-hidden="true">BVL</span><span class="bvl-wordmark">Bibliographic Verification Lab</span></div>')
    language=gr.Radio(choices=[tuple(row) for row in LANGUAGES],value='en',label='Language / Dil / 언어 / Langue / 语言',interactive=True,elem_classes=['bvl-language'])
    @gr.render(inputs=language)
    def interface(lang):
        t=lambda key: tr(key,lang)
        gr.HTML(evidence_network_html(lang,t('title'),t('intro')))
        gr.HTML(bvl_hero(lang))
        gr.HTML(consent_html(lang))
        with gr.Tabs(selected=0,elem_classes=["bvl-nav"]):
            with gr.Tab(t('comparison'),id=0,elem_classes=["bvl-panel"]):
                gr.Markdown(t('how'),elem_classes=['bvl-note'])
                models=gr.State(value=MODELS)
                nv_choices=[m for m in remote_choices() if m.startswith("NVIDIA NIM:")]
                cf_choices=[m for m in remote_choices() if m.startswith("Cloudflare Workers AI:")]
                hf_choices=[m.model for m in CATALOG if m.provider=="Hugging Face Inference Providers"]
                with gr.Accordion("Hugging Face local · "+str(len(MODELS)),open=True,elem_classes=["lab-provider"]):
                    local_models=gr.CheckboxGroup(choices=MODELS,value=MODELS,label=t('registry'),interactive=True)
                    group_buttons(local_models,MODELS,lang)
                with gr.Accordion("NVIDIA NIM · "+str(len(nv_choices)),open=False,elem_classes=["lab-provider"]):
                    nvidia_models=gr.CheckboxGroup(choices=nv_choices,value=[],label=t('registry'),interactive=True)
                    group_buttons(nvidia_models,nv_choices,lang)
                with gr.Accordion("Cloudflare Workers AI · "+str(len(cf_choices)),open=False,elem_classes=["lab-provider"]):
                    cf_models=gr.CheckboxGroup(choices=cf_choices,value=[],label=t('registry'),interactive=bool(cf_choices))
                    if cf_choices: group_buttons(cf_models,cf_choices,lang)
                with gr.Accordion("Hugging Face hosted API · "+str(len(hf_choices))+" · Not configured",open=False,elem_classes=["lab-provider"]):
                    gr.CheckboxGroup(choices=hf_choices,value=[],label="Not configured / Yapılandırılmadı",interactive=False)
                size=gr.Radio(choices=['6','12','24'],value='6',label=t('size'),interactive=True)
                gr.Markdown("### "+t("hosted_title")+"\n\n"+t("hosted_notice"))
                gr.Markdown(t("hosted_configured") if configured_url() else t("hosted_unconfigured"))
                with gr.Column(visible=False,elem_classes=["lab-modal-overlay"],elem_id="lab-access-overlay") as hosted_auth:
                    with gr.Column(elem_classes=["lab-modal-card"],elem_id="lab-access-dialog"):
                        gr.Markdown("## "+modal_text(lang,0))
                        gr.Markdown(t("hosted_notice"))
                        modal_budget=gr.Markdown(t_batch(lang,0),elem_classes=["lab-budget"])
                        username=gr.Textbox(label=t("hosted_user"),max_lines=1)
                        password=gr.Textbox(label=t("hosted_password"),type="password",max_lines=1)
                        credits=gr.Checkbox(label=t("hosted_confirm"),value=False)
                        modal_submit=gr.Button(modal_text(lang,2),variant="primary",elem_classes=["lab-run"])
                        with gr.Row():
                            modal_close=gr.Button(modal_text(lang,3),elem_id="lab-access-close")
                            form_label, form_notice, form_link = access_form(lang)
                            request_access=gr.Button(form_label, link=form_link, link_target="_blank", interactive=bool(form_link), elem_classes=["bvl-action"])
                        gr.Markdown(form_notice)
                remote_state=gr.State(value=None)
                batch_status=gr.Markdown(t_batch(lang,0),elem_classes=["lab-budget"])
                hosted_status=gr.Markdown("",elem_classes=["bvl-status"])
                button=gr.Button(t('run'),variant='primary',elem_classes=['lab-run'])
                open_access=gr.Button(modal_text(lang,1),variant='primary',visible=False,elem_classes=['lab-run'],elem_id="lab-open-access")
                summary=gr.Markdown(t('empty'),elem_classes=['bvl-status'])
                chart=gr.HTML(value='<p>'+t('chart_empty')+'</p>',elem_classes=['bvl-chart'])
                comparison=gr.Dataframe(headers=[t(k) for k in ['Model','Status','N','Correct','Accuracy','Macro F1','Missed conflicts','False conflict flags','Missed reviews','Invalid','Seconds']],interactive=False,elem_classes=["bvl-table"])
                table=gr.Dataframe(headers=[t(k) for k in ['Model']+HEADERS],interactive=False,elem_classes=["bvl-table"])
                gr.Markdown('### '+t('matrix'),elem_classes=['bvl-section'])
                matrix=gr.Dataframe(headers=[t(k) for k in ['Model','Reference','MATCH','REVIEW','CONFLICT','INVALID']],interactive=False,elem_classes=["bvl-table"])
                with gr.Row():
                    csv_file=gr.File(label=t('csv'),interactive=False)
                    json_file=gr.File(label=t('json'),interactive=False)
                metrics=gr.JSON(label=t('metrics'),elem_classes=['bvl-json'])
                gr.Markdown('### '+t('audit')+'\n\n'+t('audit_note'),elem_classes=['bvl-section'])
                audit=gr.Dataframe(headers=[t(k) for k in AUDIT_HEADERS],interactive=False,elem_classes=["bvl-table"])
                for selection in (local_models,nvidia_models,cf_models):
                    selection.change(gateway_ui_selection,inputs=[local_models,nvidia_models,cf_models,size,language,models],
                                     outputs=[models,hosted_auth,size,username,password,credits,batch_status,button,open_access,modal_budget],queue=False,api_name=False)
                open_access.click(lambda:gr.update(visible=True),outputs=hosted_auth,queue=False,api_name=False)
                modal_close.click(close_modal,outputs=[hosted_auth,username,password,credits],queue=False,api_name=False)
                button.click(run_suite,inputs=[size,models,language],outputs=[summary,chart,comparison,table,matrix,metrics,csv_file,json_file,audit],concurrency_limit=1,api_name=False)
                protected_submit=modal_submit.click(modal_prepare,inputs=[size,models,username,password,credits,language],
                    outputs=[remote_state,username,password,credits,hosted_status,hosted_auth],queue=False,api_name=False)
                # Queue the original GPU work separately; only sanitised remote rows enter State.
                protected_submit.then(run_suite,inputs=[size,models,language,remote_state],
                    outputs=[summary,chart,comparison,table,matrix,metrics,csv_file,json_file,audit],concurrency_limit=1,api_name=False)
            with gr.Tab(t('own'),id=3,elem_classes=["bvl-panel"]):
                gr.Markdown(t('own_note'),elem_classes=['bvl-note'])
                with gr.Row():
                    with gr.Column(elem_classes=["bvl-box"]):
                        gr.Markdown('### '+t('Candidate'))
                        at=gr.Textbox(value='Fictional Oak Atlas',label=t('book_title'),max_lines=1,interactive=True)
                        ay=gr.Textbox(value='2024',label=t('year'),max_lines=1,interactive=True)
                        ap=gr.Textbox(value='120',label=t('pages'),max_lines=1,interactive=True)
                    with gr.Column(elem_classes=["bvl-box"]):
                        gr.Markdown('### '+t('Evidence'))
                        bt=gr.Textbox(value='Fictional Oak Atlas',label=t('book_title'),max_lines=1,interactive=True)
                        by=gr.Textbox(value='2024',label=t('year'),max_lines=1,interactive=True)
                        bp=gr.Textbox(value='125',label=t('pages'),max_lines=1,interactive=True)
                own_models=gr.CheckboxGroup(choices=MODELS,value=MODELS,label=t('registry'),interactive=True)
                own_button=gr.Button(t('own_run'),variant='primary',elem_classes=['lab-run'])
                own_ref=gr.Markdown(t('empty'),elem_classes=['bvl-status'])
                own_results=gr.Dataframe(headers=[t(k) for k in ['Model','Prediction','Outcome','Seconds','Status']],interactive=False,elem_classes=["bvl-table"])
                gr.Markdown('### '+t('audit'),elem_classes=['bvl-section'])
                own_audit=gr.Dataframe(headers=[t(k) for k in AUDIT_HEADERS],interactive=False,elem_classes=["bvl-table"])
                own_button.click(run_custom,[at,ay,ap,bt,by,bp,own_models,language],[own_ref,own_results,own_audit],concurrency_limit=1,api_name=False)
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
                with gr.Tabs():
                    for provider in dict.fromkeys(row[0] for row in all_rows):
                        with gr.Tab(provider):
                            gr.Dataframe(value=[row for row in all_rows if row[0]==provider],headers=t('provider_headers').split('|'),interactive=False,elem_classes=["bvl-table"])
app.queue(max_size=8).launch(css=ACADEMIC_CSS+"\n"+Path(__file__).with_name("analytics_consent.css").read_text(encoding="utf-8"),head=consent_head())
