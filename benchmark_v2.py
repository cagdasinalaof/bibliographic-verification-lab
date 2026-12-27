"""BVL scientific benchmark v2 — offline, explicit and separate from archived v1.0."""
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter
from itertools import combinations
from math import isfinite
import json
import random
import re
import unicodedata
from benchmark_core import LABELS, reference as reference_v1

COMPARATOR_V1 = "public-synthetic-v1.0"
COMPARATOR_V2 = "bvl-comparator-nfc-v2.0"
RESPONSE_SCHEMA = "bvl-response-json-v2.0"
METRICS_VERSION = "bvl-metrics-v2.0"
VALID_LABELS = tuple(LABELS)
CASE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,49}")
V2_RULE = (
    "Compare fictional library catalogue metadata only. Each record has title, year and pages. "
    "A missing value is null. Titles use Unicode NFC, trim/collapse whitespace, Unicode casefold, then NFC; "
    "do not change punctuation, spelling or word order. Numeric fields compare as integers. "
    "Any nonmissing mismatch takes precedence: CONFLICT; otherwise missing means REVIEW; otherwise MATCH. "
    'Return one strict JSON object with exactly "case_id", "label" and "confidence" (a number 0–1). '
    "Do not infer missing values. Confidence is your stated certainty, not authority."
)

def _id(value):
    if not isinstance(value, str) or not CASE_ID.fullmatch(value):
        raise ValueError("invalid_case_id")
    return value

def _title_v2(value):
    if value is None:
        return None
    if not isinstance(value, str) or not 0 < len(value) <= 200:
        raise ValueError("invalid_title")
    value = unicodedata.normalize("NFC", value)
    # Explicitly retain punctuation and spelling, including meaningful Unicode characters.
    value = unicodedata.normalize("NFC", " ".join(value.split()).casefold())
    if not value:
        raise ValueError("empty_title_use_null")
    # UI should display bidi format controls visibly; comparator does not erase them.
    return value

def _integer_v2(value):
    if value is None:
        return None
    if type(value) is int and 1 <= value <= 999_999_999_999:
        return value
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,12}", value) and int(value) >= 1:
        return int(value)
    raise ValueError("invalid_positive_integer")

def normalize_record_v2(record):
    if not isinstance(record, dict) or set(record) != {"title", "year", "pages"}:
        raise ValueError("invalid_record_fields")
    return (_title_v2(record["title"]), _integer_v2(record["year"]), _integer_v2(record["pages"]))

def reference_versioned(candidate, evidence, *, comparator_version):
    """No implicit title-rule upgrade; caller must choose an exact policy."""
    if comparator_version == COMPARATOR_V1:
        if not isinstance(candidate, str) or not isinstance(evidence, str):
            raise ValueError("v1_requires_legacy_record_strings")
        return reference_v1(candidate, evidence)
    if comparator_version != COMPARATOR_V2:
        raise ValueError("unknown_comparator_version")
    if not isinstance(candidate, dict) or not isinstance(evidence, dict):
        raise ValueError("v2_requires_structured_records")
    a, b = normalize_record_v2(candidate), normalize_record_v2(evidence)
    if any(x is not None and y is not None and x != y for x, y in zip(a,b)):
        return "CONFLICT"
    return "REVIEW" if None in a+b else "MATCH"

def compile_v2_cases(cases):
    """Generate a separate comparator key from unique structured synthetic records.
    The output is for scoring; it must not appear in the model request.
    """
    if not isinstance(cases,list):
        raise ValueError("invalid_cases")
    expected={}
    for case in cases:
        if not isinstance(case,dict) or set(case)!={"case_id","candidate","evidence"}:
            raise ValueError("invalid_case_fields")
        cid=_id(case["case_id"])
        if cid in expected:
            raise ValueError("duplicate_case_id")
        expected[cid]=reference_versioned(case["candidate"],case["evidence"],comparator_version=COMPARATOR_V2)
    return expected

def _reject_duplicate_keys(pairs):
    result={}
    for name,value in pairs:
        if name in result:
            raise ValueError("duplicate_json_field")
        result[name]=value
    return result

def _reject_json_constant(_value):
    raise ValueError("nonfinite_confidence")

@dataclass(frozen=True)
class Prediction:
    model: str
    case_id: str
    gold: str
    label: str | None
    confidence: float | None
    status: str  # valid or invalid; missing responses are computed separately

    def __post_init__(self):
        if not isinstance(self.model,str) or not self.model or len(self.model)>250:
            raise ValueError("invalid_model")
        _id(self.case_id)
        if self.gold not in VALID_LABELS:
            raise ValueError("invalid_gold")
        if self.status == "valid":
            if self.label not in VALID_LABELS:
                raise ValueError("invalid_label")
            if self.confidence is not None and (
                type(self.confidence) not in (int,float) or not isfinite(self.confidence) or not 0 <= self.confidence <= 1
            ):
                raise ValueError("invalid_confidence")
        elif self.status != "invalid" or self.label is not None or self.confidence is not None:
            raise ValueError("invalid_status")

def parse_prediction_json(raw, *, model, case_id, gold):
    """Never salvage malformed prose, guess a label, or accept a wrong case ID."""
    invalid=Prediction(model,case_id,gold,None,None,"invalid")
    if not isinstance(raw,str) or len(raw)>4096:
        return invalid
    try:
        value=json.loads(raw,object_pairs_hook=_reject_duplicate_keys,parse_constant=_reject_json_constant)
        if not isinstance(value,dict) or set(value)!={"case_id","label","confidence"}:
            return invalid
        if value["case_id"] != case_id or value["label"] not in VALID_LABELS:
            return invalid
        confidence=value["confidence"]
        if type(confidence) not in (int,float) or not isfinite(confidence) or not 0 <= confidence <= 1:
            return invalid
        return Prediction(model,case_id,gold,value["label"],float(confidence),"valid")
    except (ValueError,TypeError,OverflowError,RecursionError):
        return invalid

def from_legacy_rows(rows):
    """Explicit adapter for legacy nine-column fresh rows; confidence is unavailable.
    Do not rewrite archived metrics or describe this as a v2 model-protocol run.
    """
    out=[]
    case_records={}
    for row in rows:
        if not isinstance(row,(tuple,list)) or len(row)!=9:
            raise ValueError("invalid_legacy_row")
        model,cid,category,candidate,evidence,gold,label,_raw,outcome=row
        if cid in case_records and case_records[cid] != (category,candidate,evidence):
            raise ValueError("inconsistent_case_records")
        case_records[cid]=(category,candidate,evidence)
        if reference_versioned(candidate,evidence,comparator_version=COMPARATOR_V1)!=gold:
            raise ValueError("legacy_gold_comparator_mismatch")
        if label not in VALID_LABELS and label!="INVALID":
            raise ValueError("invalid_legacy_label")
        if outcome != ("Correct" if label==gold else "Incorrect"):
            raise ValueError("inconsistent_legacy_outcome")
        out.append(Prediction(model,cid,gold,label if label in VALID_LABELS else None,None,
                              "valid" if label in VALID_LABELS else "invalid"))
    _validate(out)
    return out

def _validate(predictions, expected_gold=None):
    """Reject duplicates and inconsistent gold across models; fail closed on unknown cases."""
    if expected_gold is not None and not isinstance(expected_gold,dict):
        raise ValueError("invalid_expected_gold")
    gold=dict(expected_gold or {})
    for cid,label in gold.items():
        _id(cid)
        if label not in VALID_LABELS:
            raise ValueError("invalid_gold")
    by_model={}
    for result in predictions:
        if not isinstance(result,Prediction):
            raise ValueError("invalid_prediction")
        if expected_gold is not None and result.case_id not in gold:
            raise ValueError("unexpected_case")
        if result.case_id in gold and gold[result.case_id]!=result.gold:
            raise ValueError("inconsistent_case_gold")
        gold[result.case_id]=result.gold
        bucket=by_model.setdefault(result.model,{})
        if result.case_id in bucket:
            raise ValueError("duplicate_model_case")
        bucket[result.case_id]=result
    return by_model,gold

def _ratio(n,d):
    return n/d if d else None

def _distribution(values, keys):
    counts=Counter(values)
    return {k:counts[k] for k in keys}

def _kappa(pairs):
    n=len(pairs)
    if not n:
        return None
    observed=sum(a.label==b.label for a,b in pairs)/n
    da=Counter(a.label for a,b in pairs)
    db=Counter(b.label for a,b in pairs)
    expected=sum(da[x]*db[x] for x in VALID_LABELS)/(n*n)
    return (observed-expected)/(1-expected) if expected<1 else None

def baseline_report(expected_gold, *, seed=20270101):
    _validate([],expected_gold)
    keys=sorted(expected_gold)
    n=len(keys)
    truth=_distribution(expected_gold.values(),VALID_LABELS)
    constants={label:{"correct":truth[label],"accuracy":_ratio(truth[label],n),
                      "distribution":{k:n if k==label else 0 for k in VALID_LABELS}} for label in VALID_LABELS}
    r=random.Random(seed)
    draws={key:r.choice(VALID_LABELS) for key in keys}
    hit=sum(draws[k]==expected_gold[k] for k in keys)
    return {"n":n,"gold_distribution":truth,"constant":constants,
            "uniform_random":{"seed":seed,"algorithm":"python.random.Random.choice:sorted-case-ids",
                              "correct":hit,"accuracy":_ratio(hit,n),"expected_accuracy":1/3 if n else None,
                              "distribution":_distribution(draws.values(),VALID_LABELS),
                              "prediction_by_case":draws}}

def analyse_v2(model, predictions, *, expected_gold):
    by_model,gold=_validate(predictions,expected_gold)
    if any(k!=model for k in by_model):
        raise ValueError("mixed_models_in_analysis")
    rows=by_model.get(model,{})
    valid=[r for r in rows.values() if r.status=="valid"]
    n=len(gold); invalid=len(rows)-len(valid); missing=n-len(rows)
    correct=sum(r.label==r.gold for r in valid)
    incorrect=len(valid)-correct
    distribution=_distribution((r.label for r in valid),VALID_LABELS)
    per_label={}
    for label in VALID_LABELS:
        expected=sum(g==label for g in gold.values())
        attempted=[r for r in rows.values() if r.gold==label]
        valids=[r for r in attempted if r.status=="valid"]
        hits=sum(r.label==label for r in valids)
        per_label[label]={"expected":expected,"attempted":len(attempted),"valid":len(valids),
                         "invalid":len(attempted)-len(valids),"missing":expected-len(attempted),
                         "correct":hits,"recall":_ratio(hits,expected),
                         "valid_only_recall":_ratio(hits,len(valids)),"coverage":_ratio(len(valids),expected)}
    cm={g:{p:sum(r.gold==g and r.label==p for r in valid) for p in VALID_LABELS} for g in VALID_LABELS}
    confidence_rows=[r for r in valid if r.confidence is not None]
    calibration={"n":len(confidence_rows),"mean_stated_confidence":_ratio(sum(r.confidence for r in confidence_rows),len(confidence_rows)),
                 "brier_correctness":_ratio(sum((r.confidence-float(r.label==r.gold))**2 for r in confidence_rows),len(confidence_rows))}
    return {"metrics_version":METRICS_VERSION,"model":model,"expected":n,"attempted":len(rows),
            "valid":len(valid),"invalid":invalid,"missing":missing,
            "correct":correct,"incorrect_valid":incorrect,"coverage":_ratio(len(valid),n),
            "accuracy_all_expected":_ratio(correct,n),"accuracy_valid_only":_ratio(correct,len(valid)),
            "label_distribution_valid":distribution,"degenerate_constant_predictor":len(valid)>1 and sum(x>0 for x in distribution.values())==1,
            "per_label":per_label,"confusion_matrix_valid":cm,"confidence":calibration,
            "baseline":baseline_report(gold)}

def pairwise_v2(predictions, *, expected_gold=None):
    by_model,gold=_validate(predictions,expected_gold)
    reports=[]
    for name_a,name_b in combinations(sorted(by_model),2):
        a,b=by_model[name_a],by_model[name_b]
        ids=sorted(set(a)&set(b))
        all_pairs=[(a[k],b[k]) for k in ids]
        valid=[(x,y) for x,y in all_pairs if x.status==y.status=="valid"]
        valid_agree=[(x,y) for x,y in valid if x.label==y.label]
        both_wrong=[(x,y) for x,y in valid if x.label!=x.gold and y.label!=y.gold]
        same_wrong=sum(x.label==y.label for x,y in both_wrong)
        both_correct=sum(x.label==x.gold and y.label==y.gold for x,y in valid)
        a_only=sum(x.label==x.gold and y.label!=y.gold for x,y in valid)
        b_only=sum(x.label!=x.gold and y.label==y.gold for x,y in valid)
        const_a=len(valid)>1 and len({x.label for x,y in valid})==1
        const_b=len(valid)>1 and len({y.label for x,y in valid})==1
        # Chance expectation under independent shuffled labels, conditional on
        # valid, common, both-wrong rows within each gold class (preserves class mix).
        shuffled_same=sum(
            sum(Counter(x.label for x,y in both_wrong if x.gold==g)[k]
                *Counter(y.label for x,y in both_wrong if x.gold==g)[k] for k in VALID_LABELS)
            / sum(x.gold==g for x,y in both_wrong)
            for g in VALID_LABELS if any(x.gold==g for x,y in both_wrong)
        )
        reports.append({"metrics_version":METRICS_VERSION,"model_a":name_a,"model_b":name_b,
          "expected_common":len(gold),"common":len(ids),"valid_common":len(valid),
          "both_invalid":sum(x.status==y.status=="invalid" for x,y in all_pairs),
          "one_invalid":sum(x.status!=y.status for x,y in all_pairs),
          "both_valid_agree":len(valid_agree),"both_valid_disagree":len(valid)-len(valid_agree),
          "both_correct":both_correct,"both_wrong_valid":len(both_wrong),"both_wrong_same_label":same_wrong,
          "a_only_correct":a_only,"b_only_correct":b_only,
          "agreement_given_both_valid":_ratio(len(valid_agree),len(valid)),
          "joint_error_given_valid_agreement":_ratio(same_wrong,len(valid_agree)),
          "same_wrong_label_given_both_wrong":_ratio(same_wrong,len(both_wrong)),
          "shuffled_same_wrong_expected_count":shuffled_same,
          "shuffled_same_wrong_expected_rate":_ratio(shuffled_same,len(both_wrong)),
          "cohens_kappa_both_valid":_kappa(valid),"constant_predictor_a_on_common":const_a,
          "constant_predictor_b_on_common":const_b,
          "interpretation":"descriptive_only; constant predictors cannot support shared-reasoning claims"})
    return reports

# Supplementary metrics for NEW runs using the unchanged legacy single-label protocol.
FRESH_LEGACY_SCHEMA="bvl-fresh-legacy-supplement-v2.0"
LEGACY_RESPONSE_SCHEMA="bvl-single-label-v1.0"
V2_PAIR_KEYS=("model_a","model_b","common","valid_common","both_valid_agree","both_invalid",
              "one_invalid","both_wrong_same_label","joint_error_given_valid_agreement","cohens_kappa_both_valid")

def validate_fresh_legacy_rows(rows, model, expected_cases, *, complete):
    expected={case[0]:tuple(case) for case in expected_cases}
    if len(expected)!=len(expected_cases):
        raise ValueError("duplicate_expected_case")
    predictions=from_legacy_rows(rows)
    ids=set()
    for row,p in zip(rows,predictions):
        if p.model!=model or p.case_id not in expected or tuple(row[1:6])!=expected[p.case_id]:
            raise ValueError("unexpected_legacy_record")
        ids.add(p.case_id)
    if complete and ids!=set(expected):
        raise ValueError("incomplete_legacy_run")
    return predictions

def fresh_legacy_diagnostics(completed_rows,reports,expected_cases):
    expected_cases=list(expected_cases)
    gold={case[0]:case[-1] for case in expected_cases}
    if len(gold)!=len(expected_cases):
        raise ValueError("duplicate_expected_case")
    names=[r["model"] for r in reports]
    if len(names)!=len(set(names)):
        raise ValueError("duplicate_model_report")
    completed={r["model"] for r in reports if r["status"]=="complete"}
    if any(row[0] not in completed for row in completed_rows):
        raise ValueError("unscored_rows_in_complete_metrics")
    parsed=[]
    for model in sorted(completed):
        rows=[row for row in completed_rows if row[0]==model]
        parsed.extend(validate_fresh_legacy_rows(rows,model,expected_cases,complete=True))
    by_model=[analyse_v2(model,[p for p in parsed if p.model==model],expected_gold=gold) for model in sorted(completed)]
    return {"schema":FRESH_LEGACY_SCHEMA,"metrics_version":METRICS_VERSION,
            "comparator_version":COMPARATOR_V1,"response_schema":LEGACY_RESPONSE_SCHEMA,
            "confidence_status":"not_collected_single_label_protocol",
            "scope":"new_run_complete_models_only; partial_and_failed_models_unscored",
            "historical_archive_unchanged":True,
            "models":by_model,"pairwise":pairwise_v2(parsed,expected_gold=gold),
            "excluded_unscored_models":[r["model"] for r in reports if r["status"]!="complete"],
            "baseline":baseline_report(gold),
            "interpretation":"descriptive synthetic evidence only; agreement does not establish correctness or shared reasoning; constant predictors are flagged"}

def v2_pair_table(science):
    if not science:
        return []
    return [[row[k] for k in V2_PAIR_KEYS] for row in science["pairwise"]]

# Headings deliberately explicit in each of the five public locales.
_SCIENCE_UI={
 "en":("New-run diagnostics · V2", "Only valid labels count as agreement. Invalid and failed outputs are separate; fixed legacy single-label runs do not measure confidence. Rates are 0–1; null means undefined. Full diagnostics, class distributions, constant/random baselines and degenerate flags are in JSON.",
        ["Model A","Model B","Shared IDs","Both valid","Valid agreement","Both invalid","One invalid","Same wrong label","Joint error / valid agreement","Kappa (both valid)"]),
 "tr":("Yeni test ölçümleri · V2", "Yalnızca geçerli etiketler uzlaşı sayılır. Geçersiz ve başarısız çıktılar ayrıdır; eski tek etiketli testlerde güven ölçülmez. Oranlar 0–1; null tanımsızdır. Tam ölçümler, sınıf dağılımı, sabit/rastgele temeller ve tek etiket uyarıları JSON içindedir.",
        ["Model A","Model B","Ortak kimlik","İkisi geçerli","Geçerli uzlaşı","İkisi geçersiz","Biri geçersiz","Aynı yanlış etiket","Ortak hata / geçerli uzlaşı","Kappa (ikisi geçerli)"]),
 "ko":("새 실행 진단 · V2", "유효한 라벨만 일치로 집계합니다. 무효 출력과 실패는 분리되며, 기존 단일 라벨 검사에서는 신뢰도를 측정하지 않습니다. 비율은 0–1이며 null은 미정의입니다. 전체 진단, 라벨 분포, 상수/무작위 기준선 및 단일 라벨 경고는 JSON에 포함됩니다.",
        ["모델 A","모델 B","공통 ID","둘 다 유효","유효 일치","둘 다 무효","하나 무효","같은 오답 라벨","공동 오류 / 유효 일치","카파 (둘 다 유효)"]),
 "fr":("Diagnostics des nouveaux essais · V2", "Seules les étiquettes valides comptent comme accord. Sorties invalides et échecs sont distincts ; le protocole historique à une seule étiquette ne mesure pas la confiance. Taux de 0 à 1 ; null indique une valeur indéfinie. Diagnostics complets, distributions, références constantes/aléatoires et alertes de dégénérescence figurent dans le JSON.",
        ["Modèle A","Modèle B","ID communs","Deux valides","Accord valide","Deux invalides","Un invalide","Même erreur","Erreur conjointe / accord valide","Kappa (deux valides)"]),
 "zh":("新运行诊断 · V2", "仅有效标签计为一致。无效输出与失败分开；旧版单标签测试不测量置信度。比率为 0–1；null 表示未定义。完整诊断、标签分布、恒定/随机基线及单一标签警告见 JSON。",
        ["模型 A","模型 B","共同 ID","均有效","有效一致","均无效","一个无效","相同错误标签","共同错误 / 有效一致","Kappa（均有效）"])
}
def science_ui(lang):
    title,note,headers=_SCIENCE_UI.get(lang,_SCIENCE_UI["en"])
    return title,note,list(headers)
