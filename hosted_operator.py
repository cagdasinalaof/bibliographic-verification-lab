"""Private fixed-synthetic hosted evaluation CLI. Never imported by public Gradio app."""
import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import time
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, HTTPRedirectHandler
from benchmark_core import CASES, RULE, DATASET_VERSION, HEADERS, LABELS, analyse, pairwise, AUDIT_HEADERS
from provider_catalog import REGISTRY, CATALOG, CF_RATES

MAX_CALLS=24
MAX_RESPONSE_BYTES=2_000_000
TIMEOUT=30
NIM="NVIDIA NIM"
HF="Hugging Face Inference Providers"
CF="Cloudflare Workers AI"
PROVIDERS={"nvidia":NIM,"hf":HF,"cloudflare":CF}
ENDPOINTS={NIM:"https://integrate.api.nvidia.com/v1",HF:"https://router.huggingface.co/v1"}

class ProviderError(Exception):
    def __init__(self, category, http_status=None):
        self.category=category
        self.http_status=http_status
        super().__init__(category)

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, hdrs, newurl):
        return None

def request_json(method, url, token=None, payload=None):
    """Bounded HTTPS-only fixed-provider transport; no raw exceptions, redirects or retries."""
    if not url.startswith(("https://integrate.api.nvidia.com/v1/","https://router.huggingface.co/v1/","https://api.cloudflare.com/client/v4/accounts/")):
        raise ProviderError("unapproved_endpoint")
    headers={"Accept":"application/json"}
    if token: headers["Authorization"]="Bearer "+token
    data=None
    if payload is not None:
        headers["Content-Type"]="application/json"
        data=json.dumps(payload).encode()
    try:
        with build_opener(NoRedirect()).open(Request(url,data=data,headers=headers,method=method),timeout=TIMEOUT) as response:
            b=response.read(MAX_RESPONSE_BYTES+1)
            if len(b)>MAX_RESPONSE_BYTES: raise ProviderError("oversize_response")
            decoded=json.loads(b)
    except HTTPError as e:
        status=e.code
        category={400:"unsupported_request",401:"authentication_failed",402:"payment_required",403:"access_denied",404:"model_unavailable",408:"timeout",429:"rate_or_quota_limit"}.get(status,"provider_unavailable" if status>=500 else "http_error")
        raise ProviderError(category,status) from None
    except (TimeoutError,socket.timeout):
        raise ProviderError("timeout") from None
    except (URLError,OSError):
        raise ProviderError("network_failure") from None
    except (UnicodeError,ValueError):
        raise ProviderError("invalid_json") from None
    if not isinstance(decoded,dict):
        raise ProviderError("invalid_json_shape")
    return decoded

def provider_config(provider,env):
    if provider==NIM:
        return ENDPOINTS[NIM],env.get("NVIDIA_API_KEY")
    if provider==HF:
        return ENDPOINTS[HF],env.get("HF_TOKEN")
    if provider==CF:
        account=env.get("CLOUDFLARE_ACCOUNT_ID","")
        if not re.fullmatch(r"[a-fA-F0-9]{32}",account):
            raise ProviderError("cloudflare_account_id_missing_or_invalid")
        return "https://api.cloudflare.com/client/v4/accounts/"+account+"/ai/v1",env.get("CLOUDFLARE_API_TOKEN")
    raise ProviderError("unknown_provider")

def discover(provider,transport=request_json,env=None):
    """Read-only discovery. Results are metadata, never auto-enabled as runnable."""
    env=os.environ if env is None else env
    base,token=provider_config(provider,env)
    if provider==CF:
        raise ProviderError("cloudflare_catalogue_is_static_in_this_release")
    payload=transport("GET",base+"/models",token,None)
    if not isinstance(payload.get("data"),list): raise ProviderError("missing_model_catalogue")
    results=[]
    for item in payload["data"]:
        if not isinstance(item,dict): continue
        model_id=item.get("id")
        if not isinstance(model_id,str) or len(model_id)>200: continue
        safe_item={"id":model_id,"registered":(provider+":"+model_id) in REGISTRY,
                   "note":"Review new IDs and capabilities before adding to allowlist."}
        if provider==HF:
            safe_item["providers"]=[{k:p[k] for k in ("provider","status","is_free","pricing") if k in p} for p in item.get("providers",[]) if isinstance(p,dict)]
        else:
            safe_item["model_type"]=item.get("model_type")
            safe_item["supported_endpoints"]=item.get("supported_endpoints")
        results.append(safe_item)
    return {"retrieved_utc":datetime.now(timezone.utc).isoformat(),"provider":provider,"models":results,
            "limitation":"Catalogue presence is not an access, cost or inference test."}

def parse_content(payload):
    try:
        ch=payload["choices"][0]
        message=ch["message"]
        content=message.get("content")
    except (KeyError,IndexError,TypeError,AttributeError):
        raise ProviderError("invalid_completion_shape") from None
    # Empty/no text can be a real model answer (e.g. reasoning exhausted token cap).
    if content is None: content=""
    if not isinstance(content,str):
        raise ProviderError("invalid_completion_content")
    model=payload.get("model")
    finish=ch.get("finish_reason")
    usage=payload.get("usage")
    # Keep only known integer token counts. Never store reasoning traces or request headers.
    counts={k:v for k,v in (usage.items() if isinstance(usage,dict) else ()) if k in {"prompt_tokens","completion_tokens","total_tokens"} and isinstance(v,int) and not isinstance(v,bool) and 0<=v<=10_000_000}
    details=usage.get("completion_tokens_details") if isinstance(usage,dict) else None
    if isinstance(details,dict) and type(details.get("reasoning_tokens")) is int and 0<=details["reasoning_tokens"]<=10_000_000:
        counts["reasoning_tokens"]=details["reasoning_tokens"]
    return content.strip(), model if isinstance(model,str) else None, finish if isinstance(finish,str) else None, counts

def spreadsheet_safe_cell(value):
    """CSV is opened by spreadsheets; quoting alone does not prevent formula execution.
    Preserve exact raw data in JSON, and leave the literal missing-field marker intact.
    """
    if isinstance(value,str) and value and value!="-":
        check=unicodedata.normalize("NFKC",value)
        check=check.lstrip("".join(ch for ch in check if ch.isspace() or unicodedata.category(ch)[0] in ("C","Z")))
        if value[0] in "\t\r\n" or check.startswith(("=","+","-","@")):
            return "'"+value
    return value


def sanitize_provider_fields(raw,actual,finish,tokens,expected_model):
    """Do not write provider-echoed credentials into rows or diagnostics."""
    known=tuple(sorted({t for t in tokens if isinstance(t,str) and t}, key=len, reverse=True))
    redacted=any(t in raw for t in known)
    for t in known: raw=raw.replace(t,"[redacted]")
    truncated=len(raw)>4096
    raw=raw[:4096]
    model_ids={m.model for m in CATALOG}
    if not isinstance(actual,str) or actual not in model_ids|{expected_model} or any(t in actual for t in known): actual=None
    if not isinstance(finish,str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}",finish) or any(t in finish for t in known):finish=None
    return raw,actual,finish,redacted,truncated


def fixed_prompt(case):
    _,_,a,b,_=case
    return RULE+"\nCandidate: "+a+"\nEvidence: "+b

def cf_estimate(models, cases,max_tokens):
    """Deliberately conservative planning estimate, not measured account usage."""
    estimated=0
    for model in models:
        if model.provider!=CF: continue
        rates=CF_RATES.get(model.model,{})
        if not {"input","output"} <= rates.keys(): raise ProviderError("unverified_free_quota_rate")
        # UTF-8 bytes + 1024 template allowance is a conservative planning proxy,
        # not a tokenizer or billing guarantee. Reserve full ceiling for every call.
        for c in cases:
            input_bound=len(fixed_prompt(c).encode("utf-8"))+1024
            estimated+=math.ceil((input_bound*rates["input"]+max_tokens*rates["output"])/1_000_000)
    return estimated

def choose_models(keys):
    if not keys or len(keys)!=len(set(keys)): raise ProviderError("select_distinct_registered_models")
    result=[]
    for key in keys:
        model=REGISTRY.get(key)
        if not model or model.provider not in PROVIDERS.values(): raise ProviderError("unknown_or_nonhosted_model")
        if model.paid_only or not model.runnable: raise ProviderError("model_not_enabled_in_this_release")
        result.append(model)
    return result

def run_benchmark(keys,size,max_tokens,*,execute=False,confirm_credits=False,cf_neurons_left=None,
                  transport=request_json,env=None,output_dir=None,clock=time.monotonic):
    env=os.environ if env is None else env
    if size not in (6,12,24): raise ProviderError("invalid_case_count")
    if max_tokens not in (12,64,128,256,512): raise ProviderError("invalid_output_limit")
    selected=choose_models(keys)
    cases=CASES[:size]
    calls=len(selected)*len(cases)
    if calls>MAX_CALLS: raise ProviderError("call_cap_exceeded")
    # No credentials required for dry run; no outbound traffic.
    estimate=cf_estimate(selected,cases,max_tokens)
    plan={"status":"dry_run","dataset":DATASET_VERSION,"models":keys,"cases":size,
          "call_cap":calls,"max_output_tokens_per_call":max_tokens,
          "cloudflare_planning_neurons":estimate,"temperature":0,
          "note":"One fixed synthetic case per request; no retries, no real-person data. Account usage and charges are not verified."}
    if not execute: return plan, [], []
    if not confirm_credits or env.get("BVL_HOSTED_ENABLED")!="1":
        raise ProviderError("private_operator_and_credit_confirmation_required")
    allowed={s.strip() for s in env.get("BVL_ALLOWED_MODELS","").split(",") if s.strip()}
    if not set(keys)<=allowed:
        raise ProviderError("model_not_operator_allowlisted")
    if estimate:
        if isinstance(cf_neurons_left,bool) or not isinstance(cf_neurons_left,int) or not 0<cf_neurons_left<=10000 or estimate>cf_neurons_left:
            raise ProviderError("cloudflare_reported_free_quota_insufficient")
    configs={}
    for model in selected:
        base,token=provider_config(model.provider,env)
        if not token: raise ProviderError("provider_credential_missing")
        configs[model.key]=(base,token)
    # Output directory must be created up front: no paid calls when logging can't be secured.
    if output_dir is None: raise ProviderError("private_output_directory_required")
    folder=Path(output_dir)
    try: folder.mkdir(parents=True,exist_ok=False,mode=0o700)
    except OSError: raise ProviderError("output_directory_unavailable") from None
    rows=[]; completed_rows=[]; reports=[]; audit=[]
    plan["status"]="running"
    def checkpoint():
        # CSV/JSON checkpoints after every attempted case; keep API failures separate.
        with (folder/"cases.csv").open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f);w.writerow(["Model"]+HEADERS);w.writerows([spreadsheet_safe_cell(v) for v in row] for row in rows)
        manifest={**plan,"dataset":DATASET_VERSION,"retrieved_utc":datetime.now(timezone.utc).isoformat(),
                  "rule_sha256":hashlib.sha256(RULE.encode()).hexdigest(),"reports":reports,
                  "request_audit":audit,"row_headers":["Model"]+HEADERS,"rows":rows,
                  "csv_spreadsheet_escape":"Formula-like string cells in CSV are apostrophe-prefixed; canonical response rows are in JSON, with credential redaction or truncation flagged separately.",
                  "pairwise_headers":AUDIT_HEADERS,"pairwise":pairwise(completed_rows),
                  "limitations":"Illustrative public synthetic cases. Hosted decoding/output limits, provider versions and access may differ; not generalisable rankings. Failed requests are not model predictions and incomplete runs have no score."}
        (folder/"metrics.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    checkpoint()
    for model in selected:
        base,token=configs[model.key]
        model_rows=[]; start=clock()
        failed=False
        for case in cases:
            ident,category,a,b,gold=case
            payload={"model":model.model,"messages":[{"role":"user","content":fixed_prompt(case)}],
                     "temperature":0,"max_tokens":max_tokens,"stream":False}
            if model.provider==CF: payload["options"]={"rejectIfBusy":True}
            entry={"model":model.key,"case_id":ident,"request_index":len(audit)+1}
            begin=clock()
            try:
                raw,actual,finish,counts=parse_content(transport("POST",base+"/chat/completions",token,payload))
                raw,actual,finish,raw_redacted,raw_truncated=sanitize_provider_fields(raw,actual,finish,[t for _,t in configs.values()],model.model)
                norm=raw.strip().upper(); label=norm if re.fullmatch(r"MATCH|REVIEW|CONFLICT",norm) else "INVALID"
                row=[model.key,ident,category,a,b,gold,label,raw,"Correct" if label==gold else "Incorrect"]
                rows.append(row);model_rows.append(row)
                entry.update(status="response",actual_model=actual,finish_reason=finish,usage=counts,raw_redacted=raw_redacted,raw_truncated=raw_truncated)
            except ProviderError as error:
                failed=True
                entry.update(status="api_failure",error=error.category,http_status=error.http_status)
            except Exception:
                failed=True
                entry.update(status="api_failure",error="unexpected_transport_failure")
            entry["seconds"]=round(clock()-begin,3)
            audit.append(entry)
            checkpoint()
            if failed:
                # Stop that run on first transport failure; no retry or substitution.
                break
        if failed or len(model_rows)!=size:
            reports.append({"status":"incomplete","model":model.key,"expected":size,"received":len(model_rows),
                            "score":None,"reason":"request_failure; see audit"})
        else:
            reports.append(analyse(model.key,model_rows,clock()-start))
            completed_rows.extend(model_rows)
        checkpoint()
    plan["status"]="complete" if all(r["status"]=="complete" for r in reports) else "partial"
    checkpoint()
    return plan,rows,reports

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("catalogue")
    d=sub.add_parser("discover");d.add_argument("provider",choices=("nvidia","hf"))
    p=sub.add_parser("run")
    p.add_argument("--model",action="append",required=True,help='Exact key from catalogue; repeat for comparison.')
    p.add_argument("--cases",type=int,choices=(6,12,24),default=6)
    p.add_argument("--max-tokens",type=int,choices=(12,64,128,256,512),default=12)
    p.add_argument("--output-dir")
    p.add_argument("--execute",action="store_true")
    p.add_argument("--confirm-credits",action="store_true",help="Operator attests applicable terms, balance, plan and limits are checked; does not prove free access.")
    p.add_argument("--cf-neurons-left",type=int,help="Manually checked remaining free neuron allocation; never exceeds 10,000.")
    a=parser.parse_args()
    try:
        if a.command=="catalogue":
            print(json.dumps([{**m.__dict__,"key":m.key} for m in CATALOG],indent=2)); return
        if a.command=="discover":
            print(json.dumps(discover(PROVIDERS[a.provider]),indent=2));return
        plan,rows,reports=run_benchmark(a.model,a.cases,a.max_tokens,execute=a.execute,confirm_credits=a.confirm_credits,
                      cf_neurons_left=a.cf_neurons_left,output_dir=a.output_dir)
        print(json.dumps({"plan":plan,"reports":reports},indent=2))
    except ProviderError as e:
        print("Stopped: "+e.category, file=sys.stderr);sys.exit(2)
if __name__=="__main__": main()
