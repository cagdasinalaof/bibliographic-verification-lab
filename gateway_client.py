"""Strict client for an operator-authenticated, fixed-case HTTPS evaluation gateway."""
import base64
import json
import math
import os
import re
import socket
from urllib.parse import urlsplit
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener, HTTPRedirectHandler
from benchmark_core import MODELS, CASES, DATASET_VERSION, LABELS
from provider_catalog import CATALOG, REGISTRY

MAX_CASES = 6
MAX_TOKENS = 12
MAX_RESPONSE = 500_000
TIMEOUT = 180
# Deliberately locked until the independently verified release URL is inserted.
APPROVED_GATEWAY_URL = "https://bibliographic-verification-operator.cagdasinal.workers.dev/v1/compare"
PROVIDER = {"NVIDIA NIM": "nvidia", "Cloudflare Workers AI": "cloudflare"}

class GatewayError(Exception):
    pass

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, hdrs, newurl):
        return None

def configured_url(env=None, approved=None):
    env = os.environ if env is None else env
    approved = APPROVED_GATEWAY_URL if approved is None else approved
    raw = env.get("LAB_GATEWAY_URL","").strip()
    if not raw or not approved or raw != approved:
        return None
    p = urlsplit(raw)
    if p.scheme != "https" or p.username or p.password or p.port or p.query or p.fragment or p.path != "/v1/compare":
        return None
    if not p.hostname or not re.fullmatch(r"[a-z0-9-]+(?:\.[a-z0-9-]+)+",p.hostname):
        return None
    if p.netloc != p.hostname:
        return None
    return raw

def remote_choices(env=None):
    env = os.environ if env is None else env
    nvidia = [m.key for m in CATALOG if m.provider == "NVIDIA NIM" and m.runnable]
    allowed_string = env.get("LAB_GATEWAY_ALLOWED_MODELS","").strip()
    # Explicit configuration can restrict the 15 approved NVIDIA candidates.
    allowed = {k.strip() for k in allowed_string.split(",") if k.strip()} if allowed_string else set(nvidia)
    result = [k for k in nvidia if k in allowed]
    if env.get("LAB_GATEWAY_CLOUDFLARE_ENABLED") == "1" and allowed_string:
        # CF is opt-in with explicit exact-model list, and paid/invalid models never pass.
        result.extend(m.key for m in CATALOG if m.provider=="Cloudflare Workers AI" and m.runnable and not m.paid_only and m.key in allowed)
    return result

def hosted_selected(selected):
    return [m for m in (selected or []) if isinstance(m,str) and m not in MODELS]

def _http_transport(url,payload,auth):
    try:
        request=Request(url,data=json.dumps(payload,separators=(",",":")).encode("utf-8"),
                        headers={"Authorization":auth,"Content-Type":"application/json",
                                 "Accept":"application/json","Cache-Control":"no-store",
                                 "User-Agent":"BibliographicVerificationLab/1.0 (+https://huggingface.co/spaces/cagdasinal/bibliographic-verification-demo)"},
                        method="POST")
        with build_opener(NoRedirect()).open(request,timeout=TIMEOUT) as response:
            raw=response.read(MAX_RESPONSE+1)
            if len(raw)>MAX_RESPONSE:
                raise GatewayError("oversize_response")
            return json.loads(raw)
    except HTTPError as e:
        raise GatewayError({400:"invalid_request",401:"authentication_failed",402:"payment_required",403:"access_denied",
                            404:"gateway_unavailable",408:"timeout",409:"run_conflict",429:"quota_or_rate_limit"}.get(e.code,
                            "gateway_unavailable" if e.code>=500 else "http_error")) from None
    except (TimeoutError,socket.timeout):
        raise GatewayError("timeout") from None
    except (URLError,OSError):
        raise GatewayError("network_failure") from None
    except (UnicodeError,ValueError):
        raise GatewayError("invalid_response") from None

def _safe_audit(value):
    """Whitelist safe fields; never serialise arbitrary provider bodies/headers."""
    if not isinstance(value,list): return []
    result=[]
    validids={c[0] for c in CASES[:MAX_CASES]}
    for item in value[:MAX_CASES]:
        if not isinstance(item,dict): continue
        rec={}
        case_id=item.get("case_id",item.get("id"))
        if case_id in validids: rec["case_id"]=case_id
        for name in ("status","error","finish_reason"):
            obj=item.get(name)
            if isinstance(obj,str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,80}",obj):
                rec[name]=obj
        actual=item.get("actual_model",item.get("reported_model"))
        if isinstance(actual,str) and re.fullmatch(r"[A-Za-z0-9_@./:+-]{1,200}",actual): rec["actual_model"]=actual
        for name in ("http_status","request_index"):
            obj=item.get(name)
            if type(obj) is int and 0<=obj<=999: rec[name]=obj
        obj=item.get("seconds")
        if type(obj) in (int,float) and math.isfinite(obj) and 0<=obj<=TIMEOUT:
            rec["seconds"]=round(obj,3)
        usage=item.get("usage")
        if isinstance(usage,dict):
            rec["usage"]={k:v for k,v in usage.items() if k in {"prompt_tokens","completion_tokens","total_tokens","reasoning_tokens"} and type(v) is int and 0<=v<=10_000_000}
        if rec: result.append(rec)
    return result

def _validate_result(result,key,model,provider,password):
    if not isinstance(result,dict) or result.get("dataset")!=DATASET_VERSION or result.get("provider")!=provider or result.get("requested_model")!=model:
        raise GatewayError("response_identity_mismatch")
    status=result.get("status")
    rows=result.get("rows")
    if status not in ("complete","partial") or not isinstance(rows,list) or len(rows)>MAX_CASES:
        raise GatewayError("invalid_response_shape")
    if status=="complete" and len(rows)!=MAX_CASES:
        raise GatewayError("incomplete_response")
    accepted=[]
    for pos,r in enumerate(rows):
        if not isinstance(r,list) or len(r)!=9 or any(not isinstance(v,str) for v in r):
            raise GatewayError("invalid_row")
        expected=CASES[pos]
        if r[:6] != [key,*expected]:
            raise GatewayError("synthetic_case_mismatch")
        raw=r[7]
        if len(raw)>4096 or (len(password)>=8 and password in raw):
            raise GatewayError("invalid_or_sensitive_output")
        norm=raw.strip().upper()
        label=norm if norm in LABELS else "INVALID"
        if r[6]!=label or r[8]!=("Correct" if label==expected[-1] else "Incorrect"):
            raise GatewayError("prediction_mismatch")
        accepted.append(r[:])
    elapsed=result.get("elapsed_seconds")
    if type(elapsed) not in (int,float) or not math.isfinite(elapsed) or elapsed<0 or elapsed>TIMEOUT:
        raise GatewayError("invalid_elapsed_seconds")
    audit=_safe_audit(result.get("audit"))
    # Do not retain arbitrary echoed credentials in diagnostic fields.
    if len(password)>=8 and password in json.dumps(audit,ensure_ascii=False):
        raise GatewayError("invalid_or_sensitive_output")
    return {"status":status,"model":key,"provider":provider,"rows":accepted,"elapsed":round(elapsed,3),
            "audit":audit,"case_count":MAX_CASES,"max_tokens":MAX_TOKENS}

def submit_remote(size,selected,username,password,confirm,env=None,transport=_http_transport,approved=None):
    """Never receives user-authored prompts or provider secret API keys."""
    selected=hosted_selected(selected)
    if not selected:return {"status":"none","models":[]}
    def failed(code):return {"status":"failed","models":[m for m in selected if m in remote_choices(env)],"error":code}
    if len(selected)!=1:return failed("select_one_hosted_model")
    if str(size)!=str(MAX_CASES):return failed("hosted_requires_six_cases")
    key=selected[0]
    if key not in remote_choices(env):return failed("model_not_allowlisted")
    target=configured_url(env,approved)
    if not target:return failed("gateway_not_configured")
    if confirm is not True:return failed("credit_confirmation_required")
    if not isinstance(username,str) or not isinstance(password,str) or not username or not password:
        return failed("operator_credentials_required")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}",username) or len(password)<(8 if username=="admin" else 20) or len(password)>256 or any(ch in password for ch in ("\r","\n","\x00")):
        return failed("operator_credentials_invalid")
    m=REGISTRY[key]
    provider=PROVIDER[m.provider]
    # The allowlist and fixed endpoint are server-side; no caller-supplied URL or case.
    auth="Basic "+base64.b64encode((username+":"+password).encode("utf-8")).decode("ascii")
    payload={"provider":provider,"model":m.model,"case_count":MAX_CASES,"max_tokens":MAX_TOKENS}
    try:
        result=_validate_result(transport(target,payload,auth),key,m.model,provider,password)
        result["models"]=selected
        return result
    except GatewayError as e:
        # Only short stable reason codes, never the response body or credentials.
        code=str(e)
        if not re.fullmatch(r"[a-z_]{1,80}",code): code="gateway_error"
        return failed(code)
    except Exception:
        return failed("gateway_error")

MAX_HOSTED_MODELS = 10
STOP_CODES = {"authentication_failed","payment_required","access_denied","quota_or_rate_limit","operator_credentials_invalid","operator_credentials_required","credit_confirmation_required","gateway_not_configured"}

def submit_many(size,selected,username,password,confirm,env=None,transport=_http_transport,approved=None):
    """Validate the entire batch first; never start another after a quota/auth failure."""
    remote=hosted_selected(selected)
    if not remote: return {"status":"none","models":[],"results":{}}
    allowed=set(remote_choices(env))
    if len(set(remote))!=len(remote) or any(m not in allowed for m in remote):
        return {"status":"failed","models":[],"results":{},"error":"model_not_allowlisted"}
    if len(remote)>MAX_HOSTED_MODELS:
        return {"status":"failed","models":remote,"results":{},"error":"too_many_hosted_models"}
    results={}
    stop=None
    for key in remote:
        if stop:
            results[key]={"status":"failed","model":key,"error":"not_started_after_stop"}
            continue
        result=submit_remote(size,[key],username,password,confirm,env=env,transport=transport,approved=approved)
        results[key]=result
        code=result.get("error")
        if code in STOP_CODES:
            stop=code
        if result.get("status")=="partial":
            stop="partial_provider_response_stop"
            for entry in result.get("audit",[]):
                if entry.get("http_status") in {401,402,403,429} or entry.get("error") in STOP_CODES or entry.get("status") in {"provider_http_401","provider_http_402","provider_http_403","provider_http_429","quota_or_rate_limit"}:
                    stop="quota_or_auth_stop"
                    break
    complete=sum(r.get("status")=="complete" for r in results.values())
    return {"status":"complete" if complete==len(remote) else "partial" if complete or any(r.get("rows") for r in results.values()) else "failed",
            "models":remote,"results":results,"error":stop or "batch_incomplete"}
