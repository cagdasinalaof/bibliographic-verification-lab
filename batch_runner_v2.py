"""Reproducible, local-only BVL v2 fixture batch runner.

Dry run is the default. This module contains no provider or real-model adapter.
It never transmits the scoring key to the caller-supplied fixture adapter.
"""
from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import stat
import uuid
from benchmark_v2 import (COMPARATOR_V2, RESPONSE_SCHEMA, METRICS_VERSION, V2_RULE,
                          VALID_LABELS, Prediction, compile_v2_cases, parse_prediction_json,
                          analyse_v2, pairwise_v2)

MANIFEST_SCHEMA="bvl-run-manifest-v2.0"
CHECKPOINT_SCHEMA="bvl-checkpoint-v2.0"
PROMPT_TEMPLATE=V2_RULE+"\nInput record JSON:\n{case_json}"
HEXDIGEST=re.compile(r"[a-f0-9]{40}|[a-f0-9]{64}")
IDENTIFIER=re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/@+\-]{0,199}")
RUN_ID=re.compile(r"bvl-[0-9]{8}T[0-9]{6}Z-[a-f0-9]{12}")
VERSION_PIN="verified_local_fixture"
STATES={"pending","in_flight","valid","invalid","failed","uncertain"}

def canonical_bytes(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(",",":"), allow_nan=False).encode("utf-8")
def digest(obj):
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()
def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
def utc_stamp(now=None):
    now=now or datetime.now(timezone.utc)
    if not isinstance(now,datetime) or now.tzinfo is None:
        raise ValueError("timezone_aware_time_required")
    return now.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00","Z")

def _pin(value, name):
    if value is not None and (not isinstance(value,str) or not HEXDIGEST.fullmatch(value)):
        raise ValueError("invalid_"+name)
    return value
def _id(value, name):
    if not isinstance(value,str) or not IDENTIFIER.fullmatch(value):
        raise ValueError("invalid_"+name)
    return value

def model_spec(*, model_id, revision=None, tokenizer_id=None, tokenizer_revision=None,
               settings=None, verification=None):
    """Unknown historical pins/settings are represented by null, not invented.

    Execution supports only local fixture specs explicitly attested by a fixture adapter.
    This function does not perform or claim external repository verification.
    """
    _id(model_id,"model_id")
    _pin(revision,"model_revision")
    if tokenizer_id is not None:
        _id(tokenizer_id,"tokenizer_id")
    _pin(tokenizer_revision,"tokenizer_revision")
    if verification not in (None,VERSION_PIN):
        raise ValueError("unsupported_verification")
    if settings is not None:
        if not isinstance(settings,dict) or set(settings)!={"decoding","max_new_tokens","temperature","seed"}:
            raise ValueError("invalid_settings_fields")
        if settings["decoding"] not in ("greedy","sampling"):
            raise ValueError("invalid_decoding")
        if type(settings["max_new_tokens"]) is not int or not 1<=settings["max_new_tokens"]<=10000:
            raise ValueError("invalid_max_new_tokens")
        if type(settings["temperature"]) not in (int,float) or not 0<=settings["temperature"]<=2:
            raise ValueError("invalid_temperature")
        if settings["decoding"]=="greedy" and settings["temperature"]!=0:
            raise ValueError("greedy_requires_zero_temperature")
        if settings["decoding"]=="sampling" and settings["temperature"]<=0:
            raise ValueError("sampling_requires_positive_temperature")
        if settings["seed"] is not None and (type(settings["seed"]) is not int or not 0<=settings["seed"]<2**32):
            raise ValueError("invalid_seed")
        if settings["decoding"]=="sampling" and settings["seed"] is None:
            raise ValueError("sampling_requires_seed")
        settings=dict(settings)
    return {"model_id":model_id,"revision":revision,"tokenizer_id":tokenizer_id,
            "tokenizer_revision":tokenizer_revision,"settings":settings,"verification":verification}

def adapt_flat_draft(rows, *, expected_count=None):
    """Adapt the 7-column runner-input-only draft, never an adjudication file.
    Preserves unicode and numeric text, maps the exact dash marker to null.
    Does not imply expert review or freeze; pass status="draft" separately.
    """
    fields={"id","candidate_title","candidate_year","candidate_pages",
            "evidence_title","evidence_year","evidence_pages"}
    if not isinstance(rows,list) or not 1<=len(rows)<=150:
        raise ValueError("invalid_flat_draft")
    if expected_count is not None and len(rows)!=expected_count:
        raise ValueError("flat_draft_count_mismatch")
    converted=[]
    for row in rows:
        if not isinstance(row,dict) or set(row)!=fields or not all(isinstance(v,str) for v in row.values()):
            raise ValueError("invalid_flat_draft_fields")
        case={"case_id":row["id"]}
        for side in ("candidate","evidence"):
            case[side]={field:None if row[side+"_"+field]=="-" else row[side+"_"+field]
                        for field in ("title","year","pages")}
        converted.append(case)
    compile_v2_cases(converted)
    return converted

def render_prompt(case):
    # Validate exact case schema: extra scoring-key/gold fields are rejected.
    compile_v2_cases([case])
    return PROMPT_TEMPLATE.replace("{case_json}",canonical_bytes(case).decode("utf-8"))

def prepare_manifest(*, dataset_id, dataset_status, cases, models, source_commit=None,
                     created_utc=None, run_id=None):
    _id(dataset_id,"dataset_id")
    if dataset_status not in ("draft","fixture","reviewed_frozen","historical_unknown"):
        raise ValueError("invalid_dataset_status")
    gold=compile_v2_cases(cases)
    if not gold:
        raise ValueError("empty_dataset")
    if len(cases)>150:
        raise ValueError("150_case_limit")
    _pin(source_commit,"source_commit")
    if not isinstance(models,list) or not models:
        raise ValueError("models_required")
    normalized=[]
    for spec in models:
        if not isinstance(spec,dict):
            raise ValueError("invalid_model_spec")
        normalized.append(model_spec(**spec))
    if len({spec["model_id"] for spec in normalized})!=len(normalized):
        raise ValueError("duplicate_model")
    if len(normalized)>10:
        raise ValueError("ten_model_limit")
    now=created_utc or utc_stamp()
    if not isinstance(now,str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z",now):
        raise ValueError("invalid_utc_timestamp")
    try:
        dt=datetime.strptime(now,"%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        raise ValueError("invalid_utc_timestamp") from None
    time_part=dt.strftime("%Y%m%dT%H%M%SZ")
    run_id=run_id or "bvl-"+time_part+"-"+uuid.uuid4().hex[:12]
    if not isinstance(run_id,str) or not RUN_ID.fullmatch(run_id) or not run_id.startswith("bvl-"+time_part+"-"):
        raise ValueError("invalid_run_id")
    import platform, unicodedata
    return {"manifest_schema":MANIFEST_SCHEMA,"run_id":run_id,"created_utc":now,
            "source_commit":source_commit,
            "dataset":{"id":dataset_id,"status":dataset_status,"case_count":len(cases),
                      "sha256_canonical_input":digest(cases),"sha256_scoring_key":digest(gold),
                      "canonicalization":"UTF-8 JSON; sorted keys; compact; original case order"},
            "protocol":{"comparator_version":COMPARATOR_V2,"response_schema":RESPONSE_SCHEMA,
                        "metrics_version":METRICS_VERSION,"prompt_template_sha256":text_hash(PROMPT_TEMPLATE),
                        "prompt_sha256_by_case":{case["case_id"]:text_hash(render_prompt(case)) for case in cases}},
            "models":normalized,"runtime":{"python":platform.python_version(),"unicode":unicodedata.unidata_version},
            "execution_policy":"dry-run default; fixture adapters only; incomplete batches unscored; private outputs only"}

def request_id(manifest, model, case_id):
    return digest({"run_id":manifest["run_id"],"model_id":model["model_id"],
                   "revision":model["revision"],"settings":model["settings"],"case_id":case_id,
                   "prompt_sha256":manifest["protocol"]["prompt_sha256_by_case"][case_id]})

def _requests(manifest,cases):
    return [{"model_id":model["model_id"],"case_id":case["case_id"],
             "request_id":request_id(manifest,model,case["case_id"])}
            for model in manifest["models"] for case in cases]

def _private_write(path,obj):
    """Atomic same-directory update, 0600; never expose symbolic-link destinations."""
    if path.is_symlink():
        raise ValueError("symlink_not_allowed")
    with tempfile.NamedTemporaryFile(mode="wb",dir=path.parent,prefix=".bvl-",delete=False) as f:
        tmp=Path(f.name)
        try:
            os.chmod(tmp,0o600)
            f.write(canonical_bytes(obj)+b"\n")
            f.flush();os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)

def _read(path):
    if path.is_symlink():
        raise ValueError("symlink_not_allowed")
    with path.open("r",encoding="utf-8") as f:
        return json.load(f)

@contextmanager
def _run_lock(run_dir):
    lock=run_dir/".run-lock"
    # Concurrent runs cannot share a checkpoint. A hard crash leaves the lock:
    # an operator must inspect it and the in-flight marker before manual removal.
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    try:
        os.close(fd)
        yield
    finally:
        lock.unlink(missing_ok=True)

def _verify_manifest(manifest,cases):
    if not isinstance(manifest,dict) or manifest.get("manifest_schema")!=MANIFEST_SCHEMA:
        raise ValueError("invalid_manifest")
    # Rebuild to reject mismatches in source/prompt/versions/dataset/scoring key/settings.
    data=manifest.get("dataset",{})
    rebuilt=prepare_manifest(dataset_id=data.get("id"),dataset_status=data.get("status"),
          cases=cases,models=manifest.get("models"),source_commit=manifest.get("source_commit"),
          created_utc=manifest.get("created_utc"),run_id=manifest.get("run_id"))
    if rebuilt!=manifest:
        raise ValueError("manifest_mismatch")
    return digest(manifest)

def _new_checkpoint(manifest,cases):
    return {"checkpoint_schema":CHECKPOINT_SCHEMA,"manifest_sha256":digest(manifest),
            "run_id":manifest["run_id"],"requests":[{**r,"status":"pending"} for r in _requests(manifest,cases)]}

def _validate_checkpoint(cp,manifest,cases):
    if not isinstance(cp,dict) or cp.get("checkpoint_schema")!=CHECKPOINT_SCHEMA or cp.get("manifest_sha256")!=digest(manifest) or cp.get("run_id")!=manifest["run_id"]:
        raise ValueError("checkpoint_manifest_mismatch")
    requests=cp.get("requests")
    expected=_requests(manifest,cases)
    if not isinstance(requests,list) or len(requests)!=len(expected):
        raise ValueError("checkpoint_request_mismatch")
    for item,base in zip(requests,expected):
        if not isinstance(item,dict) or any(item.get(k)!=v for k,v in base.items()) or item.get("status") not in STATES:
            raise ValueError("checkpoint_request_mismatch")
        keys=set(base)|{"status"}
        state=item["status"]
        if state in ("valid","invalid"):
            keys|={"label","confidence"}
            # Do not trust arbitrary edited labels/confidence.
            Prediction(item["model_id"],item["case_id"],"MATCH",item.get("label"),item.get("confidence"),state)
            if state=="valid" and item.get("confidence") is None:
                raise ValueError("missing_structured_confidence")
        elif state in ("failed","uncertain"):
            keys|={"failure_code"}
            if item.get("failure_code") not in ("fixture_error","interrupted_previous_attempt"):
                raise ValueError("invalid_failure_code")
        if set(item)!=keys:
            raise ValueError("unexpected_checkpoint_fields")

def _summary(manifest,cases,checkpoint):
    requests=checkpoint["requests"]
    counts={state:sum(r["status"]==state for r in requests) for state in sorted(STATES)}
    complete=counts["valid"]+counts["invalid"]==len(requests)
    info={"run_id":manifest["run_id"],"manifest_sha256":digest(manifest),
          "status":"complete" if complete else "partial_unscored",
          "counts":counts,"publishable":False,"metrics":None}
    if complete:
        gold=compile_v2_cases(cases)
        predictions=[Prediction(r["model_id"],r["case_id"],gold[r["case_id"]],r["label"],
                  r["confidence"],r["status"]) for r in requests]
        info["metrics"]={"models":[analyse_v2(m["model_id"],[p for p in predictions if p.model==m["model_id"]],expected_gold=gold)
                                    for m in manifest["models"]],
                         "pairwise":pairwise_v2(predictions,expected_gold=gold)}
    return info

def run_batch(*, manifest, cases, run_dir=None, execute=False, adapter=None,
              max_requests=None):
    """Default dry run performs no writes or adapter calls.
    execute=True is limited to explicitly labelled, pinned local fixtures.
    The fixture adapter receives only model spec, case_id, prompt, request_id.
    In-flight records are never retried automatically after interruption.
    """
    fingerprint=_verify_manifest(manifest,cases)
    planned=_requests(manifest,cases)
    if type(execute) is not bool:
        raise ValueError("explicit_boolean_execute_required")
    if not execute:
        return {"status":"dry_run","requests":len(planned),"manifest_sha256":fingerprint,
                "run_id":manifest["run_id"],"dataset_status":manifest["dataset"]["status"],
                "publishable":False,"metrics":None}
    if manifest["dataset"]["status"]!="fixture":
        raise ValueError("only_fixture_execution_supported")
    if manifest["source_commit"] is None:
        raise ValueError("pinned_source_commit_required")
    if adapter is None or getattr(adapter,"fixture_only",False) is not True or not callable(adapter):
        raise ValueError("fixture_adapter_required")
    for spec in manifest["models"]:
        if any(spec[k] is None for k in ("revision","tokenizer_id","tokenizer_revision","settings")) or spec["verification"]!=VERSION_PIN:
            raise ValueError("verified_fixture_pin_required")
    if max_requests is not None and (type(max_requests) is not int or max_requests<0):
        raise ValueError("invalid_request_limit")
    if run_dir is None:
        raise ValueError("run_directory_required")
    run_dir=Path(run_dir)
    if run_dir.is_symlink():
        raise ValueError("symlink_not_allowed")
    run_dir.mkdir(mode=0o700,parents=True,exist_ok=True)
    if not run_dir.is_dir() or run_dir.is_symlink():
        raise ValueError("invalid_run_directory")
    if os.name=="posix" and stat.S_IMODE(run_dir.stat().st_mode)&0o077:
        raise ValueError("private_run_directory_required")
    manifest_file=run_dir/"manifest.json"; checkpoint_file=run_dir/"checkpoint.json"
    with _run_lock(run_dir):
        if manifest_file.exists():
            if _read(manifest_file)!=manifest:
                raise ValueError("existing_manifest_mismatch")
        else:
            if checkpoint_file.exists():
                raise ValueError("checkpoint_without_manifest")
            if any(p.name!=".run-lock" for p in run_dir.iterdir()):
                raise ValueError("nonempty_run_directory")
            _private_write(manifest_file,manifest)
        if checkpoint_file.exists():
            cp=_read(checkpoint_file); _validate_checkpoint(cp,manifest,cases)
        else:
            cp=_new_checkpoint(manifest,cases); _private_write(checkpoint_file,cp)
        for job in cp["requests"]:
            if job["status"]=="in_flight":
                job["status"]="uncertain";job["failure_code"]="interrupted_previous_attempt"
        _private_write(checkpoint_file,cp)
        case_map={case["case_id"]:case for case in cases}
        model_map={spec["model_id"]:spec for spec in manifest["models"]}
        gold=compile_v2_cases(cases)
        attempted=0
        for job in cp["requests"]:
            if job["status"]!="pending":
                continue
            if max_requests is not None and attempted>=max_requests:
                break
            job["status"]="in_flight"; _private_write(checkpoint_file,cp)
            attempted+=1
            try:
                raw=adapter(model_spec=json.loads(canonical_bytes(model_map[job["model_id"]])),case_id=job["case_id"],
                            prompt=render_prompt(case_map[job["case_id"]]),request_id=job["request_id"])
                parsed=parse_prediction_json(raw,model=job["model_id"],case_id=job["case_id"],gold=gold[job["case_id"]])
                job.update(status=parsed.status,label=parsed.label,confidence=parsed.confidence)
            except Exception:
                # Keep only a stable code; no stack, provider detail, or response body.
                job.update(status="failed",failure_code="fixture_error")
                _private_write(checkpoint_file,cp)
                break
            _private_write(checkpoint_file,cp)
        summary=_summary(manifest,cases,cp)
        _private_write(run_dir/"summary.private.json",summary)
        return summary
