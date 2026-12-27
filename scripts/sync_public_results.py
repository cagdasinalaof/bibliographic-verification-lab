"""Validate and mirror only the two reviewed, public aggregate BVL exports.

No credentials, inference, member data, temporary-run scans, or dynamic URLs.
New source revisions must be reviewed and explicitly added to APPROVED_SOURCES.
Exact export bytes and counts must also match the repository-owned approval manifest.
"""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import os
import re
from pathlib import Path
from urllib.request import Request, build_opener, HTTPRedirectHandler

BASE = "https://huggingface.co/spaces/cagdasinal/bibliographic-verification-demo/raw/main/"
FILES = ("public-results.json", "public-results.csv")
MAX_BYTES = 128_000
MAX_ROWS = 500
APPROVAL_NAME = "public-results-approval.json"
APPROVAL_MAX_BYTES = 16_000
APPROVAL_FIELDS = ("manifest_version", "publication_scope", "immutable_hf_commit", "sha256", "expected")
EXPECTED_FIELDS = ("records", "completed", "failed_quota_unscored", "planned_cases",
                   "scored_cases", "correct", "known_valid_labels", "known_invalid_labels",
                   "completed_unknown_valid", "completed_unknown_invalid")
TOP = ("schema_version", "publication_scope", "null_semantics", "records")
SCOPE = "approved public aggregate outcomes from fictional catalogue records; no individual/private records; not a benchmark or scientific ranking"
NULLS = "null means unknown, not separately verified, or not applicable to an unscored failed run; CSV blank carries the same meaning. In particular a provider quota failure is not a zero-accuracy result."
FIELDS = ("record_id","date","provider","model","planned_cases","scored_cases","valid_labels","correct","invalid_labels","status","scope","source_commit","source_url","source_sha256","source_section")
PROVIDERS = {
    "Hugging Face local": {"Qwen/Qwen2.5-1.5B-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"},
    "Cloudflare Workers AI": {"@cf/ibm-granite/granite-4.0-h-micro"},
    "NVIDIA NIM": {"nvidia/nemotron-3.5-lightning-30b-a3b"},
}
APPROVED_SOURCES = {
    "443dac4d515af7df722713f7f79ee833c3f2b55b": (
        "https://huggingface.co/spaces/cagdasinal/bibliographic-verification-demo/raw/443dac4d515af7df722713f7f79ee833c3f2b55b/app.py",
        "5285bb5e39f854017b6ad432e237364ced81aa7bb6dd69490c4aa0277e10f61d",
        "ARCHIVED_RUNS; public Research Results summary",
        "illustrative synthetic release archive",
    ),
    "5f28adaef425cbc3bef55541e0319567dfcc85d2": (
        "https://raw.githubusercontent.com/cagdasinalaof/bibliographic-verification-lab/5f28adaef425cbc3bef55541e0319567dfcc85d2/README.md",
        "1d20981501e669e79ad464876d2480e93417049990edcad43e4a514a2a9cecb0",
        "Live prototype smoke test (27 December 2026)",
        "public synthetic six-case functional smoke test",
    ),
}

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

def fetch(name: str) -> bytes:
    if name not in FILES:
        raise ValueError("Unapproved filename")
    req = Request(BASE + name, headers={"User-Agent": "BVL-public-aggregate-mirror/1.0"})
    with build_opener(NoRedirect()).open(req, timeout=30) as response:
        if response.geturl() != BASE + name or response.status != 200:
            raise ValueError("Unexpected public file response")
        data = response.read(MAX_BYTES + 1)
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Public export size invalid")
    return data

def no_duplicates(pairs):
    d = {}
    for k,v in pairs:
        if k in d: raise ValueError("Duplicate JSON key")
        d[k] = v
    return d

def require(condition, message):
    if not condition: raise ValueError(message)

def valid_count(value, max_count):
    return type(value) is int and 0 <= value <= max_count

def validate(json_bytes: bytes, csv_bytes: bytes):
    require(0 < len(json_bytes) <= MAX_BYTES and 0 < len(csv_bytes) <= MAX_BYTES, "Invalid file bounds")
    data = json.loads(json_bytes.decode("utf-8"), object_pairs_hook=no_duplicates, parse_constant=lambda x: (_ for _ in ()).throw(ValueError("Invalid numeric literal")))
    require(isinstance(data,dict) and tuple(data)==TOP, "Unexpected JSON schema")
    require(data["schema_version"]=="1.0" and data["publication_scope"]==SCOPE and data["null_semantics"]==NULLS, "Unapproved public scope")
    rows=data["records"]
    require(isinstance(rows,list) and 0<len(rows)<=MAX_ROWS,"Invalid record count")
    seen=set()
    for row in rows:
        require(isinstance(row,dict) and tuple(row)==FIELDS,"Unexpected row schema")
        rid=row["record_id"]; day=row["date"]
        require(isinstance(rid,str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}-(archive|smoke)-\d{2,4}",rid) and rid not in seen,"Invalid or duplicate record id")
        seen.add(rid)
        require(isinstance(day,str) and day==dt.date.fromisoformat(day).isoformat() and rid.startswith(day+"-"),"Date mismatch")
        provider=row["provider"]; model=row["model"]
        require(isinstance(provider,str) and provider in PROVIDERS and isinstance(model,str) and model in PROVIDERS[provider],"Model/provider not reviewed")
        planned=row["planned_cases"]
        require(type(planned) is int and 1<=planned<=150,"Invalid planned cases")
        score_fields=("scored_cases","valid_labels","correct","invalid_labels")
        if row["status"]=="failed_quota_unscored":
            require(all(row[k] is None for k in score_fields),"Failed run must stay unscored")
        elif row["status"]=="completed":
            require(valid_count(row["scored_cases"],planned) and row["scored_cases"]==planned,"Completed case count mismatch")
            require(valid_count(row["correct"],planned),"Invalid correct count")
            require(all(row[k] is None or valid_count(row[k],planned) for k in ("valid_labels","invalid_labels")),"Invalid label count")
            if row["valid_labels"] is not None: require(row["correct"]<=row["valid_labels"],"Correct count exceeds valid outputs")
            if row["valid_labels"] is not None and row["invalid_labels"] is not None:
                require(row["valid_labels"]+row["invalid_labels"]==planned,"Label totals mismatch")
        else: raise ValueError("Unapproved run status")
        commit=row["source_commit"]
        require(isinstance(commit,str) and commit in APPROVED_SOURCES,"Unknown reviewed source commit")
        require((row["source_url"],row["source_sha256"],row["source_section"],row["scope"])==APPROVED_SOURCES[commit],"Source mismatch; manual review required")
        # Fixed enums and strict schema also prohibit arbitrary metadata, prompts and identifiers.
    decoded=csv_bytes.decode("utf-8")
    reader=csv.DictReader(io.StringIO(decoded,newline=""))
    require(tuple(reader.fieldnames or ())==FIELDS,"Unexpected CSV columns")
    csv_rows=list(reader)
    require(len(csv_rows)==len(rows),"CSV/JSON record count mismatch")
    for source,target in zip(rows,csv_rows):
        require(tuple(target)==FIELDS and all(("" if v is None else str(v))==target[k] for k,v in source.items()),"CSV/JSON mismatch")
    return len(rows)

def aggregate_counts(rows):
    completed = [r for r in rows if r["status"] == "completed"]
    return {
        "records": len(rows),
        "completed": len(completed),
        "failed_quota_unscored": sum(r["status"] == "failed_quota_unscored" for r in rows),
        "planned_cases": sum(r["planned_cases"] for r in rows),
        "scored_cases": sum(r["scored_cases"] for r in completed),
        "correct": sum(r["correct"] for r in completed),
        "known_valid_labels": sum(r["valid_labels"] for r in completed if r["valid_labels"] is not None),
        "known_invalid_labels": sum(r["invalid_labels"] for r in completed if r["invalid_labels"] is not None),
        "completed_unknown_valid": sum(r["valid_labels"] is None for r in completed),
        "completed_unknown_invalid": sum(r["invalid_labels"] is None for r in completed),
    }

def load_approval(root: Path):
    path = root / APPROVAL_NAME
    require(not path.is_symlink() and path.is_file(), "Reviewed approval manifest missing or unsafe")
    with path.open("rb") as handle:
        raw = handle.read(APPROVAL_MAX_BYTES + 1)
    require(0 < len(raw) <= APPROVAL_MAX_BYTES, "Invalid approval manifest bounds")
    return parse_approval(raw)

def parse_approval(raw: bytes):
    require(0 < len(raw) <= APPROVAL_MAX_BYTES, "Invalid approval manifest bounds")
    approval = json.loads(raw.decode("utf-8"), object_pairs_hook=no_duplicates,
                          parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Invalid approval numeric literal")))
    require(isinstance(approval, dict) and set(approval) == set(APPROVAL_FIELDS), "Unexpected approval manifest schema")
    require(approval["manifest_version"] == "1.0" and approval["publication_scope"] == SCOPE,
            "Unapproved manifest scope or version")
    commit = approval["immutable_hf_commit"]
    require(isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit), "Invalid immutable archive commit")
    hashes = approval["sha256"]
    require(isinstance(hashes, dict) and set(hashes) == set(FILES), "Approval must pin exactly both public exports")
    require(all(isinstance(d, str) and re.fullmatch(r"[0-9a-f]{64}", d) for d in hashes.values()),
            "Invalid approved SHA-256")
    expected = approval["expected"]
    require(isinstance(expected, dict) and set(expected) == set(EXPECTED_FIELDS)
            and all(type(v) is int and 0 <= v <= MAX_ROWS * 150 for v in expected.values()),
            "Unexpected approval count schema")
    require(0 < expected["records"] <= MAX_ROWS
            and expected["completed"] + expected["failed_quota_unscored"] == expected["records"]
            and expected["correct"] <= expected["scored_cases"] <= expected["planned_cases"]
            and expected["known_valid_labels"] + expected["known_invalid_labels"] <= expected["scored_cases"]
            and expected["completed_unknown_valid"] <= expected["completed"]
            and expected["completed_unknown_invalid"] <= expected["completed"], "Invalid approval count sanity")
    return approval

def validate_approved(json_bytes: bytes, csv_bytes: bytes, approval):
    # Reject unreviewed bytes before interpreting content or writing files. Both
    # exports are required, and changing whitespace alone is an unreviewed change.
    for name, data in zip(FILES, (json_bytes, csv_bytes)):
        require(0 < len(data) <= MAX_BYTES, "Invalid public export bounds")
        require(hashlib.sha256(data).hexdigest() == approval["sha256"][name],
                "Public export SHA-256 does not match reviewed approval; no mirror update")
    count = validate(json_bytes, csv_bytes)
    data = json.loads(json_bytes.decode("utf-8"), object_pairs_hook=no_duplicates)
    require(aggregate_counts(data["records"]) == approval["expected"],
            "Public aggregate counts differ from reviewed approval; no mirror update")
    return count

def mirror(root: Path, check_only=False):
    root = root.resolve()
    require(root.is_dir(), "Mirror root unavailable")
    # Repository-owned approval is read before any network activity. Remote
    # content can never approve itself or introduce a new destination.
    approval = load_approval(root)
    downloaded = {name: fetch(name) for name in FILES}
    count = validate_approved(downloaded[FILES[0]], downloaded[FILES[1]], approval)
    plans = []
    for name, data in downloaded.items():
        path = root / name
        tmp = root / (name + ".tmp")
        require(not path.is_symlink() and (not path.exists() or path.is_file()), "Unsafe mirror target")
        require(not tmp.exists() and not tmp.is_symlink(), "Unsafe temporary target")
        same = path.is_file() and path.read_bytes() == data
        print(f"{name}: {hashlib.sha256(data).hexdigest()} ({'unchanged' if same else 'new approved public bytes'})")
        if not same and not check_only:
            plans.append((path, tmp, data))
    # Stage both validated outputs first; GitHub workflow commits only after a
    # successful script exit. No unapproved content is ever written to disk.
    staged = []
    try:
        for path, tmp, data in plans:
            with tmp.open("xb") as handle:
                staged.append(tmp)
                handle.write(data)
            require(hashlib.sha256(tmp.read_bytes()).hexdigest() == hashlib.sha256(data).hexdigest(),
                    "Staged public export integrity check failed")
        for path, tmp, _ in plans:
            os.replace(tmp, path)
    finally:
        for tmp in staged:
            if tmp.is_file() and not tmp.is_symlink():
                tmp.unlink()
    print(f"Validated {count} approved public aggregate rows; no inference calls.")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo-root", default=".")
    p.add_argument("--check-only", action="store_true")
    args=p.parse_args()
    mirror(Path(args.repo_root), args.check_only)
if __name__=="__main__":
    main()
