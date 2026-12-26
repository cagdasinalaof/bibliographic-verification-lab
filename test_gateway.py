import ast
import base64
import json
import os
import re
import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from benchmark_core import CASES,MODELS,DATASET_VERSION,HEADERS,LABELS,analyse,pairwise,AUDIT_HEADERS
from gateway_client import (
    APPROVED_GATEWAY_URL,configured_url,remote_choices,submit_remote,
    GatewayError,MAX_CASES,MAX_TOKENS,NoRedirect,submit_many,MAX_HOSTED_MODELS
)
N="NVIDIA NIM:nvidia/nemotron-3.5-lightning-30b-a3b"
CF="Cloudflare Workers AI:@cf/meta/llama-3.2-1b-instruct"
PAID_CF="Cloudflare Workers AI:@cf/moonshotai/kimi-k2.6"
UNLISTED="NVIDIA NIM:meta/llama-3.3-70b-instruct"
USER="admin"
PASS="Dummy-only-123!"
ROOT=Path(__file__).resolve().parent
ENV={"LAB_GATEWAY_URL":APPROVED_GATEWAY_URL}

def make_result(key=N,count=6,status="complete"):
    provider,name=key.split(":",1)
    rows=[[key,*c,c[-1],c[-1],"Correct"] for c in CASES[:count]]
    return {"dataset":DATASET_VERSION,"provider":"nvidia" if provider=="NVIDIA NIM" else "cloudflare",
            "requested_model":name,"status":status,"rows":rows,"elapsed_seconds":2.1,
            "audit":[{"case_id":c[0],"status":"response","usage":{"prompt_tokens":100,"completion_tokens":1},"actual_model":name} for c in CASES[:count]]}

def mock_transport(url,payload,auth):
    return make_result()

def ns_for_ui():
    """Compile only pure orchestration functions, not Gradio/GPU runtime."""
    tree=ast.parse((ROOT/"app.py").read_text(encoding="utf-8"))
    funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {"gateway_ui_prepare","gateway_ui_selection","run_suite","t_batch","modal_prepare","close_modal","modal_text"}]
    gr=SimpleNamespace(update=lambda **kw:kw,Error=RuntimeError)
    ns=dict(MODELS=MODELS,CASES=CASES,DATASET_VERSION=DATASET_VERSION,HEADERS=HEADERS,LABELS=LABELS,
            analyse=analyse,pairwise=pairwise,AUDIT_HEADERS=AUDIT_HEADERS,remote_choices=remote_choices,
            hosted_selected=lambda selected:[m for m in (selected or []) if m not in MODELS],
            submit_remote=submit_remote,submit_many=submit_many,MAX_HOSTED_MODELS=MAX_HOSTED_MODELS,tr=lambda k,l:k,gr=gr,loaded={m:True for m in MODELS},
            load_errors={},infer_one=lambda m,n:([[m,*c,c[-1],c[-1],"Correct"] for c in CASES[:int(n)]],1.0),
            chart_html=lambda reports,lang:"chart",provenance=lambda:{},tempfile=tempfile,
            Path=Path,csv=csv,json=json,transformers=SimpleNamespace(__version__="mock"),
            torch=SimpleNamespace(__version__="mock"),re=re)
    exec(compile(ast.Module(body=funcs,type_ignores=[]),str(ROOT/"app.py"),"exec"),ns)
    return ns

class GatewayTests(unittest.TestCase):
    def test_fixed_endpoint(self):
        self.assertEqual(configured_url(ENV),APPROVED_GATEWAY_URL)
        for u in ("http://bibliographic-verification-operator.cagdasinal.workers.dev/v1/compare",
                  "https://evil.example/v1/compare",APPROVED_GATEWAY_URL+"?foo=bar",
                  APPROVED_GATEWAY_URL+"/",APPROVED_GATEWAY_URL.replace("https://","https://login:pass@")):
            self.assertIsNone(configured_url({"LAB_GATEWAY_URL":u}))
        self.assertIsNone(configured_url({}))
    def test_remote_choices(self):
        self.assertEqual(len(remote_choices({})),15)
        self.assertNotIn(CF,remote_choices(ENV))
        self.assertNotIn(UNLISTED,remote_choices(ENV))
        self.assertNotIn(PAID_CF,remote_choices(ENV))
        cf_env={**ENV,"LAB_GATEWAY_CLOUDFLARE_ENABLED":"1","LAB_GATEWAY_ALLOWED_MODELS":",".join([CF,PAID_CF,N])}
        self.assertEqual(set(remote_choices(cf_env)),{CF,N})
        self.assertEqual(len(remote_choices({**ENV,"LAB_GATEWAY_CLOUDFLARE_ENABLED":"1"})),15)
    def test_local_only_no_network(self):
        def forbidden(*a): self.fail("network call attempted")
        r=submit_remote(24,MODELS,USER,PASS,True,env=ENV,transport=forbidden)
        self.assertEqual(r,{"status":"none","models":[]})
    def test_unconfigured_gateway_blocks(self):
        def forbidden(*a): self.fail("network call attempted")
        r=submit_remote(6,[N],USER,PASS,True,env={},transport=forbidden)
        self.assertEqual(r["error"],"gateway_not_configured")
    def test_unsafe_inputs_blocked(self):
        def forbidden(*a):self.fail("network call attempted")
        for size,models in ((24,[N]),(12,[N]),(6,[N,CF]),(6,[UNLISTED]),(6,[PAID_CF]),(6,["arbitrary text"])):
            self.assertEqual(submit_remote(size,models,USER,PASS,True,env=ENV,transport=forbidden)["status"],"failed")
        for user,pw,confirm in (("other",PASS,True),(USER,"short",True),(USER,"",True),(USER,PASS,False),(USER,PASS+"\n",True)):
            self.assertEqual(submit_remote(6,[N],user,pw,confirm,env=ENV,transport=forbidden)["status"],"failed")
    def test_guest_credentials_are_bounded_and_not_exported(self):
        guest="reader-001"; secret="mock-guest-password-000000000"
        def fake(url,payload,auth):
            self.assertEqual(base64.b64decode(auth.split(" ",1)[1]).decode(),guest+":"+secret)
            return make_result()
        result=submit_remote(6,[N],guest,secret,True,env=ENV,transport=fake)
        self.assertEqual(result["status"],"complete")
        self.assertNotIn(secret,json.dumps(result));self.assertNotIn(guest,json.dumps(result))
        for bad in ("../x","user:other","a"*65,"with space","/guest"):
            r=submit_remote(6,[N],bad,secret,True,env=ENV,transport=lambda *_:self.fail("unexpected call"))
            self.assertEqual(r["error"],"operator_credentials_invalid")
    def test_exact_request_and_rows_sanitised(self):
        def fake(url,payload,auth):
            self.assertEqual(url,APPROVED_GATEWAY_URL)
            self.assertEqual(payload,{"provider":"nvidia","model":N.split(":",1)[1],"case_count":6,"max_tokens":12})
            self.assertEqual(base64.b64decode(auth.split(" ",1)[1]).decode(),USER+":"+PASS)
            result=make_result()
            result["irrelevant"]="secret-do-not-export"
            result["audit"][0]["headers"]="secret-do-not-export"
            return result
        r=submit_remote(6,[MODELS[0],N],USER,PASS,True,env=ENV,transport=fake)
        self.assertEqual(r["status"],"complete")
        self.assertEqual(len(r["rows"]),6)
        self.assertEqual(r["rows"][0][1:6],list(CASES[0]))
        self.assertNotIn(PASS,json.dumps(r));self.assertNotIn("secret-do-not-export",json.dumps(r))
    def test_cloudflare_requires_opt_in_and_exact_model(self):
        e={**ENV,"LAB_GATEWAY_CLOUDFLARE_ENABLED":"1","LAB_GATEWAY_ALLOWED_MODELS":CF}
        def fake(url,payload,auth):
            self.assertEqual(payload["provider"],"cloudflare")
            self.assertEqual(payload["model"],CF.split(":",1)[1])
            return make_result(CF)
        self.assertEqual(submit_remote(6,[CF],USER,PASS,True,env=e,transport=fake)["status"],"complete")
    def test_wrong_model_different_case_or_false_label_rejected(self):
        for mutator in (
            lambda r:r.update(requested_model="unknown"),
            lambda r:r["rows"][0].__setitem__(1,"D99"),
            lambda r:r["rows"][0].__setitem__(4,"tampered evidence"),
            lambda r:r["rows"][0].__setitem__(6,"CONFLICT"),
            lambda r:r["rows"].pop(),
            lambda r:r["rows"][0].__setitem__(7,PASS),
        ):
            r=make_result();mutator(r)
            report=submit_remote(6,[N],USER,PASS,True,env=ENV,transport=lambda *_:r)
            self.assertEqual(report["status"],"failed")
            self.assertNotIn(PASS,json.dumps(report))
    def test_partial_preserved_no_complete(self):
        result=submit_remote(6,[N],USER,PASS,True,env=ENV,transport=lambda *_:make_result(count=2,status="partial"))
        self.assertEqual(result["status"],"partial")
        self.assertEqual(len(result["rows"]),2)
    def test_http_error_and_no_retry(self):
        calls=[]
        def fake(*a):
            calls.append(1)
            raise GatewayError("authentication_failed")
        r=submit_remote(6,[N],USER,PASS,True,env=ENV,transport=fake)
        self.assertEqual(r["error"],"authentication_failed");self.assertEqual(len(calls),1)
        self.assertIsNone(NoRedirect().redirect_request(None,None,302,"",{},"https://other.example"))
    def test_ui_clears_secrets_and_forces_six(self):
        ns=ns_for_ui()
        ns["submit_many"]=lambda *a:make_result()
        remote,username,password,credits,msg=ns["gateway_ui_prepare"](6,[N],USER,PASS,True,"en")
        self.assertEqual((username,password,credits),("","",False))
        selected,visible,size,*clear=ns["gateway_ui_selection"]([MODELS[0]],[N],[],"24","en")
        self.assertEqual(visible,{"visible":True});self.assertEqual(size,{"value":"6","interactive":False})
        self.assertEqual(clear[:3],["","",False])
        self.assertIn("6",clear[3]);self.assertFalse(clear[4]["visible"]);self.assertTrue(clear[5]["visible"])
        selected,visible,size,*_=ns["gateway_ui_selection"]([MODELS[0]],[],[],"24","en")
        self.assertEqual(size,{"value":"24","interactive":True});self.assertFalse(visible["visible"])
    def test_mixed_final_metrics_same_cases_and_partial_excluded(self):
        ns=ns_for_ui()
        for kind,n in (("complete",6),("partial",2)):
            bundle=submit_remote(6,[N],USER,PASS,True,env=ENV,transport=lambda *_:make_result(count=n,status=kind))
            with tempfile.TemporaryDirectory() as d:
                ns["tempfile"]=SimpleNamespace(mkdtemp=lambda **kw:d)
                outputs=list(ns["run_suite"]("6",[MODELS[0],N],"en",bundle))
                result=outputs[-1]
                metrics=result[5]; raw=result[3];pairs=result[8]
                self.assertEqual(len(raw),6+n)
                self.assertEqual(metrics[0]["status"],"complete")
                self.assertEqual(metrics[1]["status"],"complete" if kind=="complete" else "failed")
                self.assertEqual(len(pairs),1 if kind=="complete" else 0)
                if kind=="complete":self.assertEqual(pairs[0][2],6)
                else:self.assertIsNone(metrics[1]["score"])
                self.assertNotIn(PASS,Path(result[7]).read_text(encoding="utf-8"))
    def test_batch_cap_prevalidation(self):
        calls=[]
        def fake(*args): calls.append(args)
        selected=remote_choices(ENV)[:11]
        r=submit_many(6,selected,USER,PASS,True,env=ENV,transport=fake)
        self.assertEqual(r["error"],"too_many_hosted_models")
        self.assertFalse(calls)
    def test_batch_valid_and_stop(self):
        calls=[]
        chosen=remote_choices(ENV)[:3]
        def fake(url,payload,auth):
            key="NVIDIA NIM:"+payload["model"];calls.append(key)
            if len(calls)==2:raise GatewayError("quota_or_rate_limit")
            return make_result(key)
        r=submit_many(6,chosen,USER,PASS,True,env=ENV,transport=fake)
        self.assertEqual(calls,chosen[:2])
        self.assertEqual(r["results"][chosen[0]]["status"],"complete")
        self.assertEqual(r["results"][chosen[2]]["error"],"not_started_after_stop")
        self.assertNotIn(PASS,json.dumps(r))
    def test_batch_invalid_member_no_calls(self):
        r=submit_many(6,[N,"arbitrary"],USER,PASS,True,env=ENV,transport=lambda *_:self.fail("called"))
        self.assertEqual(r["error"],"model_not_allowlisted")
    def test_batch_partial_quota_stop(self):
        chosen=remote_choices(ENV)[:2];calls=[]
        def fake(url,payload,auth):
            calls.append(payload)
            r=make_result(chosen[0],2,"partial");r["audit"][1]["http_status"]=429
            return r
        r=submit_many(6,chosen,USER,PASS,True,env=ENV,transport=fake)
        self.assertEqual(len(calls),1);self.assertEqual(r["results"][chosen[1]]["error"],"not_started_after_stop")
    def test_modal_first_selection_close_and_clear(self):
        ns=ns_for_ui()
        state=ns["gateway_ui_selection"]([MODELS[0]],[N],[],"24","en",MODELS)
        self.assertTrue(state[1]["visible"]);self.assertFalse(state[7]["visible"]);self.assertTrue(state[8]["visible"])
        second=ns["gateway_ui_selection"]([MODELS[0]],[N],[],"6","en",[N])
        self.assertFalse(second[1]["visible"]);self.assertTrue(second[8]["visible"])
        other=next(x for x in remote_choices({}) if x!=N)
        added=ns["gateway_ui_selection"]([MODELS[0]],[N,other],[],"6","en",[N])
        self.assertTrue(added[1]["visible"])
        self.assertEqual(ns["close_modal"](),({"visible":False},"","",False))
        ns["submit_many"]=lambda *args:{"status":"complete"}
        result=ns["modal_prepare"](6,[N],USER,PASS,True,"en")
        self.assertEqual(result[1:4],("","",False));self.assertEqual(result[-1],{"visible":False})
    def test_modal_access_disabled(self):
        s=(ROOT/"app.py").read_text()
        self.assertIn('request_access=gr.Button(modal_text(lang,4),interactive=False)',s)
        self.assertNotIn('MutationObserver',s)
        self.assertNotIn('js=MODAL_JS',s)
        self.assertIn('lab-modal-overlay',s)
        self.assertNotIn('request_access.click',s)
    def test_source_wiring(self):
        s=(ROOT/"app.py").read_text(encoding="utf-8")
        self.assertIn('with gr.Accordion("NVIDIA NIM',s)
        self.assertIn('with gr.Accordion("Cloudflare Workers AI',s)
        self.assertIn('with gr.Accordion("Hugging Face hosted API',s)
        self.assertIn('own_models=gr.CheckboxGroup(choices=MODELS,value=MODELS',s)
        self.assertIn('type="password"',s)
        self.assertIn('analytics_enabled=False',s)
        self.assertIn('outputs=[remote_state,username,password,credits,hosted_status,hosted_auth],queue=False',s)
        self.assertIn('inputs=[size,models,language,remote_state]',s)
        self.assertNotIn('print(password',s)

if __name__=="__main__":unittest.main()
