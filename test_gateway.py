import ast
import base64
import json
import os
import re
import csv
import tempfile
import unittest
import unicodedata
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, timezone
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
    funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {"gateway_ui_prepare","gateway_ui_selection","run_suite","t_batch","modal_prepare","close_modal","modal_text","valid_session","session_modal_open","session_modal_prepare","hosted_begin","hosted_finish","sc","project_member_key","project_member_status","validate_member_records","dataset_storage","sanitize_model_text","sanitize_model_result","csv_safe_cell","csv_safe_rows"}]
    gr=SimpleNamespace(update=lambda **kw:kw,Error=RuntimeError)
    ns=dict(MODELS=MODELS,CASES=CASES,DATASET_VERSION=DATASET_VERSION,HEADERS=HEADERS,LABELS=LABELS,
            analyse=analyse,pairwise=pairwise,AUDIT_HEADERS=AUDIT_HEADERS,remote_choices=remote_choices,
            hosted_selected=lambda selected:[m for m in (selected or []) if m not in MODELS],
            submit_remote=submit_remote,submit_many=submit_many,MAX_HOSTED_MODELS=MAX_HOSTED_MODELS,tr=lambda k,l:k,gr=gr,loaded={m:True for m in MODELS},
            load_errors={},infer_one=lambda m,n:([[m,*c,c[-1],c[-1],"Correct"] for c in CASES[:int(n)]],1.0),
            chart_html=lambda reports,lang:"chart",provenance=lambda:{},tempfile=tempfile,
            Path=Path,csv=csv,json=json,transformers=SimpleNamespace(__version__="mock"),
            torch=SimpleNamespace(__version__="mock"),re=re,datetime=datetime,timezone=timezone,unicodedata=unicodedata,GatewayError=GatewayError,
            SESSION_COPY={"en":tuple(str(i) for i in range(12))},
            RUN_STATE_COPY={"en":("busy","ready")},configured_url=lambda:APPROVED_GATEWAY_URL,
            header_update=lambda state,lang:("account-status",),
            session_request=lambda *_: (_ for _ in ()).throw(AssertionError("unexpected session request")),
            session_login=lambda *_: (_ for _ in ()).throw(AssertionError("unexpected login")),
            quota_transport=lambda *_: (_ for _ in ()).throw(AssertionError("unexpected transport")))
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
        state=ns["gateway_ui_selection"]([MODELS[0]],[N],[],"24","en")
        selected,visible,size,*clear=state
        self.assertEqual(selected,[MODELS[0],N])
        self.assertEqual(visible,{"visible":False})
        self.assertEqual(size,{"value":"6","interactive":False})
        self.assertEqual(clear[:3],["","",False])
        self.assertIn("6",clear[3])
        self.assertFalse(clear[4]["visible"])
        self.assertEqual(clear[5],{"value":ns["modal_text"]("en",1),"visible":True,"interactive":True})
        selected,visible,size,*clear=ns["gateway_ui_selection"]([MODELS[0]],[],[],"24","en")
        self.assertEqual(size,{"value":"24","interactive":True})
        self.assertFalse(visible["visible"])
        self.assertTrue(clear[4]["visible"] and clear[4]["interactive"])
        self.assertFalse(clear[5]["visible"])
        over=ns["gateway_ui_selection"]([],remote_choices(ENV)[:11],[],"24","en")
        self.assertFalse(over[8]["interactive"])
        self.assertFalse(ns["gateway_ui_selection"]([],[],[],"24","en")[7]["interactive"])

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
        for previous,selection in ((MODELS,[N]),([N],[N]),([N],[N,UNLISTED])):
            state=ns["gateway_ui_selection"]([MODELS[0]],selection,[],"24","en",previous)
            self.assertFalse(state[1]["visible"], "Selecting remote models must not open credential dialog")
            self.assertTrue(state[8]["visible"])
            self.assertEqual(state[3:6],("","",False))
        inactive=ns["session_modal_open"](None,"en")
        self.assertTrue(inactive[0]["visible"] and inactive[1]["visible"] and inactive[2]["visible"])
        active={"username":USER,"token":"a"*64,"expires":"2999-12-31T23:59:59Z"}
        signed=ns["session_modal_open"](active,"en")
        self.assertTrue(signed[0]["visible"])
        self.assertFalse(signed[1]["visible"] or signed[2]["visible"])
        self.assertEqual(ns["close_modal"](),({"visible":False},"","",False))
        ns["submit_many"]=lambda *args:{"status":"complete"}
        result=ns["modal_prepare"](6,[N],USER,PASS,True,"en")
        self.assertEqual(result[1:4],("","",False))
        self.assertEqual(result[-1],{"visible":False})

    def test_session_modal_requires_confirmation_and_sanitizes_credentials(self):
        ns=ns_for_ui()
        active={"username":USER,"token":"a"*64,"expires":"2999-12-31T23:59:59Z"}
        calls=[]
        def fail(*args,**kwargs):self.fail("network/login attempted before confirmation")
        ns["session_login"]=fail;ns["submit_many"]=fail
        for session in (None,active):
            result=ns["session_modal_prepare"](6,[N],USER,PASS,False,"en",session)
            self.assertEqual(result[0]["error"],"credit_confirmation_required")
            self.assertEqual(result[1:4],("","",False))
            self.assertEqual(result[5],{"visible":False})
        def mock_login(user,pw):
            self.assertEqual((user,pw),(USER,PASS))
            calls.append("login");return active
        def mock_submit(size,selected,user,token,confirm,transport):
            self.assertEqual((size,selected,user,token,confirm),(6,[N],USER,active["token"],True))
            transport(APPROVED_GATEWAY_URL,{"synthetic_fixture":True},"unused-Basic")
            return {"status":"complete","rows":[]}
        def mock_transport(url,payload,auth):
            self.assertEqual(auth,"Bearer "+active["token"]);calls.append("transport")
        ns.update(session_login=mock_login,submit_many=mock_submit,quota_transport=mock_transport)
        for session in (None,active):
            result=ns["session_modal_prepare"](6,[N],USER,PASS,True,"en",session)
            self.assertEqual(result[1:4],("","",False))
            self.assertEqual(result[5],{"visible":False})
            self.assertEqual(result[6],active)
            self.assertNotIn(PASS,json.dumps(result))
        self.assertEqual(calls,["login","transport","transport"])
        ns["submit_many"]=lambda *a,**kw:{"status":"failed","error":"authentication_failed"}
        result=ns["session_modal_prepare"](6,[N],USER,PASS,True,"en",active)
        self.assertIsNone(result[6]);self.assertEqual(result[1:4],("","",False))


    def test_modal_access_form_gate(self):
        from access_forms import FORM_STATUS, FORM_URLS, access_form
        tree=ast.parse((ROOT/"app.py").read_text(encoding="utf-8"))
        form_bindings=[n for n in ast.walk(tree) if isinstance(n,ast.Assign) and
            isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=="access_form"]
        self.assertEqual(len(form_bindings),1)
        self.assertEqual(ast.unparse(form_bindings[0]),"form_label, form_notice, form_link = access_form(lang)")
        buttons=[n.value for n in ast.walk(tree) if isinstance(n,ast.Assign) and
            any(isinstance(t,ast.Name) and t.id=="request_access" for t in n.targets)]
        self.assertEqual(len(buttons),1)
        self.assertEqual(ast.unparse(buttons[0].func),"gr.Button")
        kwargs={k.arg:ast.unparse(k.value) for k in buttons[0].keywords}
        self.assertEqual(kwargs["link"],"form_link")
        self.assertEqual(kwargs["interactive"],"bool(form_link)")
        self.assertEqual(ast.literal_eval(kwargs["link_target"]),"_blank")
        for lang in FORM_URLS:
            for status,enabled in (("draft",False),("unrecognised",False),("preview_closed",True),("open",True)):
                with patch.dict(FORM_STATUS,{lang:status}):
                    _,notice,url=access_form(lang)
                    self.assertTrue(notice);self.assertEqual(bool(url),enabled)
                    if url:self.assertEqual(url,FORM_URLS[lang])
        s=(ROOT/"app.py").read_text(encoding="utf-8")
        self.assertNotIn("js=MODAL_JS",s)
        self.assertIn("lab-modal-overlay",s)
        self.assertNotIn("request_access.click",s)


    def test_source_wiring(self):
        source=(ROOT/"app.py").read_text(encoding="utf-8")
        for needle in ('with gr.Accordion("NVIDIA NIM','with gr.Accordion("Cloudflare Workers AI',
                       'with gr.Accordion("Hugging Face "+ui_copy(lang)[1]','own_models=gr.CheckboxGroup(choices=MODELS,value=MODELS',
                       'type="password"','analytics_enabled=False'):
            self.assertIn(needle,source)
        tree=ast.parse(source)
        calls={}
        for n in ast.walk(tree):
            if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call):
                for target in n.targets:
                    if isinstance(target,ast.Name):calls[target.id]=n.value
        # Session-aware gateway callback is unqueued and not exposed as a named API.
        for name,callback,inputs in (
            ("protected_submit","session_modal_prepare",
             "[size, models, username, password, credits, language, session_state]"),
            ("hosted_run","guarded_suite","[size, models, language, suite_state, remote_state]"),
            ("hosted_lock","hosted_begin","language"),
            ("local_run","guarded_local","[size, local_models, language, suite_state]")):
            call=calls[name]
            self.assertEqual(ast.unparse(call.args[0]),callback)
            kw={k.arg:ast.unparse(k.value) for k in call.keywords}
            self.assertEqual(kw["inputs"],inputs)
            self.assertEqual(kw["api_name"],"False")
            if name in ("protected_submit","hosted_lock"):
                self.assertEqual(kw["queue"],"False")
            else:
                self.assertNotIn("password",kw["inputs"]);self.assertNotIn("username",kw["inputs"])
        kw={k.arg:ast.unparse(k.value) for k in calls["protected_submit"].keywords}
        self.assertEqual(kw["outputs"],"[remote_state, username, password, credits, hosted_status, hosted_auth, session_state, *account_outputs]")
        open_calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and ast.unparse(n.func)=="open_access.click"]
        self.assertEqual(len(open_calls),1)
        self.assertEqual(ast.unparse(open_calls[0].args[0]),"session_modal_open")
        kw={k.arg:ast.unparse(k.value) for k in open_calls[0].keywords}
        self.assertEqual(kw["inputs"],"[session_state, language]")
        self.assertEqual(kw["api_name"],"False")
        self.assertNotIn("print(password",source)

    def test_member_dataset_requires_live_session_and_valid_synthetic_payload(self):
        ns=ns_for_ui()
        token="a"*64; state={"username":"test-user","token":token,"expires":"2999-12-31T23:59:59Z"}
        row=["S1","Fictional Title","2024","10","Fictional Title","2024","11"]
        calls=[]
        def session_status(path,auth):
            self.assertEqual((path,auth),("status","Bearer "+token))
            return {"username":"test-user"}
        def fake_transport(url,payload,auth):
            self.assertEqual(auth,"Bearer "+token)
            self.assertTrue(url.startswith(APPROVED_GATEWAY_URL.rsplit("/compare",1)[0]+"/session/datasets/"))
            self.assertNotIn("owner",payload)
            calls.append((url,payload))
            if url.endswith("/load"):return {"ok":True,"records":[row]}
            if url.endswith("/save"):return {"ok":True,"records_count":1}
            return {"ok":True}
        ns.update(session_request=session_status,quota_transport=fake_transport)
        for command in ({"action":"load"},{"action":"delete"},{"action":"save","synthetic_only":True,"records":[row]}):
            self.assertFalse(json.loads(ns["dataset_storage"](None,json.dumps(command)))["ok"])
        self.assertEqual(calls,[])
        for records in ([],[row,row],[[*row[:1],"=formula",*row[2:]]],[[*row[:1],"x@example.invalid",*row[2:]]],[row]*151):
            self.assertFalse(json.loads(ns["dataset_storage"](state,json.dumps({"action":"save","synthetic_only":True,"records":records})))["ok"])
        self.assertFalse(json.loads(ns["dataset_storage"](state,json.dumps({"action":"save","records":[row]})))["ok"])
        self.assertEqual(calls,[])
        for command in ({"action":"save","synthetic_only":True,"records":[row],"owner":"not-trusted"},{"action":"load"},{"action":"delete"}):
            result=json.loads(ns["dataset_storage"](state,json.dumps(command)))
            self.assertTrue(result["ok"]);self.assertNotIn(token,json.dumps(result))
            if command["action"]=="load":self.assertEqual(result["records"],[row])
        self.assertEqual(len(calls),3)
        ns["session_request"]=lambda *_:{"username":"different-user"}
        self.assertFalse(json.loads(ns["dataset_storage"](state,json.dumps({"action":"load"})))["ok"])
        self.assertEqual(len(calls),3)

if __name__=="__main__":unittest.main()
