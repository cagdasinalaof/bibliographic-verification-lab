import ast
import csv
from collections import Counter
from urllib.parse import urlsplit
import json
import tempfile
import unittest
from pathlib import Path
from benchmark_core import CASES, MODELS, RULE, reference
from hosted_operator import (run_benchmark, ProviderError, discover, NIM, HF, CF, parse_content, provider_config, spreadsheet_safe_cell)
from provider_catalog import CATALOG, REGISTRY, SNAPSHOT, CF_PAID, public_rows

N=NIM+":nvidia/nemotron-3.5-lightning-30b-a3b"
H=HF+":reflection/Beam-1.0-501B-A23B:baseten"
C=CF+":@cf/meta/llama-3.2-1b-instruct"
P=CF+":@cf/moonshotai/kimi-k2.6"
M=NIM+":meta/llama-3.3-70b-instruct"
I=NIM+":nvidia/nemotron-3.5-decision-8b"

def env(keys,enabled="1"):
    return {"BVL_HOSTED_ENABLED":enabled,"BVL_ALLOWED_MODELS":",".join(keys),
            "NVIDIA_API_KEY":"dummy-nvidia","HF_TOKEN":"dummy-hf",
            "CLOUDFLARE_API_TOKEN":"dummy-cf","CLOUDFLARE_ACCOUNT_ID":"a"*32}

class TestHosted(unittest.TestCase):
    def test_original_cases(self):
        self.assertEqual(len(CASES),24)
        self.assertEqual(len(MODELS),3)
        self.assertTrue(all(reference(a,b)==gold for _,_,a,b,gold in CASES))
        self.assertEqual({x[-1] for x in CASES},{"MATCH","REVIEW","CONFLICT"})
    def test_all_live_nvidia_ids_present(self):
        self.assertTrue(all(NIM+":"+x["id"] in REGISTRY for x in SNAPSHOT["nvidia_live"]))
    def test_five_languages_registry_public(self):
        for lang in ("en","tr","ko","fr","zh"):
            rows=public_rows({},lang)
            self.assertEqual(len(rows),len(CATALOG))
            self.assertTrue(all(len(r)==5 for r in rows))
        source=Path(__file__).resolve().parent.joinpath("app.py").read_text(encoding="utf-8")
        tree=ast.parse(source)
        self.assertFalse(any(isinstance(n,ast.ImportFrom) and n.module=="hosted_operator" for n in ast.walk(tree)))
        self.assertIn("public_rows(loaded,lang)",source)
        self.assertIn("choices=MODELS,value=MODELS",source)
    def test_paid_and_unavailable_blocked(self):
        for key in (P,M,I,"NVIDIA NIM:arbitrary/model"):
            with self.assertRaises(ProviderError):run_benchmark([key],6,12)
        self.assertTrue(all(not REGISTRY[CF+":"+m].runnable for m in CF_PAID))
    def test_dry_run_zero_network(self):
        def never(*args):self.fail("unexpected network call")
        plan,rows,reports=run_benchmark([N,H,C],6,12,transport=never,env={})
        self.assertEqual(plan["call_cap"],18)
        self.assertGreater(plan["cloudflare_planning_neurons"],0)
        self.assertEqual(rows,[]);self.assertEqual(reports,[])
    def test_safety_gate(self):
        def never(*args):self.fail("unexpected network call")
        with self.assertRaisesRegex(ProviderError,"private_operator"):
            run_benchmark([N],6,12,execute=True,transport=never,env=env([N]))
        with self.assertRaisesRegex(ProviderError,"allowlisted"):
            run_benchmark([N],6,12,execute=True,confirm_credits=True,transport=never,env=env([]))
        with self.assertRaisesRegex(ProviderError,"credential_missing"):
            e=env([N]);del e["NVIDIA_API_KEY"]
            run_benchmark([N],6,12,execute=True,confirm_credits=True,transport=never,env=e)
    def test_budget_and_caps(self):
        def never(*args):self.fail("unexpected network call")
        for args in (([N,H,C],12,12),([N,N],6,12),([N],1,12),([N],6,1000)):
            with self.assertRaises(ProviderError):run_benchmark(*args,transport=never)
        with self.assertRaisesRegex(ProviderError,"quota_insufficient"):
            run_benchmark([C],6,12,execute=True,confirm_credits=True,cf_neurons_left=1,transport=never,env=env([C]))
    def test_exact_cases_three_provider_success_and_usage(self):
        with tempfile.TemporaryDirectory() as d:
            observed=[]
            def fake(method,url,key,payload):
                i=len(observed)%6;case=CASES[i]
                self.assertEqual(payload["messages"][0]["content"],RULE+"\nCandidate: "+case[2]+"\nEvidence: "+case[3])
                self.assertEqual(payload["max_tokens"],12)
                self.assertFalse(payload["stream"])
                self.assertEqual(method,"POST")
                observed.append(url)
                return {"choices":[{"message":{"content":case[-1]},"finish_reason":"stop"}],"model":payload["model"],"usage":{"prompt_tokens":101,"completion_tokens":2,"total_tokens":103}}
            plan,rows,reports=run_benchmark([N,H,C],6,12,execute=True,confirm_credits=True,cf_neurons_left=10000,
                    transport=fake,env=env([N,H,C]),output_dir=Path(d)/"run")
            self.assertEqual(len(observed),18)
            self.assertEqual(len(rows),18);self.assertTrue(all(r["correct"]==6 for r in reports))
            self.assertEqual(plan["status"],"complete")
            out=json.loads((Path(d)/"run/metrics.json").read_text())
            self.assertEqual(len(out["pairwise"]),3)
            self.assertEqual(len(out["request_audit"]),18)
            self.assertEqual(out["request_audit"][0]["usage"]["total_tokens"],103)
            self.assertNotIn("dummy-",json.dumps(out))
            # Check parsed exact scheme, host, path and absence of credentials,
            # query, fragment or port; a substring match would accept lookalikes.
            parsed=[urlsplit(url) for url in observed]
            self.assertTrue(all(x.scheme=="https" and x.username is None and x.password is None
                                and x.port is None and not x.query and not x.fragment for x in parsed))
            expected=Counter({
                ("integrate.api.nvidia.com","/v1/chat/completions"):6,
                ("router.huggingface.co","/v1/chat/completions"):6,
                ("api.cloudflare.com","/client/v4/accounts/"+("a"*32)+"/ai/v1/chat/completions"):6,
            })
            self.assertEqual(Counter((x.netloc,x.path) for x in parsed),expected)
    def test_api_failure_not_zero_accuracy_no_retry(self):
        with tempfile.TemporaryDirectory() as d:
            calls=[]
            def fake(*args):
                calls.append(1)
                if len(calls)==2: raise ProviderError("rate_or_quota_limit",429)
                return {"choices":[{"message":{"content":"MATCH"}}]}
            p,rows,reports=run_benchmark([N],6,12,execute=True,confirm_credits=True,transport=fake,
                     env=env([N]),output_dir=Path(d)/"run")
            self.assertEqual(len(calls),2);self.assertEqual(len(rows),1)
            self.assertIsNone(reports[0]["score"])
            self.assertNotIn("accuracy",reports[0]);self.assertEqual(p["status"],"partial")
            out=json.loads((Path(d)/"run/metrics.json").read_text())
            self.assertEqual(out["request_audit"][1]["http_status"],429)
            self.assertEqual(out["pairwise"],[])
    def test_invalid_outputs_are_real_incorrect_responses(self):
        with tempfile.TemporaryDirectory() as d:
            def fake(*args):return {"choices":[{"message":{"content":"maybe MATCH"}}]}
            _,rows,reports=run_benchmark([N],6,12,execute=True,confirm_credits=True,transport=fake,
                   env=env([N]),output_dir=Path(d)/"run")
            self.assertEqual(reports[0]["n"],6)
            self.assertEqual(reports[0]["invalid_outputs"],6);self.assertEqual(reports[0]["accuracy"],0)
    def test_invalid_cloudflare_account(self):
        with self.assertRaisesRegex(ProviderError,"account_id_missing_or_invalid"):
            provider_config(CF,{"CLOUDFLARE_ACCOUNT_ID":"../../accounts"})
    def test_catalogue_discovery_only(self):
        def fake(method,url,key,payload):
            self.assertEqual(method,"GET");self.assertIsNone(payload)
            return {"data":[{"id":"nvidia/nemotron-3.5-lightning-30b-a3b"},{"id":"new/unreviewed"}]}
        r=discover(NIM,transport=fake,env={})
        self.assertEqual(len(r["models"]),2)
        self.assertFalse(r["models"][1]["registered"])
    def test_parse_missing_and_reasoning(self):
        with self.assertRaises(ProviderError):parse_content({})
        raw,model,finish,u=parse_content({"choices":[{"message":{"content":None,"reasoning":"not exported"},"finish_reason":"length"}]})
        self.assertEqual(raw,"");self.assertEqual(finish,"length")
    def test_spreadsheet_export_preserves_canonical_json_and_never_echoes_token(self):
        key=N;fake="fictional-provider-token-only"
        e=env([key]);e["NVIDIA_API_KEY"]=fake
        responses=["=2+2","+3","-4","@formula","   =3","X"*4090+fake]
        n=0
        def mock(*args):
            nonlocal n
            raw=responses[n];n+=1
            return {"choices":[{"message":{"content":raw},"finish_reason":fake}],
                    "model":fake,"usage":{"prompt_tokens":1,"completion_tokens":1,"other":fake}}
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)/"run"
            _,rows,reports=run_benchmark([key],6,12,execute=True,confirm_credits=True,
                                          transport=mock,env=e,output_dir=folder)
            out=json.loads((folder/"metrics.json").read_text())
            with (folder/"cases.csv").open(encoding="utf-8-sig",newline="") as f:
                csv_rows=list(csv.reader(f))[1:]
            self.assertEqual(n,6)
            self.assertEqual([r[7] for r in csv_rows[:5]],["'=2+2","'+3","'-4","'@formula","'=3"])
            self.assertEqual([r[7] for r in out["rows"][:5]],["=2+2","+3","-4","@formula","=3"])
            self.assertEqual(out["rows"],rows)
            self.assertNotIn(fake,json.dumps(out));self.assertNotIn(fake,(folder/"cases.csv").read_text())
            self.assertNotIn(fake[:6],rows[-1][7])
            self.assertTrue(out["request_audit"][-1]["raw_redacted"])
            self.assertTrue(out["request_audit"][-1]["raw_truncated"])
            self.assertTrue(all(a["actual_model"] is None and a["finish_reason"] is None for a in out["request_audit"]))
            self.assertEqual(reports[0]["invalid_outputs"],6)
        for raw in ("=formula","+formula","-formula","@formula","  =formula","\tword","\rword","\nword","\u200b=formula","\uff1d1+1","\u202e-1"):
            self.assertEqual(spreadsheet_safe_cell(raw),"'"+raw)
        self.assertEqual(spreadsheet_safe_cell("-"),"-")
        self.assertEqual(spreadsheet_safe_cell("MATCH"),"MATCH")
        self.assertEqual(spreadsheet_safe_cell(5),5)
    def test_no_calls_if_output_folder_exists(self):
        with tempfile.TemporaryDirectory() as d:
            def never(*args):self.fail("unexpected network call")
            with self.assertRaisesRegex(ProviderError,"output_directory_unavailable"):
                run_benchmark([N],6,12,execute=True,confirm_credits=True,transport=never,env=env([N]),output_dir=d)
if __name__=="__main__":unittest.main()
