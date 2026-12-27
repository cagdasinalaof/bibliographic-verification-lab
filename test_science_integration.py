"""AST-only tests of exact public app wiring; no Gradio import, GPU or model calls."""
import ast, json, csv, pathlib, tempfile, types, unittest, re
from benchmark_core import CASES, MODELS, RULE, DATASET_VERSION, HEADERS, LABELS, analyse, pairwise, AUDIT_HEADERS, reference
from benchmark_v2 import science_ui, V2_PAIR_KEYS, fresh_legacy_diagnostics
ROOT=pathlib.Path(__file__).resolve().parent
BASE=ROOT.parent/"bvl-ci-audit-20261227"/"app.py"
NAMES={"run_suite","suite_display","run_custom","own_display","custom_record","sanitize_model_result","sanitize_model_text","csv_safe_cell","csv_safe_rows"}
def load_ns():
    import unicodedata
    tree=ast.parse((ROOT/"app.py").read_text(encoding="utf-8"))
    funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in NAMES]
    ns=dict(MODELS=MODELS, CASES=CASES,RULE=RULE,DATASET_VERSION=DATASET_VERSION,HEADERS=HEADERS,LABELS=LABELS,
            analyse=analyse,pairwise=pairwise,AUDIT_HEADERS=AUDIT_HEADERS,reference=reference,
            remote_choices=lambda:[],hosted_selected=lambda s:[],tr=lambda k,l:k,gr=types.SimpleNamespace(Error=ValueError),
            loaded={m:True for m in MODELS},load_errors={},chart_html=lambda *_:"chart",provenance=lambda:{},
            tempfile=tempfile,Path=pathlib.Path,csv=csv,json=json,re=re,
            unicodedata=unicodedata,transformers=types.SimpleNamespace(__version__="fixture"),
            torch=types.SimpleNamespace(__version__="fixture"),quota_copy=lambda l:("",)*5)
    exec(compile(ast.Module(body=funcs,type_ignores=[]),str(ROOT/"app.py"),"exec"),ns)
    return ns

def fake_rows(model,n,cases=None):
    dataset=cases or CASES[:int(n)]
    # first case invalid across both models, every other case MATCH, never actual inference.
    rows=[]
    for i,case in enumerate(dataset):
        pred="INVALID" if i==0 else "MATCH"
        raw="nonconforming prose" if i==0 else pred
        rows.append([model,*case,pred,raw,"Correct" if pred==case[-1] else "Incorrect"])
    return rows,.01

class ScienceIntegrationTests(unittest.TestCase):
    def test_new_runs_valid_only_table_and_json_legacy_retained(self):
        ns=load_ns(); ns["infer_one"]=fake_rows
        with tempfile.TemporaryDirectory() as d:
            ns["tempfile"]=types.SimpleNamespace(mkdtemp=lambda **kwargs:d)
            result=list(ns["run_suite"]("6",MODELS[:2],"en",capture=True))[-1]
            snapshot=result[-1]; new=snapshot["scientific_v2"]
            self.assertEqual(len(snapshot["pairs"]),1)
            self.assertEqual(snapshot["pairs"][0][3],6) # historical convention retains invalid=invalid agreement
            row=new["pairwise"][0]
            self.assertEqual((row["common"],row["valid_common"],row["both_valid_agree"],row["both_invalid"]),(6,5,5,1))
            self.assertEqual(new["models"][0]["invalid"],1)
            self.assertTrue(new["models"][0]["degenerate_constant_predictor"])
            self.assertEqual(new["models"][0]["confidence"]["n"],0)
            self.assertIsNone(new["models"][0]["confidence"]["mean_stated_confidence"])
            exported=json.loads(pathlib.Path(result[7]).read_text(encoding="utf-8"))
            self.assertEqual(exported["scientific_v2"],new)
            self.assertEqual(exported["pairwise"],snapshot["pairs"])
            self.assertIn("legacy",exported["pairwise_legacy_note"].lower())
            self.assertTrue(exported["run_id"].startswith("bvl-"))
            self.assertEqual(len(exported["dataset_sha256"]),64)
            self.assertTrue(exported["run_started_utc"].endswith("Z"))
            for lang in ("en","tr","ko","fr","zh"):
                displayed=ns["suite_display"](snapshot,lang)
                self.assertIn(science_ui(lang)[0],displayed[0])
                table=displayed[8]
                self.assertEqual(len(table[0]),len(science_ui(lang)[2]))
                self.assertEqual(table[0][3],5)
                self.assertEqual(table[0][4],5)
                self.assertEqual(displayed[5]["scientific_v2"],new)
            old={k:v for k,v in snapshot.items() if k!="scientific_v2"}
            self.assertEqual(ns["suite_display"](old,"en")[8],[])  # no mislabelling
    def test_incomplete_and_duplicate_rows_not_scored(self):
        for bad in ("duplicate","missing","changed"):
            ns=load_ns()
            def infer(model,n):
                rows,elapsed=fake_rows(model,n)
                if bad=="duplicate":rows[1]=rows[0][:]
                elif bad=="missing":rows=rows[:-1]
                else:rows[0][3]="A changed title; 2024; 100"; rows[0][4]="A changed title; 2024; 100"
                return rows,elapsed
            ns["infer_one"]=infer
            with tempfile.TemporaryDirectory() as d:
                ns["tempfile"]=types.SimpleNamespace(mkdtemp=lambda **kwargs:d)
                result=list(ns["run_suite"]("6",MODELS[:1],"en",capture=True))[-1]
                snap=result[-1]
                self.assertEqual(snap["reports"][0]["status"],"failed",bad)
                self.assertEqual(snap["scientific_v2"]["models"],[],bad)
                self.assertEqual(snap["scientific_v2"]["pairwise"],[],bad)
    def test_custom_run_invalid_invalid_not_agreement(self):
        ns=load_ns();ns["infer_one"]=fake_rows
        r=ns["run_custom"]("Book","2027","100","Book","2027","100",MODELS[:2],"en",capture=True)
        snap=r[-1]; row=snap["scientific_v2"]["pairwise"][0]
        self.assertEqual((row["valid_common"],row["both_valid_agree"],row["both_invalid"]),(0,0,1))
        self.assertIsNone(row["joint_error_given_valid_agreement"])
        displayed=ns["own_display"](snap,"tr")
        self.assertIn(science_ui("tr")[0],displayed[0]); self.assertEqual(displayed[2][0][3],0)
    def test_archival_data_unchanged_and_new_methodology(self):
        def literal(path,name):
            tree=ast.parse(path.read_text(encoding="utf-8"))
            n=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
            return ast.literal_eval(n.value)
        for name in ("ARCHIVED_RUNS","ARCHIVED_CASES","ARCHIVED_REPEAT"):
            if BASE.exists():self.assertEqual(literal(ROOT/"app.py",name),literal(BASE,name))
        protocol=literal(ROOT/"app.py","PROTOCOL_COPY")
        for lang in ("en","tr","ko","fr","zh"):
            self.assertIn("V2",protocol[lang][7])
            self.assertIn("JSON",protocol[lang][7])
            self.assertIn("NFC",protocol[lang][7])
            self.assertEqual(len(science_ui(lang)[2]),len(V2_PAIR_KEYS))
if __name__=="__main__":unittest.main(verbosity=2)
