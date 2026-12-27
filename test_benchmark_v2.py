import json, math, unittest, hashlib, pathlib
from benchmark_core import CASES, DATASET_VERSION, reference, pairwise
from benchmark_v2 import *

def P(model,id,gold,label=None,confidence=.8):
    return Prediction(model,id,gold,label,confidence if label else None,"valid" if label else "invalid")
def record(title,year=2027,pages=100):
    return dict(title=title,year=year,pages=pages)
class BenchmarkV2Tests(unittest.TestCase):
    def test_legacy_frozen_all_cases(self):
        self.assertEqual(DATASET_VERSION,COMPARATOR_V1)
        self.assertEqual(len(CASES),24)
        for cid,cat,a,b,gold in CASES:
            self.assertEqual(reference(a,b),gold)
            self.assertEqual(reference_versioned(a,b,comparator_version=COMPARATOR_V1),gold)
        self.assertEqual(reference_versioned("Café; 2027; 100","Cafe\u0301; 2027; 100",comparator_version=COMPARATOR_V1),"CONFLICT")
    def test_explicit_nfc_v2(self):
        f=lambda a,b:reference_versioned(a,b,comparator_version=COMPARATOR_V2)
        self.assertEqual(f(record("Café"),record("Cafe\u0301")),"MATCH")
        self.assertEqual(f(record("한글"),record(unicodedata.normalize("NFD","한글"))),"MATCH")
        self.assertEqual(f(record("  A  TITLE "),record("a title")),"MATCH")
        self.assertEqual(f(record("İzmir"),record("izmir")),"CONFLICT")  # explicit Unicode, not Turkish locale folding
        self.assertEqual(f(record("IŞIK"),record("ışık")),"CONFLICT")
        self.assertEqual(f(record("A’B"),record("A'B")),"CONFLICT")
        self.assertEqual(f(record("Book",None,100),record("Book",2027,101)),"CONFLICT")
        self.assertEqual(f(record("Book",None,100),record("Book",2027,100)),"REVIEW")
        self.assertEqual(f(record("Book","02027","00100"),record("Book",2027,100)),"MATCH")
        for bad in (True,0,-1,1.1,"1e3","１２"):
            with self.assertRaises(ValueError):f(record("Book",bad),record("Book"))
        with self.assertRaises(ValueError):reference_versioned(record("A"),record("A"),comparator_version="unknown")
    def test_unique_v2_cases(self):
        c={"case_id":"S01","candidate":record("Book"),"evidence":record("Book")}
        self.assertEqual(compile_v2_cases([c]),{"S01":"MATCH"})
        with self.assertRaisesRegex(ValueError,"duplicate_case_id"):compile_v2_cases([c,c])
    def test_json_strict(self):
        p=lambda raw:parse_prediction_json(raw,model="M",case_id="S1",gold="MATCH")
        self.assertEqual(p('{"case_id":"S1","label":"MATCH","confidence":0.25}').confidence,.25)
        self.assertEqual(p('{"case_id":"S1","label":"REVIEW","confidence":0}').status,"valid")
        self.assertEqual(p('{"case_id":"S1","label":"CONFLICT","confidence":1}').status,"valid")
        for raw in [
            'MATCH','prefix {"case_id":"S1","label":"MATCH","confidence":1}',
            '{"case_id":"S1","label":"MATCH","confidence":0.5,"x":1}',
            '{"case_id":"S2","label":"MATCH","confidence":0.5}',
            '{"case_id":"S1","label":"MATCH","label":"CONFLICT","confidence":0.5}',
            '{"case_id":"S1","label":"MATCH","confidence":0.5,"confidence":0.9}',
            '{"case_id":"S1","label":"MATCH","confidence":true}',
            '{"case_id":"S1","label":"MATCH","confidence":"0.7"}',
            '{"case_id":"S1","label":"MATCH","confidence":-0.1}',
            '{"case_id":"S1","label":"MATCH","confidence":1.1}',
            '{"case_id":"S1","label":"MATCH","confidence":NaN}',
            '{"case_id":"S1","label":"MATCH","confidence":Infinity}',
            '{"case_id":"S1","label":"MATCH","confidence":1e999}',
            '{"case_id":"S1","label":"match","confidence":0.7}',
            '{"case_id":"S1","label":"INVALID","confidence":0.7}',
            '{"case_id":"S1","label":"MATCH"}',
            '{"case_id":"S1","label":"MATCH","confidence":null}',
            '{"case_id":"S1","label":["MATCH"],"confidence":0.7}',
            'x'*4097,
        ]:
            self.assertEqual(p(raw).status,"invalid",raw)
            self.assertIsNone(p(raw).confidence)
    def test_reject_duplicates_and_gold_conflict(self):
        a=P("A","S1","MATCH","MATCH")
        with self.assertRaisesRegex(ValueError,"duplicate_model_case"):
            pairwise_v2([a,a])
        with self.assertRaisesRegex(ValueError,"inconsistent_case_gold"):
            pairwise_v2([a,P("B","S1","REVIEW","REVIEW")])
        with self.assertRaisesRegex(ValueError,"inconsistent_case_gold"):
            analyse_v2("A",[a],expected_gold={"S1":"REVIEW"})
        with self.assertRaisesRegex(ValueError,"unexpected_case"):
            analyse_v2("A",[a],expected_gold={})
    def test_invalid_missing_and_incorrect_separated(self):
        expected={"S1":"MATCH","S2":"REVIEW","S3":"CONFLICT","S4":"MATCH"}
        r=analyse_v2("A",[P("A","S1","MATCH","MATCH"),P("A","S2","REVIEW"),P("A","S3","CONFLICT","MATCH")],expected_gold=expected)
        self.assertEqual((r["correct"],r["incorrect_valid"],r["invalid"],r["missing"]),(1,1,1,1))
        self.assertEqual((r["accuracy_all_expected"],r["accuracy_valid_only"],r["coverage"]),(.25,.5,.5))
        self.assertEqual(r["per_label"]["REVIEW"]["invalid"],1)
        self.assertEqual(r["per_label"]["REVIEW"]["recall"],0)
        self.assertIsNone(r["per_label"]["REVIEW"]["valid_only_recall"])
        self.assertEqual(r["per_label"]["MATCH"]["recall"],.5)
        self.assertEqual(r["per_label"]["MATCH"]["coverage"],.5)
        self.assertTrue(r["degenerate_constant_predictor"])
    def test_invalid_invalid_not_agreement(self):
        rows=[P("A","S1","MATCH"),P("B","S1","MATCH"),P("A","S2","REVIEW","MATCH"),P("B","S2","REVIEW","MATCH"),
              P("A","S3","CONFLICT","CONFLICT"),P("B","S3","CONFLICT","MATCH")]
        r=pairwise_v2(rows)[0]
        self.assertEqual((r["common"],r["valid_common"],r["both_invalid"],r["both_valid_agree"]),(3,2,1,1))
        self.assertEqual(r["both_wrong_same_label"],1)
        self.assertEqual(r["joint_error_given_valid_agreement"],1)
        self.assertEqual(r["a_only_correct"],1)
        self.assertEqual(r["cohens_kappa_both_valid"],0)
    def test_no_valid_pairs_returns_none(self):
        r=pairwise_v2([P("A","S1","MATCH"),P("B","S1","MATCH")])[0]
        self.assertEqual(r["both_valid_agree"],0)
        self.assertIsNone(r["joint_error_given_valid_agreement"])
        self.assertIsNone(r["agreement_given_both_valid"])
        self.assertIsNone(r["cohens_kappa_both_valid"])
    def test_both_wrong_different_label(self):
        r=pairwise_v2([P("A","S1","MATCH","REVIEW"),P("B","S1","MATCH","CONFLICT")])[0]
        self.assertEqual(r["both_wrong_valid"],1)
        self.assertEqual(r["both_wrong_same_label"],0)
        self.assertIsNone(r["joint_error_given_valid_agreement"])
        self.assertEqual(r["same_wrong_label_given_both_wrong"],0)
    def test_constant_predictor_known_kappa(self):
        gold={f"S{i}":label for i,label in enumerate(["MATCH","REVIEW","CONFLICT"]*8)}
        rows=[]
        for i,(cid,label) in enumerate(gold.items()):
            rows.extend([P("A",cid,label,"MATCH"),P("B",cid,label,"MATCH" if i<19 else "CONFLICT")])
        r=pairwise_v2(rows,expected_gold=gold)[0]
        self.assertEqual(r["both_valid_agree"],19)
        self.assertEqual(r["cohens_kappa_both_valid"],0)
        self.assertTrue(r["constant_predictor_a_on_common"])
    def test_baselines_reproducible(self):
        gold={"b":"MATCH","a":"CONFLICT","c":"MATCH"}
        x=baseline_report(gold); y=baseline_report(dict(reversed(list(gold.items()))))
        self.assertEqual(x,y)
        self.assertEqual(x["constant"]["MATCH"]["accuracy"],2/3)
        self.assertEqual(x["uniform_random"]["expected_accuracy"],1/3)
        self.assertEqual(sum(x["uniform_random"]["distribution"].values()),3)
    def test_confidence_not_authority_calibration(self):
        r=analyse_v2("A",[P("A","S1","MATCH","MATCH",.9),P("A","S2","REVIEW","MATCH",.9)],
                     expected_gold={"S1":"MATCH","S2":"REVIEW"})
        self.assertAlmostEqual(r["confidence"]["brier_correctness"],.41)
        self.assertEqual(r["confidence"]["n"],2)
    def test_legacy_rows_distinguish_invalid_no_confidence(self):
        cid,cat,a,b,gold=CASES[0]
        rows=[["A",cid,cat,a,b,gold,"INVALID","prose","Incorrect"],
              ["B",cid,cat,a,b,gold,gold,gold,"Correct"]]
        p=from_legacy_rows(rows)
        self.assertEqual([q.status for q in p],["invalid","valid"])
        self.assertTrue(all(q.confidence is None for q in p))
        with self.assertRaises(ValueError):from_legacy_rows(rows+rows)
        altered=rows[1].copy();altered[2]="changed record"
        with self.assertRaisesRegex(ValueError,"inconsistent_case_records"):from_legacy_rows([rows[0],altered])
if __name__=="__main__":unittest.main(verbosity=2)
