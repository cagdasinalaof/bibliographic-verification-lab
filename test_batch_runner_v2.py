import copy, json, tempfile, unittest, hashlib, os
from pathlib import Path
from batch_runner_v2 import *

class Fake:
    fixture_only=True
    def __init__(self, *, fail=None, interrupt=None, invalid=None, mutate=False):
        self.calls=[];self.fail=fail;self.interrupt=interrupt;self.invalid=invalid;self.mutate=mutate
    def __call__(self, *, model_spec, case_id, prompt, request_id):
        assert set(json.loads(prompt.split("Input record JSON:\n",1)[1]))=={"case_id","candidate","evidence"}
        assert '"gold"' not in prompt and '"reference"' not in prompt
        self.calls.append((model_spec["model_id"],case_id,request_id))
        if self.mutate:model_spec["settings"]["max_new_tokens"]=999
        if case_id==self.interrupt:raise KeyboardInterrupt
        if case_id==self.fail:raise RuntimeError("private secret must not persist")
        if case_id==self.invalid:return "nonconforming prose"
        return json.dumps({"case_id":case_id,"label":"MATCH","confidence":.7})

class BatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.run_dir=self.root/"run"
        self.cases=[{"case_id":"S01","candidate":{"title":"Café","year":"02027","pages":"100"},
                     "evidence":{"title":"Cafe\u0301","year":2027,"pages":100}},
                    {"case_id":"S02","candidate":{"title":"A","year":2027,"pages":100},
                     "evidence":{"title":"A","year":None,"pages":101}},
                    {"case_id":"S03","candidate":{"title":"A","year":None,"pages":100},
                     "evidence":{"title":"A","year":2027,"pages":100}}]
        self.spec=model_spec(model_id="fixture/A",revision="a"*40,tokenizer_id="fixture/T",
               tokenizer_revision="b"*40,settings={"decoding":"greedy","max_new_tokens":80,"temperature":0,"seed":None},
               verification=VERSION_PIN)
        self.manifest=self.make()
    def tearDown(self):
        self.tmp.cleanup()
    def make(self, *, status="fixture", models=None, commit="c"*40):
        return prepare_manifest(dataset_id="synthetic/fixture",dataset_status=status,cases=self.cases,
            models=models or [self.spec],source_commit=commit,created_utc="2027-01-01T00:00:00Z",
            run_id="bvl-20270101T000000Z-0123456789ab")
    def test_manifest_exact_hashes_pins_and_utc(self):
        m=self.manifest
        self.assertEqual(m["dataset"]["sha256_canonical_input"],hashlib.sha256(canonical_bytes(self.cases)).hexdigest())
        self.assertEqual(m["protocol"]["prompt_template_sha256"],text_hash(PROMPT_TEMPLATE))
        self.assertEqual(m["protocol"]["prompt_sha256_by_case"]["S01"],text_hash(render_prompt(self.cases[0])))
        self.assertEqual(m["source_commit"],"c"*40)
        self.assertEqual(m["models"][0]["revision"],"a"*40)
        self.assertEqual(m["created_utc"],"2027-01-01T00:00:00Z")
    def test_dry_run_no_calls_no_writes(self):
        fake=Fake()
        r=run_batch(manifest=self.manifest,cases=self.cases,run_dir=self.run_dir,adapter=fake)
        self.assertEqual(r["requests"],3);self.assertEqual(r["status"],"dry_run")
        self.assertEqual(fake.calls,[]);self.assertFalse(self.run_dir.exists());self.assertFalse(r["publishable"])
    def test_draft_and_unknown_historical_no_execution(self):
        for status in ("draft","reviewed_frozen","historical_unknown"):
            m=self.make(status=status)
            self.assertEqual(run_batch(manifest=m,cases=self.cases)["status"],"dry_run")
            with self.assertRaisesRegex(ValueError,"fixture_execution"):run_batch(manifest=m,cases=self.cases,execute=True,run_dir=self.run_dir,adapter=Fake())
        unknown=model_spec(model_id="fixture/Unknown")
        m=self.make(status="historical_unknown",models=[unknown],commit=None)
        self.assertIsNone(m["models"][0]["revision"])
        self.assertIsNone(m["models"][0]["settings"])
        self.assertIsNone(m["source_commit"])
    def test_pins_require_fixture_adapter(self):
        with self.assertRaisesRegex(ValueError,"fixture_adapter_required"):run_batch(manifest=self.manifest,cases=self.cases,execute=True,run_dir=self.run_dir,adapter=lambda **kwargs:"MATCH")
        m=self.make(models=[model_spec(model_id="fixture/Unknown")])
        with self.assertRaisesRegex(ValueError,"verified_fixture_pin_required"):run_batch(manifest=m,cases=self.cases,execute=True,run_dir=self.run_dir,adapter=Fake())
        m=self.make(commit=None)
        with self.assertRaisesRegex(ValueError,"pinned_source_commit_required"):run_batch(manifest=m,cases=self.cases,execute=True,run_dir=self.run_dir,adapter=Fake())
    def test_resume_without_duplicate_calls(self):
        fake=Fake(mutate=True)
        first=run_batch(manifest=self.manifest,cases=self.cases,execute=True,run_dir=self.run_dir,adapter=fake,max_requests=1)
        self.assertEqual(first["status"],"partial_unscored");self.assertIsNone(first["metrics"])
        self.assertEqual(len(fake.calls),1)
        self.assertEqual(self.manifest["models"][0]["settings"]["max_new_tokens"],80)
        second=run_batch(manifest=self.manifest,cases=self.cases,execute=True,run_dir=self.run_dir,adapter=fake)
        self.assertEqual(second["status"],"complete"); self.assertEqual(len(fake.calls),3)
        self.assertEqual(len({r[2] for r in fake.calls}),3)
        self.assertFalse(second["publishable"]);self.assertIsNotNone(second["metrics"])
        third=run_batch(manifest=self.manifest,cases=self.cases,execute=True,run_dir=self.run_dir,adapter=fake)
        self.assertEqual(second,third);self.assertEqual(len(fake.calls),3)
        self.assertTrue((self.run_dir/"summary.private.json").exists())
        if os.name=="posix":
            self.assertEqual(os.stat(self.run_dir).st_mode&0o777,0o700)
            self.assertEqual(os.stat(self.run_dir/"checkpoint.json").st_mode&0o777,0o600)
    def test_failure_remains_unscored_no_secret_body_or_retry(self):
        fake=Fake(fail="S02")
        first=run_batch(manifest=self.manifest,cases=self.cases,execute=True,run_dir=self.run_dir,adapter=fake)
        self.assertEqual(first["counts"]["failed"],1);self.assertIsNone(first["metrics"])
        self.assertEqual([r[1] for r in fake.calls],["S01","S02"])
        self.assertNotIn("private secret",(self.run_dir/"checkpoint.json").read_text())
        next_fake=Fake()
        second=run_batch(manifest=self.manifest,cases=self.cases,execute=True,run_dir=self.run_dir,adapter=next_fake)
        self.assertEqual([r[1] for r in next_fake.calls],["S03"])
        self.assertEqual(second["status"],"partial_unscored");self.assertIsNone(second["metrics"])
    def test_interruption_inflight_is_uncertain_not_retried(self):
        fake=Fake(interrupt="S02")
        with self.assertRaises(KeyboardInterrupt):run_batch(manifest=self.manifest,cases=self.cases,execute=True,run_dir=self.run_dir,adapter=fake)
        next_fake=Fake()
        r=run_batch(manifest=self.manifest,cases=self.cases,execute=True,run_dir=self.run_dir,adapter=next_fake)
        self.assertEqual([x[1] for x in next_fake.calls],["S03"])
        self.assertEqual(r["counts"]["uncertain"],1);self.assertIsNone(r["metrics"])
    def test_invalid_response_not_failure(self):
        r=run_batch(manifest=self.manifest,cases=self.cases,execute=True,run_dir=self.run_dir,adapter=Fake(invalid="S02"))
        self.assertEqual(r["status"],"complete");self.assertEqual(r["counts"]["invalid"],1)
        self.assertEqual(r["metrics"]["models"][0]["invalid"],1)
        self.assertEqual(r["metrics"]["models"][0]["incorrect_valid"],1)
    def test_raw_fixture_text_is_not_persisted_in_any_run_artifact(self):
        marker = "SYNTHETIC-UNVALIDATED-RESPONSE-MARKER"
        class RawFixture:
            fixture_only = True
            def __call__(self, *, model_spec, case_id, prompt, request_id):
                return marker if case_id == "S02" else json.dumps(
                    {"case_id": case_id, "label": "MATCH", "confidence": 0.7})
        result = run_batch(manifest=self.manifest, cases=self.cases, execute=True,
                           run_dir=self.run_dir, adapter=RawFixture())
        self.assertEqual(result["status"], "complete")
        self.assertFalse(result["publishable"])
        checkpoint = json.loads((self.run_dir / "checkpoint.json").read_text(encoding="utf-8"))
        invalid = next(job for job in checkpoint["requests"] if job["case_id"] == "S02")
        self.assertEqual((invalid["status"], invalid["label"], invalid["confidence"]),
                         ("invalid", None, None))
        self.assertEqual({p.name for p in self.run_dir.iterdir()},
                         {"manifest.json", "checkpoint.json", "summary.private.json"})
        for artifact in self.run_dir.iterdir():
            self.assertNotIn(marker, artifact.read_text(encoding="utf-8"))

    def test_tampered_manifest_and_dataset_rejected(self):
        changed=copy.deepcopy(self.cases);changed[0]["candidate"]["title"]="Modified"
        with self.assertRaisesRegex(ValueError,"manifest_mismatch"):run_batch(manifest=self.manifest,cases=changed)
        m=copy.deepcopy(self.manifest);m["protocol"]["metrics_version"]="invented"
        with self.assertRaisesRegex(ValueError,"manifest_mismatch"):run_batch(manifest=m,cases=self.cases)
        fake=Fake();run_batch(manifest=self.manifest,cases=self.cases,execute=True,run_dir=self.run_dir,adapter=fake,max_requests=1)
        checkpoint=self.run_dir/"checkpoint.json"; cp=json.loads(checkpoint.read_text());cp["requests"][0]["confidence"]=99
        checkpoint.write_text(json.dumps(cp))
        with self.assertRaisesRegex(ValueError,"invalid_confidence"):run_batch(manifest=self.manifest,cases=self.cases,execute=True,run_dir=self.run_dir,adapter=fake)
        self.assertEqual(len(fake.calls),1)
    def test_flat_draft_adapter_private_key_rejected(self):
        flat={"id":"P1-001","candidate_title":"Café","candidate_year":"02027","candidate_pages":"100",
              "evidence_title":"Cafe\u0301","evidence_year":"-","evidence_pages":"100"}
        cases=adapt_flat_draft([flat],expected_count=1)
        self.assertEqual(cases[0]["candidate"]["year"],"02027")
        self.assertIsNone(cases[0]["evidence"]["year"])
        with self.assertRaisesRegex(ValueError,"invalid_flat_draft_fields"):adapt_flat_draft([{**flat,"gold":"MATCH"}])
        with self.assertRaisesRegex(ValueError,"flat_draft_count_mismatch"):adapt_flat_draft([flat],expected_count=150)
    def test_two_model_fixture_ids_deterministic_and_distinct(self):
        second=model_spec(**{**self.spec,"model_id":"fixture/B","revision":"d"*40})
        m=self.make(models=[self.spec,second])
        fake=Fake();r=run_batch(manifest=m,cases=self.cases,execute=True,run_dir=self.run_dir,adapter=fake)
        self.assertEqual(len(fake.calls),6);self.assertEqual(len({x[2] for x in fake.calls}),6)
        self.assertEqual(r["metrics"]["pairwise"][0]["valid_common"],3)
    def test_private_directory_and_lock(self):
        self.run_dir.mkdir(mode=0o700)
        (self.run_dir/".run-lock").write_text("synthetic locked")
        with self.assertRaises(FileExistsError):
            run_batch(manifest=self.manifest,cases=self.cases,execute=True,run_dir=self.run_dir,adapter=Fake())
if __name__=="__main__":unittest.main(verbosity=2)
