"""Offline tests for platform release staging. Network and credentials are not used."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from scripts import sync_platform_release as sync

COMMIT = "a" * 40
ARCHIVE = "b" * 64
TAG = "v0.1.0-beta.3"
ROOT = Path(__file__).resolve().parent


def fixture():
    data = {n: b"reviewed fixture\n" for n in sync.HF_FILES}
    data["README.md"] = b"# Public research\n"
    data["benchmark_core.py"] = (ROOT / "benchmark_core.py").read_bytes()
    return data


class TestPublicSync(unittest.TestCase):
    def test_public_only_staging(self):
        data = fixture()
        data["private-human-subjects.csv"] = b"private"
        data[".env"] = b"private"
        data["gateway/worker.mjs"] = b"not live Space source"
        targets = sync.stage_targets(data, TAG, COMMIT, ARCHIVE)
        hf = targets["hf"]
        self.assertNotIn("README.md", hf) # preserve Space SDK config
        self.assertNotIn(".gitattributes", hf)
        self.assertNotIn(".env", hf)
        self.assertNotIn("private-human-subjects.csv", hf)
        self.assertNotIn("gateway/worker.mjs", hf)
        self.assertEqual(hf["BVL-RESEARCH.md"], data["README.md"])
        self.assertEqual(set(targets["dataset"]), set(sync.DATA_FILES) | {sync.MARKER})
        rows = json.loads(targets["dataset"]["cases.json"])
        self.assertEqual(len(rows), 24)
        self.assertEqual(rows[0]["id"], "D01")
        self.assertEqual(rows[-1]["id"], "D24")
        self.assertIn(b"does not call models", targets["studio"]["index.html"])
        self.assertNotIn("app.py", targets["studio"])
        for target, files in targets.items():
            marker = json.loads(files[sync.MARKER])
            self.assertEqual(marker["files"], {n: sync.sha(v) for n, v in files.items() if n != sync.MARKER})
            self.assertEqual(marker["archive_sha256"], ARCHIVE)

    def test_literal_guard_rejects_nonpublic_study_and_executable_expression(self):
        source = fixture()["benchmark_core.py"]
        with self.assertRaises(ValueError):
            sync.literals(source.replace(b"public-synthetic-v1.0", b"private-study-v1.0"))
        with self.assertRaises(ValueError):
            sync.literals(source.replace(b"CASES = [", b"CASES = []\nCASES = ["))
        with self.assertRaises((ValueError, SyntaxError)):
            sync.literals(source.replace(b"DATASET_VERSION = 'public-synthetic-v1.0'",
                                         b"DATASET_VERSION = str('public-synthetic-v1.0')"))
        with self.assertRaises(ValueError):
            sync.literals(source.replace(b"'D01','Exact match'", b"'D00','Exact match'"))

    def test_globe_all_or_nothing(self):
        data = fixture()
        data[sync.GLOBE_FILES[0]] = b"reviewed"
        with self.assertRaises(ValueError):
            sync.available_hf(data)
        data.update({n: b"reviewed" for n in sync.GLOBE_FILES})
        self.assertTrue(set(sync.GLOBE_FILES).issubset(sync.available_hf(data)))

    def test_discovery_all_or_nothing_and_history_compatibility(self):
        data = fixture()
        self.assertFalse(set(sync.DISCOVERY_FILES) & set(sync.available_hf(data)))
        data[sync.DISCOVERY_FILES[0]] = b"reviewed"
        with self.assertRaises(ValueError): sync.available_hf(data)
        data.update({n: b"reviewed" for n in sync.DISCOVERY_FILES})
        self.assertTrue(set(sync.DISCOVERY_FILES).issubset(sync.available_hf(data)))
        for include_globe in (False, True):
            if include_globe: data.update({n: b"reviewed" for n in sync.GLOBE_FILES})
            targets = sync.stage_targets(data, TAG, COMMIT, ARCHIVE)
            self.assertTrue(set(sync.DISCOVERY_FILES).issubset(targets['hf']))
            self.assertFalse(set(sync.DISCOVERY_FILES) & set(targets['dataset']))
            self.assertFalse(set(sync.DISCOVERY_FILES) & set(targets['studio']))
            with tempfile.TemporaryDirectory() as d:
                stage=Path(d)/'stage';sync.write_stage(targets,stage)
                self.assertEqual(sync.verify_stage(stage/'hf','hf',TAG,COMMIT,ARCHIVE)['tag'],TAG)

    def test_stage_tamper_and_wrong_identity(self):
        targets = sync.stage_targets(fixture(), TAG, COMMIT, ARCHIVE)
        with tempfile.TemporaryDirectory() as d:
            stage = Path(d) / "stage"
            sync.write_stage(targets, stage)
            s = stage / "dataset"
            self.assertEqual(sync.verify_stage(s, "dataset", TAG, COMMIT, ARCHIVE)["tag"], TAG)
            with self.assertRaises(ValueError):
                sync.verify_stage(s, "dataset", TAG, "c" * 40, ARCHIVE)
            (s / "cases.csv").write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                sync.verify_stage(s, "dataset", TAG, COMMIT, ARCHIVE)
            (s / "cases.csv").write_bytes(targets["dataset"]["cases.csv"])
            (s / "extra.txt").write_bytes(b"unreviewed")
            with self.assertRaises(ValueError):
                sync.verify_stage(s, "dataset", TAG, COMMIT, ARCHIVE)

    def test_remote_guard_initial_drift_stale_release(self):
        targets = sync.stage_targets(fixture(), TAG, COMMIT, ARCHIVE)
        with tempfile.TemporaryDirectory() as d:
            stage = Path(d) / "stage"
            sync.write_stage(targets, stage)
            r = stage / "dataset"
            marker = sync.verify_stage(r, "dataset", TAG, COMMIT, ARCHIVE)
            head = "d" * 40
            sync.check_remote(r, marker, head, "")
            (r / sync.MARKER).unlink()
            with self.assertRaises(ValueError):
                sync.check_remote(r, marker, head, "e" * 40)
            sync.check_remote(r, marker, head, head)
            (r / sync.MARKER).write_bytes(sync.json_bytes(marker))
            older = dict(marker, tag="v0.1.0-beta.2")
            with self.assertRaises(ValueError):
                sync.check_remote(r, older, head, head)
            same_tag_different_commit = dict(marker, commit="e" * 40)
            with self.assertRaises(ValueError):
                sync.check_remote(r, same_tag_different_commit, head, head)
            (r / "cases.json").write_bytes(b"drift")
            with self.assertRaises(ValueError):
                sync.check_remote(r, marker, head, head)

    def test_known_remote_only(self):
        self.assertEqual(sync.target_url("hf", "cagdasinal/bibliographic-verification-demo")[1], "huggingface.co")
        self.assertEqual(sync.target_url("dataset", "cagdasinal/bibliographic-verification-lab")[0],
                         "https://www.modelscope.cn/datasets/cagdasinal/bibliographic-verification-lab.git")
        for target, bad in [("hf", "other/repo"), ("dataset", "other/repo"),
                            ("studio", "cagdasinal/../other"), ("studio", "https://example.com"),
                            ("dataset", "cagdasinal/foo?token=xx")]:
            with self.assertRaises(ValueError):
                sync.target_url(target, bad)

    def test_archive_checksums_and_paths(self):
        with tempfile.TemporaryDirectory() as d:
            directory = Path(d)
            payloads = {"scripts/reviewed-tree.json": b'["scripts/reviewed-tree.json","readme.txt"]\n',
                        "readme.txt": b"test\n"}
            entries = []
            for name, data in payloads.items():
                entries.append({"path": name, "mode": "100644", "size": len(data), "sha256": sync.sha(data),
                    "git_blob": hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()})
            source = directory / "bvl-public-source.zip"
            with zipfile.ZipFile(source, "w") as z:
                for name, contents in payloads.items():
                    i = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
                    i.create_system = 3
                    i.external_attr = 0o100644 << 16
                    z.writestr(i, contents)
            manifest = directory / "bvl-source-manifest.json"
            manifest.write_bytes(sync.json_bytes({"schema": "bvl-public-source-v1", "commit": COMMIT, "files": entries}))
            sums = directory / "SHA256SUMS.txt"
            def update_sums():
                sums.write_text(f"{sync.sha(source.read_bytes())}  {source.name}\n{sync.sha(manifest.read_bytes())}  {manifest.name}\n", encoding="ascii")
            update_sums()
            self.assertEqual(sync.parse_archive(directory, COMMIT)[0], payloads)
            with self.assertRaises(ValueError):
                sync.parse_archive(directory, "c" * 40)
            sums.write_bytes(b"tamper")
            with self.assertRaises(ValueError):
                sync.parse_archive(directory, COMMIT)
            entries[1]["path"] = "../unreviewed"
            manifest.write_bytes(sync.json_bytes({"schema": "bvl-public-source-v1", "commit": COMMIT, "files": entries}))
            update_sums()
            with self.assertRaises(ValueError):
                sync.parse_archive(directory, COMMIT)


if __name__ == "__main__":
    unittest.main()
