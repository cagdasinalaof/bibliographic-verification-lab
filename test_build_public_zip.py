import contextlib
import io
import hashlib
import json
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path

from scripts.build_public_zip import build

class PublicZipTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.git("init", "-q")
        self.git("config", "user.name", "Synthetic Test Fixture")
        self.git("config", "user.email", "fixture@example.invalid")
        (self.repo / "README.md").write_bytes(b"public fictional content\n")
        (self.repo / "sample.py").write_bytes(b"print('synthetic fixture')\n")
        self.git("add", "README.md", "sample.py")
        self.git("commit", "-qm", "Local synthetic archive fixture")
        self.commit=self.git("rev-parse","HEAD").decode().strip()
        self.allowed=self.root / "allowlist.json"
        self.allowed.write_text(json.dumps(["README.md","sample.py"]),encoding="utf-8")
    def tearDown(self):
        self.temp.cleanup()
    def git(self,*args):
        return subprocess.check_output(["git","-C",str(self.repo),*args],timeout=15)
    def run_build(self, out, commit=None):
        with contextlib.redirect_stdout(io.StringIO()):
            build(self.repo,commit or self.commit,self.allowed,out)
    def test_exact_reproducible_archive_and_ignores_untracked_files(self):
        (self.repo / "untracked-private-fixture.txt").write_text("synthetic marker",encoding="utf-8")
        (self.repo / "sample.py").write_bytes(b"uncommitted synthetic marker")
        first,second=self.root/"one",self.root/"two"
        self.run_build(first);self.run_build(second)
        for name in ("bvl-public-source.zip","bvl-source-manifest.json","SHA256SUMS.txt"):
            self.assertEqual((first/name).read_bytes(),(second/name).read_bytes())
        with zipfile.ZipFile(first/"bvl-public-source.zip") as z:
            self.assertEqual(z.namelist(),["README.md","sample.py"])
            self.assertEqual(z.read("sample.py"),b"print('synthetic fixture')\n")
        manifest=json.loads((first/"bvl-source-manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["commit"],self.commit)
        expected_names = ("bvl-public-source.zip", "bvl-source-manifest.json")
        sums_text = (first / "SHA256SUMS.txt").read_text(encoding="ascii")
        self.assertEqual(sums_text, "".join(
            f"{hashlib.sha256((first / name).read_bytes()).hexdigest()}  {name}\n"
            for name in expected_names))
        with zipfile.ZipFile(first / "bvl-public-source.zip") as z:
            entries = manifest["files"]
            self.assertEqual([entry["path"] for entry in entries], z.namelist())
            for entry in entries:
                data = z.read(entry["path"])
                self.assertEqual(entry["size"], len(data))
                self.assertEqual(entry["sha256"], hashlib.sha256(data).hexdigest())
    def test_rejects_unreviewed_or_missing_paths(self):
        for names in (["README.md"],["README.md","sample.py","extra.txt"],
                      ["README.md","sample.py","../outside"],["README.md","sample.py","sample.py"]):
            with self.subTest(names=names):
                self.allowed.write_text(json.dumps(names),encoding="utf-8")
                out=self.root/"invalid"
                with self.assertRaises(ValueError): self.run_build(out)
                self.assertFalse(out.exists())
    def test_requires_full_commit(self):
        with self.assertRaisesRegex(ValueError,"full immutable commit"):
            self.run_build(self.root/"invalid","HEAD")
    def test_rejects_unreviewed_git_mode(self):
        self.git("update-index","--chmod=+x","sample.py")
        self.git("commit","-qm","Local synthetic mode fixture")
        self.commit=self.git("rev-parse","HEAD").decode().strip()
        with self.assertRaisesRegex(ValueError,"unreviewed tree mode"):
            self.run_build(self.root/"invalid")
if __name__=="__main__":
    unittest.main()
