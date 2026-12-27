"""Build a deterministic public source artifact from an exact reviewed Git commit."""
import argparse
import hashlib
import json
import re
import subprocess
import zipfile
from pathlib import Path, PurePosixPath

MAX_FILE = 8 * 1024 * 1024
MAX_TOTAL = 24 * 1024 * 1024
HEX = re.compile(r"[0-9a-f]{40}")
PATH = re.compile(r"[A-Za-z0-9._/-]{1,180}")

def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], timeout=30)

def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()

def build(repo, commit, allowed, dest):
    if not HEX.fullmatch(commit):
        raise ValueError("full immutable commit required")
    if git(repo, "rev-parse", commit+"^{commit}").decode("ascii").strip() != commit:
        raise ValueError("commit mismatch")
    names = json.loads(allowed.read_text(encoding="utf-8"))
    if not isinstance(names, list) or not names or len(names) != len(set(names)):
        raise ValueError("invalid reviewed path list")
    for path in names:
        if not isinstance(path, str) or not PATH.fullmatch(path):
            raise ValueError("invalid path")
        p = PurePosixPath(path)
        if p.is_absolute() or ".." in p.parts or str(p) != path:
            raise ValueError("unsafe path")
    tracked = {}
    for raw in git(repo, "ls-tree", "-rz", "--full-tree", commit).split(b"\0"):
        if not raw:
            continue
        header, path = raw.split(b"\t", 1)
        mode, kind, blob = header.decode("ascii").split()
        path = path.decode("ascii")
        if mode != "100644" or kind != "blob" or path in tracked or not HEX.fullmatch(blob):
            raise ValueError("unreviewed tree mode or duplicate")
        tracked[path] = blob
    if set(tracked) != set(names):
        raise ValueError("reviewed allowlist does not exactly match committed tree")
    entries = []
    payloads = []
    total = 0
    for path in sorted(names):
        blob = tracked[path]
        size = int(git(repo, "cat-file", "-s", blob))
        if size > MAX_FILE or total + size > MAX_TOTAL:
            raise ValueError("source size exceeds reviewed limit")
        data = git(repo, "cat-file", "blob", blob)
        if len(data) != size:
            raise ValueError("blob size mismatch")
        total += size
        entries.append({"path": path, "mode": "100644", "git_blob": blob,
                        "size": size, "sha256": hash_bytes(data)})
        payloads.append((path,data))
    dest.mkdir(parents=True, exist_ok=False)
    archive = dest / "bvl-public-source.zip"
    manifest = dest / "bvl-source-manifest.json"
    sums = dest / "SHA256SUMS.txt"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as z:
        for path,data in payloads:
            info=zipfile.ZipInfo(path, (1980,1,1,0,0,0))
            info.create_system=3
            info.external_attr=0o100644<<16
            z.writestr(info,data)
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None or z.namelist()!=sorted(names):
            raise ValueError("archive verification failed")
        for entry in entries:
            if hash_bytes(z.read(entry["path"])) != entry["sha256"]:
                raise ValueError("archive content mismatch")
    manifest.write_bytes((json.dumps({"schema":"bvl-public-source-v1","commit":commit,
                                      "files":entries},sort_keys=True,indent=2)+"\n").encode("utf-8"))
    sums.write_bytes("".join(f"{hash_bytes(p.read_bytes())}  {p.name}\n"
                             for p in (archive,manifest)).encode("ascii"))
    print("Verified exact public tree:",commit,len(entries),"files",total,"bytes")
    print(sums.read_text(encoding="ascii"),end="")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--commit",required=True)
    p.add_argument("--allowlist",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    build(a.repo,a.commit,a.allowlist,a.output)

if __name__=="__main__":
    main()
