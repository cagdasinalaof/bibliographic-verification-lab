"""Stage and promote reviewed, signed BVL releases without copying private data.

The validation job cryptographically verifies the published archive separately.
This program never executes project source, never creates remote repositories,
never deletes remote files, and accepts credentials only for a fixed host.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import html
import io
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

REPO = "cagdasinalaof/bibliographic-verification-lab"
HF_REMOTE = "https://huggingface.co/spaces/cagdasinal/bibliographic-verification-demo"
HF_FILES = (
    "BRAND-ASSETS-PROVENANCE.md", "GATEWAY-RELEASE-NOTES.md", "RELEASE-NOTES.md",
    "academic_design.css", "access_forms.py", "analytics_client.js",
    "analytics_consent.css", "analytics_consent.js", "analytics_consent.py",
    "app.py", "benchmark_core.py", "benchmark_v2.py", "bvl-credit.css",
    "bvl-decision-scrutiny-infographic.webp", "bvl-logo.css", "bvl-logo.svg",
    "bvl-research-infographic.webp", "bvl_brand.py", "bvl_credit.py",
    "evidence_network.css", "evidence_network.py", "gateway_client.py",
    "globe_geometry.py", "llms-full.txt", "llms.txt", "locales.py",
    "overview.html", "provider_catalog.py", "provider_catalog_data.json",
    "public-results.csv", "public-results.json", "public_discovery.py",
    "public_metadata.js", "requirements.txt", "rss.xml", "sitemap.xml",
    "LICENSE",
)
# This optional group is all-or-nothing. The Globe integration PR may introduce it.
GLOBE_FILES = (
    "bvl_globe.py", "inal_globe/globe.js", "inal_globe/globe.css",
    "inal_globe/d3-array.min.js", "inal_globe/d3-geo.min.js",
    "inal_globe/topojson-client.min.js", "inal_globe/world-atlas.js",
    "inal_globe/LICENSE-d3-array.txt", "inal_globe/LICENSE-d3-geo.txt",
    "inal_globe/LICENSE-topojson-client.txt", "inal_globe/LICENSE-world-atlas.txt",
    "inal_globe/NOTICE.md",
)
# Root discovery additions are optional for historical reviewed releases,
# but a new release must carry the entire coherent group or none at all.
DISCOVERY_FILES = ("ard.json", "robots.txt", "public-agent-skill.md",
                   "google67f2ede182915497.html")
DATA_FILES = ("README.md", "LICENSE", "cases.csv", "cases.json")
STUDIO_FILES = ("index.html", "LICENSE", "cases.json", "BVL-RESEARCH.md")
MARKER = "BVL-SYNC.json"
SHA = re.compile(r"[0-9a-f]{40}")
DIGEST = re.compile(r"[0-9a-f]{64}")
TAG = re.compile(r"v([0-9]+)\.([0-9]+)\.([0-9]+)(?:-(alpha|beta|rc)\.([0-9]+))?")
NAME = re.compile(r"[A-Za-z0-9._/-]{1,180}")
SLUG = re.compile(r"cagdasinal/[A-Za-z0-9][A-Za-z0-9._-]{0,79}")
MAX_FILE = 8 * 1024 * 1024
MAX_TOTAL = 24 * 1024 * 1024


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def safe_path(name):
    require(isinstance(name, str) and NAME.fullmatch(name), "Invalid path")
    p = PurePosixPath(name)
    require(not p.is_absolute() and ".." not in p.parts and str(p) == name, "Unsafe path")
    return name


def unique_pairs(pairs):
    d = {}
    for k, v in pairs:
        require(k not in d, "Duplicate JSON key")
        d[k] = v
    return d


def parse_json(data):
    return json.loads(data, object_pairs_hook=unique_pairs)


def read_bounded(path, limit=MAX_FILE):
    require(path.is_file() and not path.is_symlink(), "Unexpected file type")
    require(0 < path.stat().st_size <= limit, "Unexpected file size")
    return path.read_bytes()


def parse_archive(directory, commit):
    require(SHA.fullmatch(commit), "Immutable source commit required")
    source = read_bounded(directory / "bvl-public-source.zip", MAX_TOTAL + 128_000)
    manifest_raw = read_bounded(directory / "bvl-source-manifest.json", 512_000)
    sums = read_bounded(directory / "SHA256SUMS.txt", 1024)
    expected = (f"{sha(source)}  bvl-public-source.zip\n{sha(manifest_raw)}  bvl-source-manifest.json\n").encode("ascii")
    require(sums == expected, "Release checksum mismatch")
    manifest = parse_json(manifest_raw)
    require(set(manifest) == {"schema", "commit", "files"} and
            manifest["schema"] == "bvl-public-source-v1" and manifest["commit"] == commit,
            "Source manifest identity mismatch")
    require(isinstance(manifest["files"], list) and 1 <= len(manifest["files"]) <= 1000,
            "Source manifest count mismatch")
    entries = {}
    total = 0
    for entry in manifest["files"]:
        require(isinstance(entry, dict) and set(entry) == {"path", "mode", "git_blob", "size", "sha256"},
                "Unexpected source manifest entry")
        path = safe_path(entry["path"])
        require(path not in entries and entry["mode"] == "100644" and SHA.fullmatch(entry["git_blob"])
                and DIGEST.fullmatch(entry["sha256"]) and type(entry["size"]) is int
                and 0 <= entry["size"] <= MAX_FILE, "Invalid source entry")
        entries[path] = entry
        total += entry["size"]
    require(total <= MAX_TOTAL, "Archive size exceeds bound")
    payloads = {}
    with zipfile.ZipFile(io.BytesIO(source)) as z:
        infos = z.infolist()
        require(len(infos) == len(entries) and {i.filename for i in infos} == set(entries),
                "Archive and manifest differ")
        for i in infos:
            e = entries[i.filename]
            require(i.file_size == e["size"] and i.compress_type == zipfile.ZIP_STORED and
                    i.external_attr >> 16 == 0o100644, "Unexpected ZIP entry attributes")
            data = z.read(i)
            require(sha(data) == e["sha256"], "Archive entry digest mismatch")
            blob = hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()
            require(blob == e["git_blob"], "Source Git blob digest mismatch")
            payloads[i.filename] = data
    # The manifest itself is reviewed as part of the exact signed Git tree.
    reviewed = parse_json(payloads["scripts/reviewed-tree.json"])
    require(isinstance(reviewed, list) and len(reviewed) == len(set(reviewed)) and
            set(reviewed) == set(entries), "Reviewed tree does not match archive")
    return payloads, sha(source)


def literals(source):
    tree = ast.parse(source.decode("utf-8"))
    values = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            key = stmt.targets[0].id
            if key in {"CASES", "DATASET_VERSION", "RULE"}:
                require(key not in values, "Duplicate public dataset definition")
                values[key] = ast.literal_eval(stmt.value)
    require(set(values) == {"CASES", "DATASET_VERSION", "RULE"}, "Public dataset literals missing")
    require(values["DATASET_VERSION"] == "public-synthetic-v1.0", "New dataset needs explicit review")
    rows = values["CASES"]
    require(isinstance(rows, list) and len(rows) == 24, "Only the 24 published demo cases are permitted")

    def reference(a, b):
        def parse(s):
            fields = [x.strip() for x in s.split(";")]
            require(len(fields) == 3, "Invalid fictional record")
            title, year, pages = fields
            return [None if title == "-" else " ".join(title.split()).casefold(),
                    None if year == "-" else int(year), None if pages == "-" else int(pages)]
        x, y = parse(a), parse(b)
        if any(a is not None and b is not None and a != b for a, b in zip(x, y)):
            return "CONFLICT"
        return "REVIEW" if any(x is None for x in x + y) else "MATCH"

    result = []
    for i, row in enumerate(rows, 1):
        require(isinstance(row, tuple) and len(row) == 5 and all(isinstance(x, str) and
                0 < len(x) <= 180 and not any(ord(c) < 32 for c in x) for x in row),
                "Invalid public case row")
        ident, category, candidate, evidence, label = row
        require(ident == f"D{i:02d}" and label == reference(candidate, evidence), "Public case label mismatch")
        # Formula injection protection for the spreadsheet export.
        require(not any(x.lstrip().startswith(("=", "+", "@")) or
                        (x.lstrip().startswith("-") and not x.lstrip().startswith("-;")) for x in row),
                "Invalid spreadsheet cell")
        result.append(dict(zip(("id", "category", "candidate", "evidence", "reference"), row)))
    require(isinstance(values["RULE"], str) and 0 < len(values["RULE"]) < 2000, "Invalid public rule")
    return result, values["DATASET_VERSION"], values["RULE"]


def available_hf(payloads):
    require(set(HF_FILES).issubset(payloads) and "README.md" in payloads, "Missing required HF runtime source")
    present = set(GLOBE_FILES).intersection(payloads)
    require(not present or present == set(GLOBE_FILES), "Incomplete reviewed globe component")
    discovery = set(DISCOVERY_FILES).intersection(payloads)
    require(not discovery or discovery == set(DISCOVERY_FILES), "Incomplete reviewed discovery component")
    result = {n: payloads[n] for n in HF_FILES + (GLOBE_FILES if present else ()) + (DISCOVERY_FILES if discovery else ())}
    # Preserve Space README configuration (sdk/runtime/port) and .gitattributes.
    result["BVL-RESEARCH.md"] = payloads["README.md"]
    return result


def stage_targets(payloads, tag, commit, archive_sha):
    require(TAG.fullmatch(tag), "Invalid release tag")
    rows, version, rule = literals(payloads["benchmark_core.py"])
    data = json_bytes(rows)
    sio = io.StringIO(newline="")
    w = csv.DictWriter(sio, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    link = f"https://github.com/{REPO}/tree/{commit}"
    card = (
        "# Bibliographic Verification Lab — public synthetic demo cases\n\n"
        "This is a release-linked export of the 24 already public, fictional catalogue cases "
        "from the MIT-licensed BVL demo source. Not the proposed 150-case study dataset; "
        "no participant data, private labels, real catalogue records, raw model responses or API keys.\n\n"
        f"Dataset version: {version}. Source release: [{tag}]({link}).\n\n"
        "## Method\n\n" + rule + "\n\n"
        "All reference labels are public; these cases are educational fixtures, not a held-out benchmark. "
        "Do not report them as novel scientific findings or a confirmed model ranking.\n\n"
        "## Files\n\n- cases.csv: public example fixture and reference label.\n"
        "- cases.json: equivalent UTF-8 JSON rows.\n"
        "- LICENSE: carried over from the reviewed source.\n"
        "- BVL-SYNC.json: source commit and SHA-256 integrity record.\n\n"
        "项目仅包含 24 个公开的虚构书目示例，不包含个人数据或未公布的研究资料。\n"
    ).encode("utf-8")
    table = "".join("<tr>" + "".join(f"<td>{html.escape(row[k])}</td>" for k in row) + "</tr>" for row in rows)
    # Static, dependency-free companion (not a ModelScope inference port).
    index = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
        'content="width=device-width,initial-scale=1"><title>BVL — public synthetic explorer</title>'
        '<style>body{font-family:system-ui;background:#101823;color:#eef2f5;max-width:1100px;margin:auto;padding:2rem}'
        'a{color:#8ed7ed}table{border-collapse:collapse;width:100%}td,th{padding:.5rem;border:1px solid #566474}'
        'th{color:#e4c183}small{color:#b9c4ce}div{overflow:auto}</style>'
        '<h1>Bibliographic Verification Lab</h1><p>Public synthetic case explorer • 书目验证实验室</p>'
        '<p>This static companion shows 24 published fictional examples and their deterministic references. '
        'It does not call models, use credits or run the Hugging Face ZeroGPU app.</p>'
        f'<p>Release: <a href="{link}">{html.escape(tag)}</a> · <a href="cases.json">JSON cases</a> '
        '· <a href="BVL-RESEARCH.md">Research notes</a> · <a href="LICENSE">MIT licence</a></p>'
        f'<p>{html.escape(rule)}</p><div><table><thead><tr><th>ID</th><th>Category</th><th>Candidate</th>'
        '<th>Evidence</th><th>Reference</th></tr></thead><tbody>' + table + '</tbody></table></div></html>'
    ).encode("utf-8")
    targets = {
        "hf": available_hf(payloads),
        "dataset": {"README.md": card, "LICENSE": payloads["LICENSE"], "cases.json": data,
                    "cases.csv": sio.getvalue().encode("utf-8")},
        "studio": {"index.html": index, "LICENSE": payloads["LICENSE"], "cases.json": data,
                   "BVL-RESEARCH.md": payloads["README.md"]},
    }
    for target, files in targets.items():
        files[MARKER] = json_bytes({
            "schema": "bvl-public-sync-v1", "target": target, "tag": tag,
            "commit": commit, "archive_sha256": archive_sha,
            "files": {n: sha(d) for n, d in files.items()}
        })
    return targets


def write_stage(targets, output):
    output.mkdir(parents=True, exist_ok=False)
    for target, files in targets.items():
        for name, data in files.items():
            p = output / target / safe_path(name)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        print(f"Validated staging: {target}, {len(files)} files")


def verify_stage(folder, target, tag, commit, archive_sha):
    marker = parse_json(read_bounded(folder / MARKER, 64_000))
    require(set(marker) == {"schema", "target", "tag", "commit", "archive_sha256", "files"} and
            marker["schema"] == "bvl-public-sync-v1" and marker["target"] == target and
            marker["tag"] == tag and TAG.fullmatch(tag) and marker["commit"] == commit and SHA.fullmatch(commit)
            and marker["archive_sha256"] == archive_sha and DIGEST.fullmatch(archive_sha),
            "Staging marker identity mismatch")
    actual = set()
    for p in folder.rglob("*"):
        require(not p.is_symlink(), "Symlink in staging")
        if p.is_file():
            actual.add(p.relative_to(folder).as_posix())
        else:
            require(p.is_dir(), "Invalid staging entry")
    files = marker["files"]
    require(isinstance(files, dict) and set(files) | {MARKER} == actual, "Unexpected staged files")
    expected = (set(HF_FILES) | {"BVL-RESEARCH.md"}) if target == "hf" else set(DATA_FILES if target == "dataset" else STUDIO_FILES)
    valid = [expected]
    if target == "hf":
        valid.extend([expected | set(GLOBE_FILES), expected | set(DISCOVERY_FILES),
                      expected | set(GLOBE_FILES) | set(DISCOVERY_FILES)])
    require(set(files) in valid, "Target path allowlist mismatch")
    for n, digest in files.items():
        require(DIGEST.fullmatch(digest) and sha(read_bounded(folder / safe_path(n))) == digest,
                "Staging file digest mismatch")
    return marker


def rank(tag):
    m = TAG.fullmatch(tag)
    require(m, "Invalid version tag")
    return tuple(map(int, m.groups()[:3])) + ({"alpha": 0, "beta": 1, "rc": 2, None: 3}[m[4]], int(m[5] or 0))


def check_remote(remote, marker, remote_sha, first_head):
    require(SHA.fullmatch(remote_sha), "Invalid destination head")
    p = remote / MARKER
    if not p.exists():
        require(SHA.fullmatch(first_head or "") and first_head == remote_sha,
                "First mirror requires exact approved destination HEAD")
        return
    old = parse_json(read_bounded(p, 64_000))
    require(set(old) == set(marker) and old["schema"] == marker["schema"] and old["target"] == marker["target"]
            and SHA.fullmatch(old["commit"]) and DIGEST.fullmatch(old["archive_sha256"]),
            "Unexpected previous mirror marker")
    require(rank(old["tag"]) <= rank(marker["tag"]), "Refusing older release")
    if old["tag"] == marker["tag"]:
        require(old == marker, "Refusing different bytes under the same release tag")
    require(isinstance(old["files"], dict) and set(old["files"]) <= set(marker["files"]),
            "Previously managed path removed; review manually")
    for n, digest in old["files"].items():
        require(DIGEST.fullmatch(digest) and (remote / safe_path(n)).resolve().is_relative_to(remote.resolve())
                and sha(read_bounded(remote / n)) == digest,
                "Destination managed file drift; review manually")


def target_url(target, repo):
    if target == "hf":
        require(repo == "cagdasinal/bibliographic-verification-demo", "Fixed HF target required")
        return HF_REMOTE, "huggingface.co", "cagdasinal", "main"
    require(target in {"dataset", "studio"} and SLUG.fullmatch(repo) and ".." not in repo,
            "Explicit existing ModelScope repository under cagdasinal required")
    return f"https://www.modelscope.cn/{'datasets' if target == 'dataset' else 'studios'}/{repo}.git", "www.modelscope.cn", "oauth2", ""


def git(cwd, env, *args, output=False):
    base = ["git", "-c", "credential.helper=", "-c", "http.followRedirects=false", "-c", "core.autocrlf=false"]
    cmd = base + list(args)
    if output:
        return subprocess.check_output(cmd, cwd=cwd, env=env, timeout=180).decode("utf-8").strip()
    subprocess.run(cmd, cwd=cwd, env=env, timeout=180, check=True)


def deploy(folder, target, tag, commit, archive_sha, repo, first_head):
    marker = verify_stage(folder, target, tag, commit, archive_sha)
    url, host, user, required_branch = target_url(target, repo)
    token = os.environ.get("BVL_SYNC_TOKEN", "")
    require(bool(token) and not any(x in token for x in "\n\r"), "Named repository write credential is missing")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "GH_", "GITHUB_"))}
    env.update({"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_TERMINAL_PROMPT": "0",
                "BVL_SYNC_HOST": host, "BVL_SYNC_USER": user, "LC_ALL": "C"})
    with tempfile.TemporaryDirectory(prefix="bvl-sync-") as td:
        temp = Path(td)
        askpass = temp / "askpass"
        askpass.write_text("#!/usr/bin/env python3\nimport os,re,sys,urllib.parse\n"
                           "prompt=sys.argv[1] if len(sys.argv)==2 else ''\n"
                           "m=re.search(r\"https://[^'\\\" ]+\",prompt)\n"
                           "if not m or urllib.parse.urlsplit(m[0]).hostname!=os.environ['BVL_SYNC_HOST']: sys.exit(1)\n"
                           "if prompt.startswith('Username'): print(os.environ['BVL_SYNC_USER'])\n"
                           "elif prompt.startswith('Password'): print(os.environ['BVL_SYNC_TOKEN'])\n"
                           "else: sys.exit(1)\n", encoding="utf-8")
        askpass.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
        env["GIT_ASKPASS"] = str(askpass)
        # No token in command-line or URL. Explicit existing remote, no create or force.
        repo_dir = temp / "mirror"
        git(temp, env, "clone", "--no-checkout", "--single-branch", "--no-tags", url, str(repo_dir))
        branch = git(repo_dir, env, "symbolic-ref", "--short", "HEAD", output=True)
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,100}", branch) and
                (not required_branch or branch == required_branch), "Unexpected remote default branch")
        remote_sha = git(repo_dir, env, "rev-parse", "HEAD", output=True)
        names = git(repo_dir, env, "ls-tree", "-r", "--name-only", "HEAD", output=True).splitlines()
        require(".lfsconfig" not in names, "Unreviewed custom LFS endpoint")
        git(repo_dir, env, "lfs", "install", "--local")
        git(repo_dir, env, "checkout", "--force", branch)
        check_remote(repo_dir, marker, remote_sha, first_head)
        for n in list(marker["files"]) + [MARKER]:
            dst = repo_dir / safe_path(n)
            require(not dst.is_symlink() and all(not p.is_symlink() for p in dst.parents if p != repo_dir),
                    "Unexpected destination symlink")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(folder / n, dst)
            git(repo_dir, env, "add", "--", n)
        changes = git(repo_dir, env, "diff", "--cached", "--name-only", output=True).splitlines()
        require(set(changes) <= set(marker["files"]) | {MARKER}, "Unapproved destination change")
        if not changes:
            print("Mirror already contains exact release:", remote_sha)
            return
        git(repo_dir, env, "-c", "user.name=BVL release mirror", "-c",
            "user.email=41898282+github-actions[bot]@users.noreply.github.com",
            "commit", "-m", f"Synchronise verified BVL {tag} ({commit[:12]})")
        new_sha = git(repo_dir, env, "rev-parse", "HEAD", output=True)
        git(repo_dir, env, "push", "origin", f"HEAD:refs/heads/{branch}")
        observed = git(repo_dir, env, "ls-remote", "origin", f"refs/heads/{branch}", output=True).split()
        require(observed == [new_sha, f"refs/heads/{branch}"], "Remote publication not confirmed")
        print(f"Confirmed {target} remote revision {new_sha}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("stage")
    s.add_argument("--directory", type=Path, required=True)
    s.add_argument("--output", type=Path, required=True)
    s.add_argument("--tag", required=True)
    s.add_argument("--commit", required=True)
    d = sub.add_parser("deploy")
    d.add_argument("--folder", type=Path, required=True)
    d.add_argument("--target", choices=["hf", "dataset", "studio"], required=True)
    d.add_argument("--tag", required=True)
    d.add_argument("--commit", required=True)
    d.add_argument("--archive-sha", required=True)
    d.add_argument("--repo", required=True)
    d.add_argument("--first-head", default="")
    a = p.parse_args()
    if a.command == "stage":
        payloads, archive = parse_archive(a.directory, a.commit)
        write_stage(stage_targets(payloads, a.tag, a.commit, archive), a.output)
        print("Verified source archive SHA-256:", archive)
    else:
        deploy(a.folder, a.target, a.tag, a.commit, a.archive_sha, a.repo, a.first_head)


if __name__ == "__main__":
    main()
