"""Guard exact public release assets; no release creation, publication or replacement."""
import argparse
import hashlib
import json
import os
import re
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

REPO = 'cagdasinalaof/bibliographic-verification-lab'
WORKFLOW = REPO + '/.github/workflows/release-assets.yml'
TAG = re.compile(r'v[0-9]+\.[0-9]+\.[0-9]+(?:-(?:alpha|beta|rc)\.[0-9]+)?')
SHA = re.compile(r'[0-9a-f]{40}')
FUTURE = ('bvl-public-source.zip', 'bvl-source-manifest.json', 'SHA256SUMS.txt')
FUTURE_BUNDLE = 'bvl-public-source.sigstore.json'
OLD_TAG = 'v0.1.0-beta.1'
OLD_ID = 499702823
OLD_COMMIT = '5f2faf9115287ac5d996ad0d2e613e2e433a8456'
OLD_PUBLISHED = '2026-12-27T15:33:59Z'
OLD = {
    'bibliographic-verification-lab-v0.1.0-beta.1-public-source.zip': '153b40b712fb3b6465ea153c16094b5ac51d88006daaa376e0bd58b4887fd05f',
    'bibliographic-verification-lab-v0.1.0-beta.1-source-manifest.json': '43250c24a25d8a8bcc726d1e6fb35679915e650790792d91d22fa204371fb291',
    'SHA256SUMS.txt': 'baf5a1802d02dfdf79c5a0d98f40adf7a8f4623284382158f8d885cc3919f629',
}
OLD_BUNDLE = 'v0.1.0-beta.1-retrospective-release-assets.sigstore.json'
PREDICATE = 'https://github.com/' + REPO + '/blob/main/RELEASE-ASSET-SIGNING.md#retrospective-release-asset-verification-v1'
MAX_BYTES = 25 * 1024 * 1024


def digest(path):
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= MAX_BYTES:
        raise ValueError('Unexpected release file type or size')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_files(directory, names):
    if set(p.name for p in directory.iterdir()) != set(names):
        raise ValueError('Release asset directory differs from explicit allowlist')
    return {name: digest(directory / name) for name in names}


def future_digests(directory, commit, signed=False):
    names = FUTURE + ((FUTURE_BUNDLE,) if signed else ())
    result = exact_files(directory, names)
    expected = ''.join(f'{result[n]}  {n}\n' for n in FUTURE[:2]).encode('ascii')
    if (directory / FUTURE[2]).read_bytes() != expected:
        raise ValueError('Future release checksum list mismatch')
    if json.loads((directory / FUTURE[1]).read_bytes()).get('commit') != commit:
        raise ValueError('Future release manifest commit mismatch')
    return result


def old_digests(directory, signed=False):
    names = tuple(OLD) + ((OLD_BUNDLE,) if signed else ())
    result = exact_files(directory, names)
    if any(result[name] != value for name, value in OLD.items()):
        raise ValueError('Historical release original digest mismatch')
    return result


def asset_digests(release):
    result = {}
    for asset in release['assets']:
        name = asset['name']
        value = asset.get('digest')
        if name in result or not isinstance(value, str) or not re.fullmatch(r'sha256:[0-9a-f]{64}', value) or asset.get('state') != 'uploaded':
            raise ValueError('Invalid, duplicate or unfinished release asset')
        result[name] = value.removeprefix('sha256:')
    return result


def guard_release(release, release_id, tag, expected, historical=False):
    if release.get('id') != release_id or release.get('tag_name') != tag or release.get('immutable') is not False:
        raise ValueError('Release identity or mutability mismatch')
    if historical:
        if (release_id, tag) != (OLD_ID, OLD_TAG) or release.get('draft') is not False or release.get('published_at') != OLD_PUBLISHED or release.get('target_commitish') != OLD_COMMIT:
            raise ValueError('Historical published release metadata changed')
    elif release.get('draft') is not True or release.get('published_at') is not None or tag == OLD_TAG:
        raise ValueError('Only an unpublished new draft may receive future release assets')
    if asset_digests(release) != expected:
        raise ValueError('Unexpected existing release assets; no overwrite or automatic cleanup')


def api(path):
    return json.loads(subprocess.check_output(['gh', 'api', '--hostname', 'github.com', 'repos/' + REPO + '/' + path], timeout=45))


def assert_tag(tag, commit):
    if not TAG.fullmatch(tag) or not SHA.fullmatch(commit):
        raise ValueError('Invalid tag or commit')
    obj = api('git/ref/tags/' + tag)['object']
    if obj['type'] == 'tag' and SHA.fullmatch(obj['sha']):
        obj = api('git/tags/' + obj['sha'])['object']
    if obj != {'type': 'commit', 'sha': commit, 'url': f'https://api.github.com/repos/{REPO}/git/commits/{commit}'}:
        # Permit only the documented commit object; no mutable branch references.
        raise ValueError('Release tag does not resolve to the exact commit')


def guard_future_ref(ref, commit):
    if not ref.startswith('refs/tags/'):
        raise ValueError('Future release requires dispatch on an explicit release tag')
    tag = ref.removeprefix('refs/tags/')
    if tag == OLD_TAG:
        raise ValueError('Historical beta is not a future release')
    assert_tag(tag, commit)
    if api('git/ref/heads/main')['object']['sha'] != commit:
        raise ValueError('Future release tag must equal current tested main')
    return tag


def verify_signature(directory, commit, ref, historical=False):
    names = tuple(OLD) if historical else FUTURE
    bundle = OLD_BUNDLE if historical else FUTURE_BUNDLE
    (old_digests(directory, True) if historical else future_digests(directory, commit, True))
    predicate = PREDICATE if historical else 'https://slsa.dev/provenance/v1'
    for name in names:
        subprocess.run(['gh', 'attestation', 'verify', str(directory / name), '--repo', REPO,
                        '--bundle', str(directory / bundle), '--predicate-type', predicate,
                        '--source-ref', ref, '--source-digest', commit, '--signer-workflow', WORKFLOW,
                        '--deny-self-hosted-runners'], check=True, timeout=90)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError('Unexpected upload redirect')


def upload(release_id, path, expected_digest):
    # Exact official upload hostname + numeric release ID, fixed asset name, no redirect.
    if type(release_id) is not int or release_id <= 0 or path.name not in (*FUTURE, FUTURE_BUNDLE, OLD_BUNDLE):
        raise ValueError('Invalid release upload target')
    data = path.read_bytes()
    if len(data) > MAX_BYTES or hashlib.sha256(data).hexdigest() != expected_digest:
        raise ValueError('Upload byte digest mismatch')
    url = f'https://uploads.github.com/repos/{REPO}/releases/{release_id}/assets?' + urllib.parse.urlencode({'name': path.name})
    req = urllib.request.Request(url, data=data, headers={
        'Authorization': 'Bearer ' + os.environ['GH_TOKEN'],
        'Accept': 'application/vnd.github+json', 'X-GitHub-Api-Version': '2026-03-10',
        'Content-Type': 'application/octet-stream', 'User-Agent': 'BVL-release-assets',
    }, method='POST')
    with urllib.request.build_opener(NoRedirect()).open(req, timeout=90) as response:
        if response.status != 201:
            raise ValueError('Asset creation not confirmed')
        asset = json.load(response)
    if asset.get('name') != path.name or asset.get('digest') != 'sha256:' + expected_digest or asset.get('state') != 'uploaded':
        raise ValueError('GitHub did not confirm exact new asset digest')


def attach(directory, commit, ref, release_id, historical=False):
    if historical:
        if ref != 'refs/heads/main' or release_id != OLD_ID:
            raise ValueError('Historical signing requires exact approved beta and main workflow')
        assert_tag(OLD_TAG, OLD_COMMIT)
        tag, existing, names = OLD_TAG, dict(OLD), (OLD_BUNDLE,)
        digests = old_digests(directory, True)
    else:
        tag = guard_future_ref(ref, commit)
        existing, names = {}, (*FUTURE, FUTURE_BUNDLE)
        digests = future_digests(directory, commit, True)
    # Independently verify the uploaded bundle and every signed subject after artifact transfer.
    verify_signature(directory, commit, ref, historical)
    for name in names:
        guard_release(api(f'releases/{release_id}'), release_id, tag, existing, historical)
        assert_tag(tag, OLD_COMMIT if historical else commit)
        upload(release_id, directory / name, digests[name])
        existing[name] = digests[name]
    guard_release(api(f'releases/{release_id}'), release_id, tag, existing, historical)
    assert_tag(tag, OLD_COMMIT if historical else commit)
    print('Confirmed exact release asset digests; release status and source tag unchanged')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('operation', choices=['check-future-ref', 'check-old-release', 'check-files', 'verify', 'attach'])
    p.add_argument('--directory', type=Path)
    p.add_argument('--commit', required=True)
    p.add_argument('--ref', required=True)
    p.add_argument('--historical', action='store_true')
    p.add_argument('--release-id', type=int)
    a = p.parse_args()
    if not SHA.fullmatch(a.commit):
        raise ValueError('Full commit SHA required')
    if a.operation == 'check-future-ref':
        guard_future_ref(a.ref, a.commit)
    elif a.operation == 'check-old-release':
        assert_tag(OLD_TAG, OLD_COMMIT)
        guard_release(api(f'releases/{OLD_ID}'), OLD_ID, OLD_TAG, OLD, True)
    elif a.operation == 'check-files':
        old_digests(a.directory) if a.historical else future_digests(a.directory, a.commit)
    elif a.operation == 'verify':
        verify_signature(a.directory, a.commit, a.ref, a.historical)
    elif a.operation == 'attach':
        attach(a.directory, a.commit, a.ref, OLD_ID if a.historical else a.release_id, a.historical)


if __name__ == '__main__':
    main()
