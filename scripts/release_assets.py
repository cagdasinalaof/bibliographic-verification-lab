"""Guard exact public release assets; no release creation, publication or replacement."""
import argparse
import base64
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
FUTURE_PROVENANCE = 'bvl-public-source.intoto.jsonl'
SLSA_PREDICATE = 'https://slsa.dev/provenance/v1'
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
PREDICATE = 'https://www.cagdasinal.com.tr/bvl/retrospective-v1'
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
    names = FUTURE + ((FUTURE_BUNDLE, FUTURE_PROVENANCE) if signed else ())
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


def list_releases():
    pages = json.loads(subprocess.check_output(
        ['gh', 'api', '--hostname', 'github.com', '--paginate', '--slurp',
         'repos/' + REPO + '/releases?per_page=100'], timeout=60))
    if not isinstance(pages, list) or any(not isinstance(page, list) for page in pages):
        raise ValueError('Unexpected release listing response')
    return [release for page in pages for release in page]


def resolve_empty_draft(tag, commit):
    matches = [release for release in list_releases() if release.get('tag_name') == tag]
    if len(matches) != 1 or type(matches[0].get('id')) is not int or matches[0]['id'] <= 0:
        raise ValueError('Expected exactly one existing intended draft')
    release = matches[0]
    guard_release(release, release['id'], tag, {})
    if release.get('target_commitish') not in ('main', commit):
        raise ValueError('Draft target does not match approved main')
    return release['id']


def create_draft_tag(tag, commit, ref, approved_commit):
    # Only create an absent, explicitly named tag at the current tested main.
    # Never update an existing tag, create/publish a release, or bypass rules.
    if (ref != 'refs/heads/main' or not TAG.fullmatch(tag) or tag == OLD_TAG
            or not SHA.fullmatch(approved_commit) or approved_commit != commit):
        raise ValueError('Exact approved new tag and main commit required')
    if api('git/ref/heads/main')['object']['sha'] != commit:
        raise ValueError('Approved main moved')
    release_id = resolve_empty_draft(tag, commit)
    refs = api('git/matching-refs/tags/' + tag)
    if not isinstance(refs, list) or refs:
        raise ValueError('Existing matching tag; no update or overwrite permitted')
    if api('git/ref/heads/main')['object']['sha'] != commit:
        raise ValueError('Approved main moved before tag creation')
    current_draft = api(f'releases/{release_id}')
    guard_release(current_draft, release_id, tag, {})
    if current_draft.get('target_commitish') not in ('main', commit):
        raise ValueError('Draft target moved before tag creation')
    created = json.loads(subprocess.check_output(
        ['gh', 'api', '--hostname', 'github.com', '--method', 'POST',
         'repos/' + REPO + '/git/refs', '-f', 'ref=refs/tags/' + tag, '-f', 'sha=' + commit],
        timeout=45))
    if created.get('ref') != 'refs/tags/' + tag or created.get('object', {}).get('sha') != commit:
        raise ValueError('New tag creation not confirmed')
    assert_tag(tag, commit)
    if api('git/ref/heads/main')['object']['sha'] != commit:
        raise ValueError('Main moved after tag creation; stop release and inspect')
    if resolve_empty_draft(tag, commit) != release_id:
        raise ValueError('Draft identity changed after tag creation')
    print(f'Verified exact new tag {tag} at {commit}; unpublished empty draft ID: {release_id}')
    return release_id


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


def provenance_line(directory, commit):
    """Validate the genuine SLSA statement and serialize its unmodified signed bundle as JSONL."""
    names = FUTURE + (FUTURE_BUNDLE,)
    for name in names:
        digest(directory / name)
    bundle = json.loads((directory / FUTURE_BUNDLE).read_bytes())
    if not isinstance(bundle, dict) or bundle.get('mediaType') not in (
        'application/vnd.dev.sigstore.bundle.v0.3+json',
        'application/vnd.dev.sigstore.bundle+json;version=0.3',
    ):
        raise ValueError('Unexpected Sigstore bundle format')
    envelope = bundle.get('dsseEnvelope')
    if (not isinstance(envelope, dict) or envelope.get('payloadType') != 'application/vnd.in-toto+json'
            or not envelope.get('signatures') or not bundle.get('verificationMaterial')):
        raise ValueError('Missing signed in-toto DSSE bundle')
    try:
        statement = json.loads(base64.b64decode(envelope['payload'], validate=True))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError('Invalid signed DSSE statement encoding') from error
    if (not isinstance(statement, dict) or statement.get('_type') != 'https://in-toto.io/Statement/v1'
            or statement.get('predicateType') != SLSA_PREDICATE
            or not isinstance(statement.get('predicate'), dict)):
        raise ValueError('Only an authentic SLSA v1 build provenance statement may be exported')
    subjects = statement.get('subject')
    if not isinstance(subjects, list) or len(subjects) != len(FUTURE):
        raise ValueError('Unexpected SLSA subjects')
    expected = {name: digest(directory / name) for name in FUTURE}
    actual = {}
    for subject in subjects:
        if not isinstance(subject, dict) or not isinstance(subject.get('name'), str):
            raise ValueError('Invalid SLSA subject')
        name = subject['name'].rsplit('/', 1)[-1]
        if name in actual or not isinstance(subject.get('digest'), dict):
            raise ValueError('Duplicate or invalid SLSA subject digest')
        actual[name] = subject['digest'].get('sha256')
    if actual != expected or json.loads((directory / FUTURE[1]).read_bytes()).get('commit') != commit:
        raise ValueError('SLSA subjects do not match exact reviewed release bytes')
    # Do not reconstruct, resign, or edit the signed DSSE payload or verification material.
    return (json.dumps(bundle, ensure_ascii=True, separators=(',', ':'), allow_nan=False) + '\n').encode('ascii')


def export_provenance(directory, commit):
    exact_files(directory, FUTURE + (FUTURE_BUNDLE,))
    line = provenance_line(directory, commit)
    # no overwrite, no historical custom assertions permitted
    try:
        with (directory / FUTURE_PROVENANCE).open('xb') as output:
            output.write(line)
    except FileExistsError as error:
        raise ValueError('Provenance export already exists; no overwrite') from error


def verify_signature(directory, commit, ref, historical=False):
    names = tuple(OLD) if historical else FUTURE
    bundles = (OLD_BUNDLE,) if historical else (FUTURE_BUNDLE, FUTURE_PROVENANCE)
    (old_digests(directory, True) if historical else future_digests(directory, commit, True))
    if not historical and (directory / FUTURE_PROVENANCE).read_bytes() != provenance_line(directory, commit):
        raise ValueError('SLSA JSONL export does not reproduce the verified signed bundle')
    predicate = PREDICATE if historical else SLSA_PREDICATE
    for bundle in bundles:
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
    if type(release_id) is not int or release_id <= 0 or path.name not in (*FUTURE, FUTURE_BUNDLE, FUTURE_PROVENANCE, OLD_BUNDLE):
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
        existing, names = {}, (*FUTURE, FUTURE_BUNDLE, FUTURE_PROVENANCE)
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
    p.add_argument('operation', choices=['check-future-ref', 'check-old-release', 'check-files', 'export-provenance', 'verify', 'attach', 'create-draft-tag'])
    p.add_argument('--directory', type=Path)
    p.add_argument('--commit', required=True)
    p.add_argument('--ref', required=True)
    p.add_argument('--historical', action='store_true')
    p.add_argument('--release-id', type=int)
    p.add_argument('--tag', default='')
    p.add_argument('--approved-commit', default='')
    a = p.parse_args()
    if not SHA.fullmatch(a.commit):
        raise ValueError('Full commit SHA required')
    if a.operation == 'create-draft-tag':
        create_draft_tag(a.tag, a.commit, a.ref, a.approved_commit)
    elif a.operation == 'check-future-ref':
        guard_future_ref(a.ref, a.commit)
    elif a.operation == 'check-old-release':
        assert_tag(OLD_TAG, OLD_COMMIT)
        guard_release(api(f'releases/{OLD_ID}'), OLD_ID, OLD_TAG, OLD, True)
    elif a.operation == 'check-files':
        old_digests(a.directory) if a.historical else future_digests(a.directory, a.commit)
    elif a.operation == 'export-provenance':
        if a.historical or a.ref == 'refs/tags/' + OLD_TAG:
            raise ValueError('Historical signatures are not original build provenance')
        export_provenance(a.directory, a.commit)
    elif a.operation == 'verify':
        verify_signature(a.directory, a.commit, a.ref, a.historical)
    elif a.operation == 'attach':
        attach(a.directory, a.commit, a.ref, OLD_ID if a.historical else a.release_id, a.historical)


if __name__ == '__main__':
    main()
