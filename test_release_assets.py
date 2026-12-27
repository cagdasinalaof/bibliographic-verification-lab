"""Offline fixture tests for exact release state, digests, and append-only guards."""
import base64
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from scripts import release_assets as r

COMMIT = 'a' * 40
TAG = 'v0.1.0-beta.2'
REF = 'refs/tags/' + TAG


def sample_release(release_id=23, tag=TAG, draft=True, assets=None):
    return {'id': release_id, 'tag_name': tag, 'draft': draft, 'immutable': False,
            'published_at': None if draft else r.OLD_PUBLISHED,
            'target_commitish': COMMIT if draft else r.OLD_COMMIT,
            'assets': [{'name': name, 'digest': 'sha256:' + value, 'state': 'uploaded'}
                       for name, value in (assets or {}).items()]}


class ReleaseAssetTests(unittest.TestCase):
    def test_short_predicate_identifier_matches_workflow(self):
        self.assertLessEqual(len(r.PREDICATE.encode('ascii')), 50)
        workflow = (Path(__file__).parent / '.github/workflows/release-assets.yml').read_text(encoding='utf-8')
        self.assertIn('predicate-type: ' + r.PREDICATE, workflow)

    def test_draft_requires_exact_empty_unpublished_release(self):
        r.guard_release(sample_release(), 23, TAG, {})
        for key, value in [('id', 24), ('tag_name', 'v0.1.0-beta.3'), ('immutable', True), ('draft', False), ('published_at', r.OLD_PUBLISHED)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                r.guard_release({**sample_release(), key: value}, 23, TAG, {})
        with self.assertRaises(ValueError):
            r.guard_release(sample_release(tag=r.OLD_TAG), 23, r.OLD_TAG, {})

    def test_draft_conflict_even_if_same_digest(self):
        with self.assertRaises(ValueError):
            r.guard_release(sample_release(assets={r.FUTURE[0]: 'c' * 64}), 23, TAG, {})

    def test_asset_state_and_duplicates_fail(self):
        x = sample_release(assets={r.FUTURE[0]: 'c' * 64})
        for invalid in ({**x['assets'][0], 'digest': None}, {**x['assets'][0], 'state': 'starter'}):
            with self.subTest(asset=invalid), self.assertRaises(ValueError):
                r.asset_digests({**x, 'assets': [invalid]})
        with self.assertRaises(ValueError):
            r.asset_digests({**x, 'assets': x['assets'] * 2})

    def test_historical_exact_metadata_and_original_assets(self):
        x = sample_release(r.OLD_ID, r.OLD_TAG, False, r.OLD)
        r.guard_release(x, r.OLD_ID, r.OLD_TAG, r.OLD, True)
        for changed in ({**x, 'target_commitish': COMMIT}, {**x, 'published_at': 'later'}, {**x, 'immutable': True}, {**x, 'draft': True}):
            with self.assertRaises(ValueError):
                r.guard_release(changed, r.OLD_ID, r.OLD_TAG, r.OLD, True)
        with self.assertRaises(ValueError):
            r.guard_release(sample_release(r.OLD_ID, r.OLD_TAG, False, {**r.OLD, r.OLD_BUNDLE: 'd'*64}), r.OLD_ID, r.OLD_TAG, r.OLD, True)

    def test_future_ref_exact_current_main_only(self):
        with patch.object(r, 'assert_tag') as tag, patch.object(r, 'api', return_value={'object': {'sha': COMMIT}}):
            self.assertEqual(r.guard_future_ref(REF, COMMIT), TAG)
            tag.assert_called_once_with(TAG, COMMIT)
        for ref in ('refs/heads/main', 'refs/tags/' + r.OLD_TAG):
            with self.assertRaises(ValueError):
                r.guard_future_ref(ref, COMMIT)
        with patch.object(r, 'assert_tag'), patch.object(r, 'api', return_value={'object': {'sha': 'b'*40}}), self.assertRaises(ValueError):
            r.guard_future_ref(REF, COMMIT)

    def test_resolve_one_empty_draft_on_approved_main(self):
        release = {**sample_release(), 'target_commitish': 'main'}
        with patch.object(r, 'list_releases', return_value=[release]):
            self.assertEqual(r.resolve_empty_draft(TAG, COMMIT), 23)
        for values in ([], [release, release], [{**release, 'draft': False}],
                       [{**release, 'target_commitish': 'unapproved'}],
                       [sample_release(assets={r.FUTURE[0]: 'c'*64})]):
            with patch.object(r, 'list_releases', return_value=values), self.assertRaises(ValueError):
                r.resolve_empty_draft(TAG, COMMIT)

    def test_create_tag_requires_exact_main_empty_draft_and_absent_ref(self):
        main = {'object': {'sha': COMMIT}}
        release = {**sample_release(), 'target_commitish': 'main'}
        created = {'ref': REF, 'object': {'sha': COMMIT}}
        with patch.object(r, 'api', side_effect=[main, [], main, release, main]), patch.object(r, 'resolve_empty_draft', return_value=23), patch.object(r, 'assert_tag') as verify, patch.object(r.subprocess, 'check_output', return_value=json.dumps(created).encode()) as command:
            self.assertEqual(r.create_draft_tag(TAG, COMMIT, 'refs/heads/main', COMMIT), 23)
            verify.assert_called_once_with(TAG, COMMIT)
            self.assertIn('ref=' + REF, command.call_args.args[0])
            self.assertIn('sha=' + COMMIT, command.call_args.args[0])
        for tag, ref, sha in ((r.OLD_TAG,'refs/heads/main',COMMIT), (TAG, REF, COMMIT), (TAG,'refs/heads/main','b'*40)):
            with patch.object(r.subprocess, 'check_output') as command, self.assertRaises(ValueError):
                r.create_draft_tag(tag,COMMIT,ref,sha)
            command.assert_not_called()
        with patch.object(r, 'api', side_effect=[main,[{'ref':REF}]]), patch.object(r,'resolve_empty_draft',return_value=23), patch.object(r.subprocess, 'check_output') as command, self.assertRaises(ValueError):
            r.create_draft_tag(TAG,COMMIT,'refs/heads/main',COMMIT)
        command.assert_not_called()
        with patch.object(r, 'api', side_effect=[main,[],{'object':{'sha':'b'*40}}]), patch.object(r,'resolve_empty_draft',return_value=23), patch.object(r.subprocess, 'check_output') as command, self.assertRaises(ValueError):
            r.create_draft_tag(TAG,COMMIT,'refs/heads/main',COMMIT)
        command.assert_not_called()

    def test_tag_resolution_plain_and_annotated(self):
        commit_object = {'sha': COMMIT, 'type': 'commit', 'url': f'https://api.github.com/repos/{r.REPO}/git/commits/{COMMIT}'}
        with patch.object(r, 'api', return_value={'object': commit_object}):
            r.assert_tag(TAG, COMMIT)
        with patch.object(r, 'api', side_effect=[{'object': {'type':'tag','sha':'b'*40}}, {'object': commit_object}]):
            r.assert_tag(TAG, COMMIT)
        with patch.object(r, 'api', return_value={'object': {**commit_object, 'sha': 'b'*40}}), self.assertRaises(ValueError):
            r.assert_tag(TAG, COMMIT)
        with self.assertRaises(ValueError):
            r.assert_tag('../bad', COMMIT)

    def fixture(self, p):
        (p / r.FUTURE[0]).write_bytes(b'fixture source bytes')
        (p / r.FUTURE[1]).write_text(json.dumps({'commit': COMMIT}))
        (p / r.FUTURE[2]).write_bytes(''.join(f'{r.digest(p/n)}  {n}\n' for n in r.FUTURE[:2]).encode('ascii'))

    def test_future_manifest_digests_and_unexpected_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); self.fixture(p)
            self.assertEqual(set(r.future_digests(p, COMMIT)), set(r.FUTURE))
            (p/r.FUTURE[0]).write_bytes(b'changed bytes')
            with self.assertRaises(ValueError):
                r.future_digests(p, COMMIT)
            self.fixture(p)
            with self.assertRaises(ValueError):
                r.future_digests(p, 'b'*40)
            (p/'extra.txt').write_text('extra')
            with self.assertRaises(ValueError):
                r.future_digests(p, COMMIT)

    def test_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); target = p/'file'; target.write_text('fixture'); link = p/'link'
            try: link.symlink_to(target)
            except OSError: self.skipTest('Symlinks unavailable in this environment')
            with self.assertRaises(ValueError): r.digest(link)

    def signed_fixture(self, p, predicate=r.SLSA_PREDICATE):
        # Synthetic structural fixture only: its signature is NOT cryptographic evidence.
        self.fixture(p)
        statement = {'_type': 'https://in-toto.io/Statement/v1', 'predicateType': predicate,
                     'predicate': {'buildDefinition': {}, 'runDetails': {}},
                     'subject': [{'name': n, 'digest': {'sha256': r.digest(p/n)}} for n in r.FUTURE]}
        envelope = {'payloadType': 'application/vnd.in-toto+json',
                    'payload': base64.b64encode(json.dumps(statement).encode()).decode(),
                    'signatures': [{'sig': 'not-a-real-signature'}]}
        bundle = {'mediaType': 'application/vnd.dev.sigstore.bundle.v0.3+json',
                  'verificationMaterial': {'fixture': True}, 'dsseEnvelope': envelope}
        (p/r.FUTURE_BUNDLE).write_text(json.dumps(bundle), encoding='utf-8')
        return bundle

    def test_slsa_jsonl_exact_semantic_export_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); bundle = self.signed_fixture(p)
            r.export_provenance(p, COMMIT)
            line = (p/r.FUTURE_PROVENANCE).read_bytes()
            self.assertEqual(len(line.splitlines()), 1)
            self.assertEqual(json.loads(line), bundle)
            self.assertEqual(json.loads(line)['dsseEnvelope'], bundle['dsseEnvelope'])
            with self.assertRaises(ValueError): r.export_provenance(p, COMMIT)

    def test_exclusive_creation_conflict_is_rejected_atomically(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); self.signed_fixture(p)
            target = p/r.FUTURE_PROVENANCE
            target.write_bytes(b'pre-existing fixture')
            # Simulate target appearing after the directory check.
            with patch.object(r, 'exact_files'), self.assertRaisesRegex(ValueError, 'no overwrite'):
                r.export_provenance(p, COMMIT)
            self.assertEqual(target.read_bytes(), b'pre-existing fixture')

    def test_historical_and_tampered_subject_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); self.signed_fixture(p, r.PREDICATE)
            with self.assertRaises(ValueError): r.export_provenance(p, COMMIT)
            self.signed_fixture(p)
            (p/r.FUTURE[0]).write_bytes(b'changed')
            with self.assertRaises(ValueError): r.export_provenance(p, COMMIT)

    def test_modified_jsonl_prevents_crypto_and_upload(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); self.signed_fixture(p); r.export_provenance(p, COMMIT)
            (p/r.FUTURE_PROVENANCE).write_bytes(b'{}\n')
            with patch.object(r.subprocess, 'run') as verify, self.assertRaises(ValueError):
                r.verify_signature(p, COMMIT, REF)
            verify.assert_not_called()

    def test_signature_verification_checks_every_subject_and_identity(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); self.signed_fixture(p); r.export_provenance(p, COMMIT)
            with patch.object(r.subprocess, 'run') as verify:
                r.verify_signature(p, COMMIT, REF)
                self.assertEqual(verify.call_count, 6)
                self.assertEqual({call.args[0][call.args[0].index('--bundle') + 1] for call in verify.call_args_list},
                                 {str(p/r.FUTURE_BUNDLE), str(p/r.FUTURE_PROVENANCE)})
                for call in verify.call_args_list:
                    args = call.args[0]
                    self.assertIn(COMMIT, args); self.assertIn(REF, args); self.assertIn(r.WORKFLOW, args)
                    self.assertIn('--deny-self-hosted-runners', args); self.assertIn('https://slsa.dev/provenance/v1', args)

    def test_failed_crypto_prevents_any_upload(self):
        with patch.object(r, 'guard_future_ref', return_value=TAG), patch.object(r, 'future_digests', return_value={}), patch.object(r, 'verify_signature', side_effect=ValueError('invalid signature')), patch.object(r, 'upload') as send:
            with self.assertRaises(ValueError): r.attach(Path('.'), COMMIT, REF, 23)
            send.assert_not_called()

    def test_historical_only_appends_bundle_and_preserves_assets(self):
        existing = dict(r.OLD); after = {**existing, r.OLD_BUNDLE: 'c'*64}
        with patch.object(r, 'assert_tag'), patch.object(r, 'old_digests', return_value=after), patch.object(r, 'verify_signature'), patch.object(r, 'api', side_effect=[sample_release(r.OLD_ID, r.OLD_TAG, False, existing), sample_release(r.OLD_ID, r.OLD_TAG, False, after)]), patch.object(r, 'upload') as send:
            r.attach(Path('.'), COMMIT, 'refs/heads/main', r.OLD_ID, True)
            send.assert_called_once_with(r.OLD_ID, Path(r.OLD_BUNDLE), 'c'*64)

    def test_attachment_stops_on_conflict_without_upload(self):
        with patch.object(r, 'assert_tag'), patch.object(r, 'old_digests', return_value={**r.OLD,r.OLD_BUNDLE:'c'*64}), patch.object(r, 'verify_signature'), patch.object(r, 'api', return_value=sample_release(r.OLD_ID,r.OLD_TAG,False,{**r.OLD,r.OLD_BUNDLE:'d'*64})), patch.object(r, 'upload') as send:
            with self.assertRaises(ValueError): r.attach(Path('.'), COMMIT, 'refs/heads/main', r.OLD_ID, True)
            send.assert_not_called()


if __name__ == '__main__': unittest.main()
