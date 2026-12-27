"""Regression checks for deliberately narrow, manually gated package publishing."""
import re
import unittest
from pathlib import Path


class PyPIPublishTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).parent / '.github/workflows/pypi-publish.yml'
        self.text = path.read_text(encoding='utf-8')
        self.build, self.publish = self.text.split('\n  publish:\n', 1)

    def test_only_dispatch_and_exact_reviewed_main(self):
        self.assertIn('on:\n  workflow_dispatch:\n', self.text)
        for unexpected in ('\n  push:', '\n  pull_request:', '\n  pull_request_target:', '\n  workflow_call:', '\n  schedule:'):
            self.assertNotIn(unexpected, self.text)
        for job in (self.build, self.publish):
            self.assertIn("github.ref == 'refs/heads/main'", job)
            self.assertIn('inputs.reviewed_commit == github.sha', job)
        self.assertIn("inputs.confirmation == 'PREVIEW'", self.build)
        self.assertNotIn('PREVIEW', self.publish)
        self.assertIn("inputs.confirmation == 'PUBLISH-0.1.0b1'", self.publish)

    def test_no_static_credentials_and_narrow_permission(self):
        self.assertIn('\npermissions: {}\n', self.text)
        self.assertIn('    permissions:\n      contents: read\n', self.build)
        self.assertNotIn('id-token:', self.build)
        self.assertIn('    environment: pypi\n    permissions:\n      id-token: write\n', self.publish)
        self.assertNotIn('contents: write', self.text)
        self.assertNotIn('secrets.', self.text)
        self.assertNotIn('password:', self.text)
        self.assertNotIn('actions/checkout', self.publish)
        for action in re.findall(r'uses: (\S+)', self.text):
            self.assertRegex(action, r'@[a-f0-9]{40}$')

    def test_real_wheel_clean_test_checksums_and_publish_proof(self):
        self.assertIn('cmp "$RUNNER_TEMP/wheels-a/$wheel"', self.build)
        self.assertIn('scripts/verify_offline_package.py', self.build)
        self.assertIn(' --no-deps --no-index ', self.build)
        self.assertIn('needs: build', self.publish)
        self.assertIn('sha256sum --check', self.publish)
        self.assertIn('needs.build.outputs.wheel_sha256', self.publish)
        self.assertIn('attestations: true', self.publish)
        self.assertIn('skip-existing: false', self.publish)


if __name__ == '__main__':
    unittest.main()