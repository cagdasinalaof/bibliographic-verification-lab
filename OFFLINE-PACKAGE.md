# Offline Python comparator package (beta candidate)

This is a standalone, standard-library-only package of the existing public deterministic comparator, structured parser, metrics and fixture-only batch runner. It deliberately excludes the full web app, provider adapters, membership, private data, human study, live models, credentials and all external integrations. It is not an independently validated study, model or security certification. MIT software licence applies to this public code only.

Build from a checked-out public Git revision, using a dedicated clean Python environment:

```sh
python -m venv .venv-build
. .venv-build/bin/activate
python -m pip install --require-hashes --only-binary=:all: -r offline-package/build-requirements.txt
export SOURCE_DATE_EPOCH=315532800
python scripts/build_offline_package.py --commit "$(git rev-parse HEAD)" --dest /tmp/bvl-package-src
python -m pip wheel --no-deps --no-index --no-build-isolation --wheel-dir /tmp/bvl-package-wheels /tmp/bvl-package-src
python -m venv /tmp/bvl-package-clean
/tmp/bvl-package-clean/bin/python -m pip install --no-deps --no-index /tmp/bvl-package-wheels/bibliographic_verification_lab_offline-0.1.0b1-py3-none-any.whl
python scripts/verify_offline_package.py --commit "$(git rev-parse HEAD)" --python /tmp/bvl-package-clean/bin/python
/tmp/bvl-package-clean/bin/bvl-offline demo
```

Run on a fresh system or use fresh temporary directories. The source builder copies only explicit Git paths, introduces only documented namespace import changes and records original/packaged module digests in the installed `_source.json`. The CI job verifies a reproducible wheel twice and tests the installed package with original synthetic tests, not the checkout on `PYTHONPATH`. No package registry is configured and no package is published or claimed to be available from PyPI. An eventual separately approved registry release would require a genuine future version, package identity and trusted publisher verification; the existing software prerelease tag is unchanged.

The main-branch CI run retains its clean-tested wheel as a downloadable GitHub Actions artifact for 14 days; this is a build preview, not an immutable release asset or package-registry publication. The run records its exact SHA-256 digest. No release tag or new account is created by the workflow.
