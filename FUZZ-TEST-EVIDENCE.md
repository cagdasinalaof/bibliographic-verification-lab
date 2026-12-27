# Local coverage-guided parser test — 27 December 2026

This is a record of a bounded **local synthetic test**, not a scientific experiment, a model execution, a production penetration test, or proof of absence of vulnerabilities.

## Reproduction inputs

- Target: `benchmark_v2.parse_prediction_json`, [public source revision bc260426](https://github.com/cagdasinalaof/bibliographic-verification-lab/commit/bc260426), with target file SHA-256 `da3f320c2371e3fe13df3574c10614ffab5ae71bcad58b9a144955bdee13d44c`.
- Harness: [scripts/fuzz_bvl_parser.py](scripts/fuzz_bvl_parser.py), SHA-256 `30db1aa2c4428566199c3c5a34cb2f348e410e044544d69b6e9b8ed8445f2c28`.
- Environment: Linux x86_64, CPython 3.12.16, official PyPI Atheris 3.1.0 CPython 3.12 manylinux x86_64 wheel SHA-256 `ec5e11f21a4c197fe91f7aea2b2de88e623c73a21fc07b105ac6329a1588457b`. Atheris is an optional local test dependency; the application and existing offline CI remain unchanged by it.
- Comparator: independent strict JSON parsing oracle against the target's valid/invalid status, label and confidence. Invalid UTF-8 is outside the decoded parser contract and was ignored.

Create an isolated local environment, verify the wheel hash before installation, and use only the following three fictional corpus seeds:

```json
{"case_id":"F001","label":"MATCH","confidence":0.5}
{"case_id":"F001","label":"REVIEW","confidence":0.7}
{"case_id":"F001","label":"MATCH","confidence":true}
```

Put one JSON string (without the trailing newline) in each of three separate files inside a new target-only corpus directory, create an empty artifacts directory, and from the repository root run:

```bash
PYTHONPATH=. python scripts/fuzz_bvl_parser.py --self-test
PYTHONPATH=. python scripts/fuzz_bvl_parser.py -seed=1706271772 -max_total_time=60 -max_len=4096 -rss_limit_mb=512 -timeout=3 -artifact_prefix=artifacts/ corpus/
```

The first command ran **2,009 deterministic smoke inputs** separately. The second uses the original automatically reported libFuzzer seed (explicitly provided for reproduction), a 60-second target run time, a 4,096-byte input limit, an RSS limit of 512 MiB, and a per-input timeout of 3 seconds. An exact execution count is machine- and timing-dependent.

## Observed output (sanitised)

```text
#3291929 DONE cov: 42 ft: 83 corp: 26/7028b lim: 4096 exec/s: 53966 rss: 40Mb
Done 3291929 runs in 61 second(s)
```

- Exit status: 0. No reported crash; no crash artifact.
- Instrumentation: target Python modules under Atheris's built-in libFuzzer.
- Scope: fictional string/JSON parser only, no real records, provider requests, network target, credentials or paid inference.
- Limitations: native sanitizer stack/crash callback hooks were unavailable in the local run, so this is not native memory-safety coverage. `cov` and `ft` are libFuzzer's internal coverage/feature counters, not percentage coverage. A successful bounded run cannot establish that the parser or application is vulnerability-free. This is a local evidence record, not an automatically registered OpenSSF fuzzing integration.
