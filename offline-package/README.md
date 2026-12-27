# Bibliographic Verification Lab — offline comparator (beta)

An offline, standard-library-only research software component by Çağdaş İNAL for fictional bibliographic catalogue records. The deterministic comparison rules, structured response parser, metrics, and local fixture-only runner are extracted from the public Bibliographic Verification Lab source with only intra-package import path changes. It is not the Hugging Face UI, a model, a decision-authority system, or a validated study. No GPU, model weights, credentials, private data, real records, provider access or network is needed. The historical public 24-case reference labels are reproducible teaching material, not an AI benchmark.

```
python -m pip install --no-deps ./bibliographic_verification_lab_offline-0.1.0b1-py3-none-any.whl
bvl-offline demo
bvl-offline compare --comparator bvl-comparator-nfc-v2.0 --candidate '{"title":"Paper Lantern Atlas","year":2024,"pages":116}' --evidence '{"title":"paper lantern atlas","year":2024,"pages":116}'
```

Use `bvl_offline.reference_versioned` and `compile_v2_cases` or the namespaced `benchmark_v2` and `batch_runner_v2` modules; no real-model adapter is included. Keep legacy and prospective comparator results distinct. See the [upstream source](https://github.com/cagdasinalaof/bibliographic-verification-lab) and [scientific migration caveats](https://github.com/cagdasinalaof/bibliographic-verification-lab/blob/main/SCIENTIFIC-MIGRATION-V2.md). `_source.json` records the upstream source commit and original/packaged module digests. MIT software licence only; no private research rights are conveyed.
