# Public aggregate archive: approval, integrity and recovery

This mirror is **public aggregate only**, not a backup of login accounts, user datasets, provider keys, private research, prompts, responses or the held-out answer key. Never point it at private/member exports. No inference calls run. Original 24-case release summaries and 6-case smoke tests remain historical and their unknown/failure fields retain their original meaning. Do not use this archive to rank models or combine the counts as a scientific accuracy estimate.

## Current approved release

The canonical public copies are fixed to the [original published HF revision d83cf6a725e75a3e367a31db957c87c7c1544ac4](https://huggingface.co/spaces/cagdasinal/bibliographic-verification-demo/tree/d83cf6a725e75a3e367a31db957c87c7c1544ac4). Initial approval preserves exact existing bytes:

- [JSON, immutable HF revision](https://huggingface.co/spaces/cagdasinal/bibliographic-verification-demo/raw/d83cf6a725e75a3e367a31db957c87c7c1544ac4/public-results.json): SHA-256 **06c943e55d3d49c9c5ece856edb6c4bd2c92b147159d8ad93892b6d42758ab91**.
- [CSV, immutable HF revision](https://huggingface.co/spaces/cagdasinal/bibliographic-verification-demo/raw/d83cf6a725e75a3e367a31db957c87c7c1544ac4/public-results.csv): SHA-256 **2078f84d1dd2599f682c28e34bcefc4617d4dba55115b8ff080f28d6564947be**.
- GitHub has separate versioned public copies with Git blob IDs 2ed62132018329e51b5b14492dd4ece48b20a6e4 and 2c75bcbbe86fee608f78548bfd9a08b8a57bb9b1; repository history preserves the mirror changes. These are redundant public version histories, **not** independent offsite disaster recovery, and cannot protect against loss or compromise of both service accounts.
- 8 aggregate rows, 7 completed and 1 quota failure unscored; 102 planned case-model attempts, 96 scored and 27 reported correct. Two completed rows lack verified valid/invalid label counts; the failed row has no score. Known valid/invalid counts are partial sums (18/30), not complete measurements or substitutes for unknown values. These are integrity checks, not a combined scientific metric.

## Fail-closed approval gate

The five-minute workflow reads the repository-owned **public-results-approval.json** before fetching exactly two fixed, public HF main URLs. It verifies size limits and exact SHA-256 of both downloads *before* interpreting or writing them, then requires the original strict public-only schema, model and reviewed source allowlists, CSV/JSON equality, count arithmetic, exact manifest counts and safe local destinations. An unexpected byte, apparently valid new score, additional row, altered counts, missing/malformed manifest or privacy-unsafe schema fails the job without a mirror update. The workflow still commits only changed public JSON/CSV after successful validation. It never rewrites its own manifest, uses provider credentials, reads private data or calls a model.

SHA-256 establishes byte integrity against a reviewed digest; it is not a signature, an independent adjudication, or proof that a result is true. Access to the repo and its write-capable workflow still matters; review normal pull requests and CodeQL/offline checks, avoid force-push and never grant extra privileges just to silence an error. The scheduled writer retains only repository contents permission; the approval must be reviewed separately, not generated from a mutable HF response.

## Updating or recovering an approved version

1. Review the actual public synthetic aggregate publication offline against an identified immutable source revision and verify provenance, scope and all counts. Exclude all private/member details and unapproved results.
2. Authorise the exact version explicitly. A normal reviewed pull request updates the manifest hashes, immutable HF revision, expected counts and (if necessary) approved provider/source allowlists. Validate both exports and exact bytes in that PR. No unreviewed change to old historical records, no automatic manifest promotion, no manual override merely to make CI green.
3. Merge only after tests and review. If mutable HF files do not match, the mirror fails closed; keep the last approved GitHub version. Compare the trusted immutable revision and approval manifest, and investigate the drift. An approved recovery can restore the exact public bytes from its pinned immutable version through normal reviewed release procedures, verifying their SHA-256 first. Preserve both histories; do not force-push or delete old releases.
4. Verify the successful scheduled/manual run and matching hashes; record the actual HF/GitHub revisions. A failed workflow is not evidence of lost data. Private archive recovery requires its own authorised, access-controlled backup/restore policy and is outside this public mirror.

Offline tests use only synthetic mutations and local copies to verify changed scores/rows, count drift, schema rejection, missing approval, check-only behaviour and approved-byte recovery. No private data or provider calls are used.
