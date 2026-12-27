# Reproducible offline batch runner — v2 candidate

No provider SDK, network calls, installed model or paid service are included. Defaults to a plan only; execution is restricted to an explicitly labelled local test fixture, with explicit `execute=True`, pinned source/model/tokenizer revisions, reproducible settings and fixture attestation. A supplied fixture adapter is responsible for its own implementation and must expose `fixture_only=True`; no real-model adapter is shipped. Do not describe fixtures as genuine model evaluation.

## Review and freeze

The 150-case proposal is a **draft awaiting independent review and freeze**. The adapter `adapt_flat_draft` accepts exactly the seven runner-input columns (`id, candidate_title, candidate_year, candidate_pages, evidence_title, evidence_year, evidence_pages`) as strings, maps a standalone dash to null and preserves UTF-8 or leading zeros in input strings. It rejects hidden gold or adjudication fields. The actual draft was not accessed during these tests. A manifest can plan a draft or historical run with unknown pins (null); such plans cannot execute. A future real offline-model adapter and reviewed/frozen study require a dedicated versioned integration, verified artifact revisions and approval, not this mock mode.

## What gets persisted

- `manifest.json`: UTC run identifier/date, source commit, exact SHA256 of canonical JSON input in original case order and scoring-key hash (not the key), exact prompt template and per-case rendered prompt hashes, comparator/parser/metrics versions, model/tokenizer identities and confirmed local fixture revisions/settings, Python and Unicode database versions. Unknown historical values stay null. The SHA256s establish content identity, not authenticity or proof of scientific review.
- `checkpoint.json`: stable per-request IDs, attempted states and validated label/confidence only. No raw model text, credentials, hidden gold or external error bodies. The model adapter receives only a copy of its model spec, case ID, rendered prompt and request ID. It never receives gold or the scoring key.
- `summary.private.json`: status and counts; metrics only after all requested rows have valid or invalid structured responses. Failed, uncertain or pending rows make the batch partial/unscored. All results remain nonpublishable by the runner, even if complete.

## Prospective provenance and evidence retention

The public demonstration can report the SHA-256 of its actual application source; its source commit is null unless established independently. Runtime-reported model and tokenizer revisions are not execution pins. An explicitly approved future evaluation must record and verify the exact source commit, model and tokenizer revisions, settings, dataset/prompt hashes and comparator/parser version before execution; unknown historical values must not be filled from current metadata.

The fixture runner intentionally discards raw model text and error bodies. For a future scientific run, decide on a separately reviewed evidence-retention policy before changing this behaviour: keep only necessary bounded raw response evidence and its integrity digest in an access-controlled private run archive, record redaction/truncation and parser versions, never retain credentials, private reasoning traces or personal records, and publish only approved aggregates. A digest is not a substitute for independently inspectable evidence. No new raw-response retention, scientific protocol approval or real-model adapter is enabled here.

## Resuming

Re-use the exact manifest and dataset. The runner verifies the manifest and checkpoint shape/identity and rejects changes. Atomic writes, private directory/file modes and exclusive run lock prevent concurrent writes. A normal limited fixture run resumes remaining pending rows. A failed row is not retried automatically; an interrupted in-flight row becomes uncertain, never silently repeated. A hard process crash may leave the lock; inspect the checkpoint before explicit operator cleanup. Local checkpoint validation is structural, not a digital signature: protect the run directory, and use signed or immutable archives later where needed. There is no automatic retry, no external provider call and no automatic upload.

## Tests

```sh
python -m unittest -v test_batch_runner_v2 test_benchmark_v2
```

25 grouped tests pass (12 runner + 13 scientific): dry run produces no files/calls; draft/history blocked; exact manifest hashes; pin and fixture checks; no gold in prompts; immutable adapter copy; interruption and failure unscored; stable resume without duplicate requests; explicit invalid responses; private modes; tampered manifest/checkpoint rejection; flat dummy draft validation and unique multi-model request IDs. Legacy 24/6 report code and historical data unchanged. No actual model, network or participant runs.
