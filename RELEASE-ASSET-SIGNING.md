# Release asset signatures and provenance

The public source archive is deterministic; it is not a production package, a completed research study or a security certification. The existing verification-only workflow remains unchanged. This separate manually dispatched workflow uses the official pinned GitHub attestation action and Sigstore certificates, with no private keys, registry publication or paid runner. A genuine `.sigstore.json` bundle accompanies future assets. A separate `.intoto.jsonl` export serializes the actual signed SLSA v1 DSSE bundle as one JSON object per line, preserving the signed payload, signatures and verification material. No historical custom signature is promoted to build provenance and no higher SLSA level is claimed.

## Future release workflow

1. After exact main CI/CodeQL pass and explicit maintainer approval of a new version, save an **unpublished, empty draft** with the approved new tag name and target main at that exact tested commit. GitHub's web UI only creates new tags when publishing; do not publish prematurely. If the tag already exists at the exact approved main, use it and the verified draft ID. Otherwise dispatch `release-assets.yml` on main with `mode=prepare-draft-tag`, `approved_tag=vX.Y.Z`, and `reviewed_commit=EXACT_SHA`. The isolated job has only repository contents write, resolves exactly one empty intended draft, rejects tag conflicts/main drift, creates only the approved absent tag, and independently confirms the resulting tag and draft ID. It cannot publish or overwrite a release. Record the confirmed numeric ID from the job output. Do not move main, the tag or publish while signing is in progress.
2. Dispatch `release-assets.yml` on that tag (`gh workflow run release-assets.yml --repo cagdasinalaof/bibliographic-verification-lab --ref vX.Y.Z -f mode=future-draft -f draft_release_id=ID`). The tag must resolve to the current main commit. No tags, releases or published assets are created by the workflow, except for attaching the approved five assets to that draft.
3. The build job produces exact deterministic public source ZIP, manifest and checksum file twice and compares bytes. The separate signing job creates one genuine Sigstore bundle whose subjects are all three files, with SLSA build-provenance predicate. The script decodes the signed statement, checks SLSA v1 predicate and exact three subject digests, serializes the unmodified bundle as JSONL, and verifies every subject against both formats using GitHub CLI, including certificate source commit, ref, repository, workflow and GitHub-hosted runner.
4. The attachment job independently verifies the bundle and source files again, checks the draft ID/unchanged tag and exact asset state before every upload, and verifies the API's returned SHA-256 digest for every asset. This job alone has `contents: write`. There is no overwrite, delete, auto-publish or retry after an unexpected asset conflict. GitHub's draft state is checked before and after every upload sequence; this cannot make a concurrent owner-publish action atomic, so leave the draft unpublished until the successful run finishes. Partial uploads require maintainer inspection, not automatic cleanup or replacement.
5. After a successful run, review the actual draft and verify its downloadable bytes before publishing manually. The normal `preview` dispatch on `main` signs and verifies an exact public artifact for a prospective release, **but never attaches any release assets**.

Verify a published future source ZIP locally (replace placeholders with the actual release ref and signed source commit):

```sh
gh attestation verify bvl-public-source.zip \
  --repo cagdasinalaof/bibliographic-verification-lab \
  --bundle bvl-public-source.intoto.jsonl \
  --source-ref refs/tags/vX.Y.Z --source-digest EXACT_COMMIT \
  --signer-workflow cagdasinalaof/bibliographic-verification-lab/.github/workflows/release-assets.yml \
  --deny-self-hosted-runners
```

## Retrospective release asset verification v1

The originally published v0.1.0-beta.1 tag at `5f2faf9115287ac5d996ad0d2e613e2e433a8456` remains unchanged. Its three original asset digests and original publication timestamp are pinned in the helper. With explicit maintainer authorization, `retrospective-beta` on `main` retrieves exactly those already published bytes, checks their SHA-256 values, and signs them at the **current** signing time with this short, stable custom predicate identifier (a URI identifier, not a required web endpoint). This shorter identifier avoids the GitHub attestation persistence field limit; its schema and limited assertion are documented here. It neither recreates the original archive nor claims SLSA build provenance for the original release. It attaches only the new `v0.1.0-beta.1-retrospective-release-assets.sigstore.json` to the verified old, non-immutable release. All original assets, publication date and source tag remain unchanged. A changed/immutable release, conflict or failed signature verification stops the workflow. The signed predicate explains this limited assertion; verify using the specific custom predicate URI:

```sh
gh attestation verify bibliographic-verification-lab-v0.1.0-beta.1-public-source.zip \
  --repo cagdasinalaof/bibliographic-verification-lab \
  --bundle v0.1.0-beta.1-retrospective-release-assets.sigstore.json \
  --predicate-type 'https://www.cagdasinal.com.tr/bvl/retrospective-v1' \
  --source-ref refs/heads/main --source-digest SIGNING_WORKFLOW_COMMIT \
  --signer-workflow cagdasinalaof/bibliographic-verification-lab/.github/workflows/release-assets.yml \
  --deny-self-hosted-runners
```

The `.intoto.jsonl` encoding is the current documented SLSA tool convention of one Sigstore DSSE bundle JSON object per line: [SLSA migration guide](https://github.com/slsa-framework/actions/blob/main/docs/migration-generator.md#where-the-provenance-ends-up). Both formats are cryptographically verified, not merely renamed.

Official references: [GitHub artifact attestations](https://github.com/actions/attest/blob/1e69f48acb82d1966a394da916b4c1698aa569d6/README.md), [GitHub CLI verifying attestations](https://cli.github.com/manual/gh_attestation_verify), [GitHub release asset API](https://docs.github.com/en/rest/releases/assets), and [OpenSSF Scorecard Signed-Releases](https://github.com/ossf/scorecard/blob/main/docs/checks.md#signed-releases). Scorecard's filename heuristic is not cryptographic verification; the actual verifier is required, and a score increase is not promised.
