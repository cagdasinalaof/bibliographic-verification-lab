# Verified GitHub → Hugging Face / ModelScope release mirroring

GitHub is the canonical source. This workflow is **disabled for publication by default** and does not acquire credentials, create accounts/repos, change hardware, make model calls, consume compute credits, or assert that the external service has approved a grant.

## What is mirrored

- **Hugging Face:** the explicit runtime path allowlist in `scripts/sync_platform_release.py`, plus the MIT licence, GitHub research notes (`BVL-RESEARCH.md`) and a release-integrity marker. The existing Space's root `README.md` remains its actual SDK YAML configuration; `.gitattributes`, settings, secrets, existing provider connections and unrelated files are not replaced or deleted. The currently deployed repository is `cagdasinal/bibliographic-verification-demo`.
- **ModelScope dataset:** only the 24 existing public fictional catalogue fixtures from `benchmark_core.py`, checked independently against the public reference rule. JSON, CSV, descriptive card and licence; not the proposed 150-case study, any blind/participant record, raw model output or private research data.
- **ModelScope Studio:** an optional separate **static** companion that displays the 24 cases, published reference labels and research links. This is not a tested port of the full Hugging Face Gradio/ZeroGPU runtime. Create a free Static Studio and validate its deployment before enabling this target. The current workflow never creates any repository.

Each mirror contains `BVL-SYNC.json`, recording exact source tag, commit, SHA-256 of the signed source archive and each managed file. The mirror is a derived publication, not a new GitHub release attestation. A signed tag does not prove that external runtime inference works. After publish, inspect the resulting live link and build logs separately.

## Validation and publication

The workflow runs on new published releases and can be manually dispatched from protected main. Pull requests are **dry-runs**, with no external credentials. Current source archive bytes are checked against the reviewed tree manifest, GitHub release asset digests, SHA-256 sums, individual Git blobs and the genuine published SLSA bundle via the existing `release_assets.py verify`. It requires the tagged commit to be an ancestor of protected main and a successful exact-commit push run of the offline-regression workflow. Historical Beta.1 retrospective signing is deliberately rejected. The source ZIP is never extracted blindly; only named, bounded paths are staged, and the application code in the archive is never executed.

The deploy jobs use a new scratch clone and re-check the marker, hashes, exact target identifier, current remote head and previously managed files. They make an ordinary Git push to the existing remote's default branch, no forced push or deletion. Stale releases, changed bytes under the same tag, destination drift, missing targets and unexpected paths fail closed. Initial publication requires the previously reviewed exact remote HEAD; later publications check the recorded managed files. Other remote files and history remain intact. Same-source retries are idempotent. After a push, the branch SHA is read back. No credential is stored in a URL, commit, artifact or source; the ephemeral Git askpass accepts authentication prompts only for the fixed, approved host.

## One-time activation (owner action)

1. For HF check its current live Space and review first-mirror differences. For ModelScope create the intended existing repositories, explicitly verify visibility and licence, and confirm the static Studio is free. The owner must confirm each destination and grant only its necessary write rights. Never copy a token into the chat, code, release or a command-line argument.
2. In GitHub Settings → Environments, configure these **separate** environments. Use required reviewers/deployment branch rules as available; permit only protected main and approved release tags. Secrets have the same name but are distinct credential values in each environment. Repository-level enable switches should initially be absent/false.

| GitHub environment | Environment secret | Environment variables | Repository enable switch |
|---|---|---|---|
| `bvl-huggingface-sync` | `BVL_SYNC_TOKEN`: fine-grained HF write access to this Space only | `BVL_EXPECTED_HEAD`: reviewed exact remote SHA | `BVL_HF_SYNC_ENABLED=true` |
| `bvl-modelscope-dataset-sync` | `BVL_SYNC_TOKEN`: ModelScope site token with minimum write access | `BVL_TARGET_REPO`: exact existing `cagdasinal/<dataset>`; `BVL_EXPECTED_HEAD`: reviewed exact remote SHA | `BVL_MODELSCOPE_DATASET_ENABLED=true` |
| `bvl-modelscope-studio-sync` | separate `BVL_SYNC_TOKEN`: ModelScope site token with minimum write access | `BVL_TARGET_REPO`: exact existing `cagdasinal/<static-studio>`; `BVL_EXPECTED_HEAD`: reviewed exact remote SHA | `BVL_MODELSCOPE_STUDIO_ENABLED=true` |

Use a current remote SHA from the repository's file/version page (or read-only git ls-remote). Do not reuse a stale initial head. Existing HF runtime configuration and user-authored remote changes must be reviewed. ModelScope documents site-scoped tokens; repository-scoped access availability must be confirmed in the account console before activation. If ModelScope offers only an account-wide write credential, keep that job disabled until the owner knowingly approves the broader permission or an appropriate limited credential is available. An HF scoped token must not have model inference, billing, other-repository or unnecessary account access.

3. Run the `Synchronise verified public BVL releases` workflow with exact existing signed release tag and **dry_run=true**. Inspect the reviewed platform artifact and first-target difference. Do not treat a dry-run as a published deployment.
4. After the owner approves that destination and initial HEAD, enable the corresponding repository variable and run with dry_run=false; approve each environment where required. Check the resulting remote revision and live runtime state. Future signed releases trigger automatic validation and configured publication; GitHub may suppress release events created by a workflow token, so the same exact-tag manual dispatch is a safe fallback. Do not weaken branch protection or bypass environment review.

For mirror drift, inspect the differing managed file(s) and reconcile by a reviewed source release; do not overwrite a remote history or fake the marker. For rollback, prepare a higher-version, tested, signed release with the desired content. Do not move/reuse historical tags.

## Platform references

- [Hugging Face GitHub Actions](https://huggingface.co/docs/hub/repositories-github-actions)
- [Hugging Face Space Git workflow](https://huggingface.co/docs/hub/main/spaces-github-actions)
- [Hugging Face fine-grained access tokens](https://huggingface.co/docs/hub/security-tokens)
- [ModelScope Hub integration guidance (site-scoped tokens, dataset and Studio Git)](https://www.modelscope.cn/skills/modelscope/ms-hub)
- [ModelScope Studio guidance and token setup](https://modelscope.cn/skills/modelscope/modelscope-studio)

The standard `git` and `git-lfs` tooling on the GitHub Ubuntu runner are used; no third-party deployment action with credential access or dynamically installed packages are required. Actual authenticated publishing is intentionally not exercised until the owner has configured and authorised the relevant target.
