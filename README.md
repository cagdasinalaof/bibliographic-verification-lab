# Bibliographic Verification Lab

[![Offline regression tests](https://github.com/cagdasinalaof/bibliographic-verification-lab/actions/workflows/offline-ci.yml/badge.svg?branch=main)](https://github.com/cagdasinalaof/bibliographic-verification-lab/actions/workflows/offline-ci.yml)

<p align="center"><img src="bvl-showcase-banner.svg" alt="Bibliographic Verification Lab — early-stage research prototype. Confidence is not authority." width="100%" /></p>

<p align="center"><strong><a href="https://huggingface.co/spaces/cagdasinal/bibliographic-verification-demo">Open the live laboratory ↗</a></strong> · <a href="#research-project-dynamic-decision-authority-between-humans-and-artificial-intelligence">Research programme</a> · <a href="#reproducible-method">Method</a> · <a href="#live-prototype-smoke-test-27-december-2026">Latest smoke test</a> · <a href="#licence">Licence</a> · <a href="https://github.com/cagdasinalaof/bibliographic-verification-lab/discussions/56">Research collaboration</a></p>

| 24 fixed synthetic cases | 3 local model families | 5 interface languages | MIT-licensed demo code |
| :---: | :---: | :---: | :---: |
| MATCH · REVIEW · CONFLICT | Qwen · SmolLM2 · TinyLlama | EN · TR · KO · FR · ZH | Research prototype, not a validated benchmark |

**Çağdaş İNAL · Project owner, lead developer and maintainer**  
Independent researcher and software developer.


This educational lab compares selected open-weight language models on the same fictional library catalogue records. It is a transparent illustration of evidence verification and abstention, not a validated benchmark or decision-authority system. It does not contain private research data, books, real personal records, or human-subject responses.

## Researcher's motivation

**Çağdaş İNAL — independent researcher, in his own words (English rendering):**

I want to understand how dependent people are becoming on artificial intelligence today, and how justified that dependence is. AI can process data faster than we can. But is it processing that data correctly? Can it recognise that a decision which appears wrong today might lead to the right outcome five moves or five months later? Think of a game of chess. A move that seems wrong at the time may be the right one when we consider the next ten moves. Something similar can happen in decisions influenced by economic conditions, market movements or the weather. AI may judge a decision to be wrong on the basis of the available data, while a human may reach a different conclusion through past experience and an understanding of changing circumstances. Of course, humans can be wrong too. This is where my research begins. How justified and ethical is it to remove the human factor entirely and hand control over to AI? At what point should a human challenge an AI decision? And under what circumstances should AI question a human decision?

These questions describe the researcher's motivation, not validated experimental findings. The present prototype remains restricted to fictional bibliographic records; it does not automate financial, weather or other real-world decisions.

## Software quality and contribution evidence

- [Early software beta v0.1.0-beta.1](https://github.com/cagdasinalaof/bibliographic-verification-lab/releases/tag/v0.1.0-beta.1) — historical prerelease.
- [Offline regression workflow](https://github.com/cagdasinalaof/bibliographic-verification-lab/actions/workflows/offline-ci.yml) and [CodeQL analysis](https://github.com/cagdasinalaof/bibliographic-verification-lab/actions/workflows/github-code-scanning/codeql) — current test and static-analysis records, not a guarantee of security.
- [GitHub-native signed source provenance](https://github.com/cagdasinalaof/bibliographic-verification-lab/attestations/87509393) — SLSA v1 attestation for the exact public source and manifest at commit `6ac51fab19d9da2602042c268a6144d04787ad7f`, not a signature of the prior beta release or newer commits. [Successful build/attestation workflow](https://github.com/cagdasinalaof/bibliographic-verification-lab/actions/runs/52140517118).
- [Local coverage-guided parser test evidence](FUZZ-TEST-EVIDENCE.md) — bounded synthetic local Atheris test only, not a model run or an OpenSSF certification.
- [Generated metadata regression tests](qa/property/README.md) — pinned test-only property harness and scoped local result; see the actual CI workflow for automated run status.
- [Independent volunteer code-review invitation](https://github.com/cagdasinalaof/bibliographic-verification-lab/issues/33) — constructive independent review and reproducibility contributions are welcome.

## Research project: Dynamic Decision Authority Between Humans and Artificial Intelligence

**Research question:** When should an AI system make a bounded decision, defer to a human, or ask for independent review of a human decision?

**Confidence is not authority.** A confidence score or agreement between models is not enough to justify acting on uncertain evidence, especially when the consequences are difficult to reverse. Humans and AI may make different mistakes, or both may agree on the same incorrect result. The project examines how independent evidence, uncertainty, error costs, the cost of waiting, reversibility and reviewer capacity can inform decisions about who has authority to act.

### Why this laboratory exists

The Bibliographic Verification Lab is an early-stage research prototype for a deliberately narrow, reproducible civilian use case: checking fictional catalogue metadata. It offers a safe way to explore independent reference checks before moving to more demanding research settings. The app compares candidate records with source evidence using a deterministic reference and the three labels `MATCH`, `REVIEW` and `CONFLICT`. Keeping the reference separate from model prompts makes it possible to measure whether model agreement corresponds to actual correctness.

### Evaluation architecture

<img src="bvl-evaluation-architecture-gold.svg" alt="Synthetic candidate and evidence records feed independent reference calculation and AI model evaluation; labels are compared and metrics are audited." width="100%" />

The conceptual workflow shows the present synthetic evaluation rather than delegated real-world decision authority. The reference and model prompts remain independent; shared mistakes and missed reviews are measured explicitly.

### Conceptual research map and branch explorer

This English-language concept map was generated with NotebookLM from the public research documentation and reviewed for consistency with the project scope. It separates the pilot, planned phases and intended outputs. It does not represent a theory validated by experimental evidence.

**Confidence is not authority.** GitHub README supports native disclosure controls, not an executable network graph. Expand any of the seven branches below using the disclosure controls (mouse, touch, or keyboard).

<details>
<summary><strong>Research question and core focus</strong></summary>

- Decision authority: bounded AI decisions, human deferral, or independent review
- Evidence and uncertainty: error costs, waiting costs, reversibility, and independent evidence
- Reviewer capacity: factoring human capacity and limitations into decision authority

</details>
<details>
<summary><strong>Evidence and reference protocol</strong></summary>

- Fictional catalogue records: narrow, reproducible civilian use case
- Deterministic reference: kept separate from model prompts to measure actual correctness
- Evaluation labels: MATCH, REVIEW, and CONFLICT

</details>
<details>
<summary><strong>Independent model comparison and shared errors</strong></summary>

- Model evaluation: comparing Qwen2.5-1.5B-Instruct, SmolLM2-1.7B-Instruct, and TinyLlama-1.1B-Chat-v1.0
- Agreement limitations: consensus does not establish truth or actual correctness
- Joint-error findings: models sharing identical wrong predictions

</details>
<details>
<summary><strong>Pilot limitations and scope</strong></summary>

- Early-stage prototype: not a validated benchmark, decision-authority system, or model ranking
- Exclusions: no private research data, real personal records, human subjects, funding guarantees, or military applications
- Observed pilot results: distinguished from planned future research and generalizable findings

</details>
<details>
<summary><strong>Phase 1 AI-only evaluation (Jan–Feb 2027)</strong></summary>

- Dataset expansion: initial target of 150 synthetic cases, subject to resources
- Protocol definition: independent reference labels, version pinning, and repeat tests
- Error analysis: analyzing joint errors and model family comparisons

</details>
<details>
<summary><strong>Phase 2 conditional human–AI study (Jun–Jul 2027)</strong></summary>

- Participant involvement: voluntary human participants with informed consent
- Ethics and protection: independent ethics review and protected study records
- Review comparison: comparing human and AI decisions, cost, and review accuracy

</details>
<details>
<summary><strong>Planned reproducible outputs</strong></summary>

- Protocols and data: reproducible evaluation protocol and shareable synthetic data
- Source code and results: source code releases and aggregate model results
- Academic dissemination: manuscript for independent academic review

</details>

<details>
<summary>View original NotebookLM visual map (English)</summary>

[![Original conceptual research map: confidence is not authority, with seven expandable branches transcribed in text above.](bvl-conceptual-research-map.png)](bvl-conceptual-research-map.png)

[Open the original map at full resolution](bvl-conceptual-research-map.png).

</details>

### Research scope and objectives

- Investigate independent agreement, shared errors, missed conflicts, unnecessary review requests and correction rates rather than merely comparing accuracy.
- Separate probability of correctness from permission to act; study when an additional independent check or human review may be warranted.
- Compare multiple model families and capability tiers using identical, appropriately versioned cases and documented settings.
- Build reproducible synthetic datasets, transparent evaluation protocols and auditable result records, including negative and inconclusive findings.
- Investigate bidirectional human–AI review in a later, appropriately approved study. Neither human nor AI reviewers are assumed infallible.

### Planned research phases

| Phase | Timing (planned) | Work and evidence |
| --- | --- | --- |
| 1 — AI-only evaluation | January–February 2027 | Develop a larger synthetic dataset (initial target 150 cases, subject to design and resources); define independent reference labels; compare model families, repeat tests, record model versions and analyse joint errors. |
| 2 — Human–AI study | June–July 2027, conditional | Voluntary human participants, informed consent, appropriate independent ethics review and protected study records; compare human and AI decisions and the cost and accuracy of review. |
| Synthesis and dissemination | Following evaluation | Independent expert scrutiny, analysis of limitations, reproducible aggregate findings, an academic manuscript for independent review and documented source releases. |

These are research plans, not completed studies. Timing and scope depend on funding, model access, ethics review and the findings of earlier phases.

### Expected outputs and contribution

We intend to publish a reproducible evaluation protocol, appropriately shareable synthetic data, source code, aggregate model results and a manuscript for independent academic review. This work may help identify circumstances in which automated agreement is insufficient and decisions should receive further scrutiny. It does not currently establish a validated decision-authority algorithm, a causal safety benefit, human–AI complementarity or a model ranking.

### Responsible research and public access

The prototype contains fictional catalogue records only. The public app is not intended to collect personally identifying information, medical records, private manuscripts or human-subject data. Access to private member workspace functionality is separate and must be authorised; credentials, member data and unpublished research material are excluded from the public code. A future participant study must wait for appropriate independent ethics review and consent. Publication and grant awards are not guaranteed.

[Try the early-stage prototype on Hugging Face](https://huggingface.co/spaces/cagdasinal/bibliographic-verification-demo) · [Support the research via Manifund](https://manifund.org/projects/dynamic-decision-authority--phase-1-review-reliability-lab) (funding request, not an awarded grant).


## Research access and transparency — recorded 28 December 2026

The MiniCPM Spark Initiative Academic Research Track confirmed that the project passed preliminary review on 28 December. This advances the application, but is **not** a final academic scholarship award or a received funding allocation.

- **ModelScope:** eligible to request up to 10,000 platform credits, valid for three months from activation. Account profile and email verification are complete; resource registration is pending. Programme credits have not been received or activated.
- **ModelBest (updated 30 December 2026):** the international account is registered. The dashboard shows 100 trial credits and 10 daily check-in credits, with no purchased credits. The academic API-credit matching form was submitted and acknowledged; the research allocation is still pending.
- **Optional referral:** [Explore ModelBest / MiniCPM (referral link)](https://platform.modelbest.ai/console/login?ref=F5F29B34). If a new user registers through this link and completes phone verification, the project account may receive 50 platform credits, valid for 30 days. This is not a cash donation or a requirement to use BVL, and does not imply sponsorship or endorsement.
- **AMD:** the global AI Developer Program profile and ROCm training registration are complete, with 100 profile points. An eligible general US$100 cloud-credit offer has not been activated and is not a project-specific grant. A separate China-region developer identifier remains unverified.
- **Groq:** additional complimentary research allocation was unavailable because shared infrastructure was at capacity. Reserved enterprise capacity starts at US$176,000 annually; this is not a BVL cost estimate, award or accepted paid service. Groq indicated it could notify us when more capacity becomes available. No additional research credits were awarded.
- **Cerebras and Verda:** support confirmed that the relevant complimentary research-access initiative / free-credit programme is currently unavailable; no credits were awarded through these enquiries.
- **Featherless AI:** the research enquiry was declined on eligibility grounds: its compute sponsorship is reserved for teams training open-weight language models from scratch, whereas our work evaluates existing models. No sponsorship or compute credits were awarded; no paid services were purchased.

These are summaries of recorded communications and account status, not endorsements. No separate cash value has been assigned to platform credits. The personal research allocation and confirmed external-support total are unchanged. The updated five-language Research Support cards document these distinctions. The live Space is deployed separately; a source commit does not itself establish live deployment.


## Features
- Custom fictional catalogue-pair sandbox, separate from the frozen teaching set: type title, year and page count; compare independent model responses with a deterministic reference. Do not enter private or real-person information.
- Pairwise agreement audit: common cases, identical predictions, both correct, both wrong and exclusive correctness. Agreement is not evidence of truth. Invalid outputs count as incorrect.
- Reproducibility metadata: rule SHA-256, model revision where available, library versions and generation parameters in JSON.
- Five interface languages: 🇬🇧 English, 🇹🇷 Türkçe, 🇰🇷 한국어, 🇫🇷 Français, 🇨🇳 简体中文 (locales.py).
- Localised controls, metric labels, tables and outcome pie charts. Interface language does not alter the English prompts or machine-readable exports. Completed results and downloads are retained across display-language changes.
- 24 fixed fictional examples: eight matches, eight missing-evidence reviews, eight conflicts.
- Independent deterministic reference comparator and startup assertions.
- Sequential evaluation of Qwen2.5-1.5B-Instruct, SmolLM2-1.7B-Instruct, and TinyLlama-1.1B-Chat-v1.0.
- Exact label validation, accuracy, macro F1, invalid responses, false conflict flags, missed conflicts and reviews, elapsed inference time, and confusion matrices.
- CSV and JSON checkpoints after each model, including errors without treating failed runs as zero scores.

## Reproducible method
Open the live Space, choose the models and 6, 12 or 24 balanced cases, and run the sequential evaluation. Use the downloadable CSV and JSON to verify each result. The source is compatible with Hugging Face Spaces ZeroGPU. The public demonstration uses fixed prompts and greedy decoding; model-specific chat templates are applied.

## Observed illustrative run (26 December 2026, Türkiye)
All three models completed 24 cases each; 72 responses were processed. Qwen: 11/24 correct; SmolLM2: 8/24; TinyLlama: no valid labels (24/24 invalid responses; 0/24 correct under the historical convention). The balanced set contains eight truth labels of each class; a constant MATCH predictor therefore scores 8/24 (33.3%), the same aggregate count as SmolLM2. This is a descriptive baseline, not proof of the actual predictions. Distinguish invalid format from incorrect valid predictions and provider failures. These observations are not model rankings or generalisable research findings.

## Live prototype smoke test (27 December 2026)

Six fixed fictional records were evaluated on the updated public ZeroGPU interface. This is a functional smoke test, separate from the 24-case illustrative run above. No paid API calls were made.

| Local model | Execution | Correct / valid cases | Accuracy |
| --- | --- | ---: | ---: |
| Qwen2.5-1.5B-Instruct | Completed | 3 / 6 | 50.0% |
| SmolLM2-1.7B-Instruct | Completed | 2 / 6 | 33.3% |
| TinyLlama-1.1B-Chat-v1.0 | Free GPU quota exhausted | No output | Not scored |

Qwen and SmolLM2 agreed on five of the six cases. Both were correct on two cases, both were wrong on three, and only Qwen was correct on one. The new run illustrates the value of independent checking; the failed request is not a zero-accuracy model result. CSV/JSON checkpoints were generated for the completed records. Hosted model availability and full mobile/file-import regression testing remain separate checks.

## Multilingual release smoke test
All five languages checked live. Three models completed six cases each (18 responses); localised charts and CSV/JSON checkpoints were produced. This is a functional check, not a new benchmark claim.

## Joint-error illustration
A repeat on 24 shared cases found Qwen and SmolLM2 agreed on 19 predictions; both were correct on 8 and both wrong on 13 (11 identical wrong labels), with Qwen alone correct on 3. A new fictional page-count mismatch also produced wrong predictions from both models. This illustrates why consensus does not establish correctness; a constant-label predictor can generate apparent agreement, and the approved aggregate archive does not contain complete per-case predictions for independent reconstruction of the historical label distribution. Neither observation establishes shared reasoning, human-AI complementarity or generalisation. Custom runs are not part of the fixed benchmark.

## Running the source
The primary supported environment is a Hugging Face Gradio Space with ZeroGPU and the dependencies in requirements.txt. GitHub hosts the source and documentation; it does not supply a live GPU runtime. Use the Hugging Face link above to try the app.

## Limitations
The reference labels are public, the dataset is synthetic, and the model registry is a small subset of Hugging Face models. Historical v1 title normalisation uses whitespace collapsing and Unicode case-folding, without explicit canonical NFC normalisation; v2 defines NFC explicitly. The comparator change is prospective, not a retrospective re-score. No calibrated confidence, comparative human performance, or novel scientific claim is established. Future research requires independent held-out examples, repeated runs, version pinning, and appropriate ethics review before participant studies.

## Licence
The published demonstration software and its associated documentation in this repository are available under the [MIT License](LICENSE). Third-party models and dependencies retain their respective licences. Private research materials, manuscripts and blind evaluation records are not included or licensed by this repository.

## Hosted provider catalogue and private operator workflow (source release)

The public Gradio demo still runs the original three local models on the same
24 fictional catalogue cases. The **Model catalogue** tab remains visible in all five interface languages.
A protected hosted model selector is additionally available in Model Comparison;
no provider API key is entered in the public interface.
The catalogue does not perform network requests. It distinguishes the model
provider and exact public identifier, compatible task, documented/current
availability and whether remote calls are enabled. No listed model has been
tested live in this source release.

### Catalogue scope and sources (snapshot 26 December 2026)

- **NVIDIA NIM**: the union of the 33 identifiers returned by
  [NVIDIA's current model catalogue](https://integrate.api.nvidia.com/v1/models)
  and 55 identifiers in the
  [official LLM API reference](https://docs.api.nvidia.com/nim/reference/llm-apis).
  The union includes 81 identifiers (not 81 tested models). Only documented
  text/chat-compatible models present in the live snapshot (and manually
  classified current multimodal chat entries that can accept text) are potential
  candidates for a private run. Dedicated embeddings, guards, PII extraction,
  translations and specialised decisions APIs are shown but not callable.
- **Cloudflare Workers AI**: 78 model identifiers from the
  [official catalog](https://developers.cloudflare.com/workers-ai/models/) and
  [pricing documentation](https://developers.cloudflare.com/workers-ai/platform/pricing/).
  Pricing-listed older models may no longer be accessible. Account access is
  untested. Paid-only, gated, specialist-task and missing verified token-rate
  entries are deliberately blocked. The separate zero-shot Clef decision and
  Clairic extraction interfaces are not comparable to the exact-label chat
  protocol and are not silently called as ordinary chat models.
- **Hugging Face Inference Providers**: six explicitly documented, provider-pinned
  example routes, not the whole ever-changing HF catalogue.
  [Chat API](https://huggingface.co/docs/inference-providers/en/tasks/chat-completion)
  and [Hub API](https://huggingface.co/docs/inference-providers/en/hub-api).
  The read-only discovery command below lists the provider's current broader
  catalogue without automatically enabling unfamiliar model IDs.
- NVIDIA NIM's [Nano Omni](https://build.nvidia.com/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning)
  may accept text input; this study sends only fictional text.
  Unavailable or incompatible models are never assigned an artificial score.

### No-cost dry-run on your own authorised computer

With Python 3.10+, the following standard-library-only CLI requires no API keys
or dependencies for local cataloguing, planning, or tests:

```sh
python hosted_operator.py catalogue
python hosted_operator.py run --model "NVIDIA NIM:nvidia/nemotron-3.5-lightning-30b-a3b" --model "Cloudflare Workers AI:@cf/meta/llama-3.2-1b-instruct" --cases 6
python -m unittest discover -p test_hosted.py -v
```

Dry-run shows the fixed case count, request caps, generation settings and
estimated Cloudflare neurons. It sends **zero requests**. To check currently
advertised model metadata, an authorised operator may explicitly run
`python hosted_operator.py discover nvidia` or
`python hosted_operator.py discover hf`. These are GET catalogue lookups only;
they do not send prompts or automatically expand the executable model allowlist.
Update and review the pinned catalogue before evaluating newly discovered IDs.

### Credentials and execution

**Do not put keys in this public repository, browser JavaScript, screenshots or
the public Gradio Space.** Do not paste API secrets into chat. A local authorised
operator can set private environment variables through the OS secret manager:

| Variable | Purpose |
|---|---|
| `NVIDIA_API_KEY` | Scoped NVIDIA credential, only for NIM |
| `HF_TOKEN` | Fine-grained Inference Providers permission |
| `CLOUDFLARE_ACCOUNT_ID` | Account identifier for Workers AI |
| `CLOUDFLARE_API_TOKEN` | API token scoped to Workers AI and the required account |
| `BVL_HOSTED_ENABLED` | Exactly `1` to permit private runs |
| `BVL_ALLOWED_MODELS` | Comma-separated exact registered model keys, independently approved |

Hosted requests through the protected panel require the exact server-side HTTPS gateway, operator authentication, a fixed synthetic sample and quota confirmation. The private CLI remains separate. Private CLI
execution additionally requires an explicit `--execute --confirm-credits`
and a fresh private output folder. That confirmation means the operator
checked account terms, credits, free allocation/paid status, and applicable
pricing; it does not guarantee no cost. Do not execute if billing or limits
are unclear. No credit awards or free quotas are assumed.

Cloudflare currently advertises **10,000 neurons/day** free (reset at 00:00
UTC); extra usage on a paid account may be billed at **$0.011 / 1,000 neurons**.
Some frontier models require paid billing and are blocked in this release.
Cloudflare runs require `--cf-neurons-left` with the manually verified remaining
quota, at most 10,000; the program compares a conservative input-byte/template
allowance and output-token ceiling with the documented rates. This is a
planning estimate, not actual tokenisation/account-level quota enforcement.
The operator should use an account verified to be on the free plan or an
independently enforced budget and check the usage dashboard immediately
before/after any run. Other services have their own quotas and terms.

Once authorised and configured, an explicit private run might look like:

```sh
python hosted_operator.py run --model "Cloudflare Workers AI:@cf/meta/llama-3.2-1b-instruct" --cases 6 --cf-neurons-left 1000 --execute --confirm-credits --output-dir private-run-001
```

Choose 6, 12 or 24 fixed cases; at most **24 total requests per invocation**
and one request per case/model. No automatic retries, model substitution or
fallback. Strict fixed hosts, no HTTP redirects, 30-second request timeout,
bounded response and generation size. Invalid completed model outputs count
as incorrect; API/network/payment/authentication/limit failures halt that
model and are explicitly logged, **not counted as zero accuracy**. Partial
runs are recorded without leaderboard scores; completed runs share the
original exact label parsing and metric functions. The private output folder
contains CSV predictions and JSON metrics/checkpoints with requested model,
reported model if returned, finish reason, returned token usage, rule hash,
generation limit and failure categories. It does not store tokens/headers
or private reasoning traces. Only the pre-defined synthetic cases can be
sent. The custom-record public sandbox remains local-only.

To add authenticated hosted operation to a Space later, provision a **separate
private operator Space**, restrict membership to the research operator, place
keys in the Space's **Settings → Secrets**, and implement server-side identity
verification and allowlist, persistent daily request/budget controls,
account/provider rate checks, and audit logs. Public deployment must retain
read-only model browsing and local inference. A hidden UI control, a front-end
password box or an API name setting is not authentication; do not expose the
credential-bearing code path through a publicly accessible Gradio event. This
source release deliberately does not deploy a private Space or start paid
services. Live integration must be separately verified once authorised.

### Validation

The offline test suite covers existing 24 cases and local model registry,
catalogue completeness against the NVIDIA snapshot, five language presentation,
private execution and model allowlists, paid-only and unverified model blocking,
fixed prompts, mock responses from all three providers, consistent CSV/JSON
metrics and token usage, transport-error handling, invalid outputs, Cloudflare
quota estimate and unsafe account identifier checks. This is not a live API
or GPU benchmark; model accuracy in mocked tests is test fixture behaviour,
not observed AI performance.


## Protected gateway model comparison (integration source release)

The main Model Comparison list now includes the three original local models
and 15 current NVIDIA candidates from the validated registry. Select at most
up to ten hosted models alongside any local models; the comparison is restricted to
the same six fixed cases and a 12-token completion ceiling. For local-only
runs, 6/12/24 cases remain available. The gateway accepts only approved
provider/model IDs; no free-text prompt, reference data or arbitrary URL is
sent. The separate custom-record sandbox remains local-only.

The hosted section requires a valid operator session or username and masked password plus
an explicit quota/terms confirmation. The Gradio synchronous gateway callback
does not queue credentials, clears them after submission and stores only
validated result/audit data. The queued local GPU callback receives no
credentials. API credentials remain exclusively in the secured backend,
never in the Space, repository, browser JavaScript or exported data.

A deployment administrator sets the **non-secret** Space variable
`LAB_GATEWAY_URL` to the exactly pinned HTTPS gateway route; without an exact
match the client is disabled. The gateway itself independently verifies
operator authentication and enforces per-account daily limits plus separate provider protection. Cloudflare is off by
default; after backend entitlement and free-plan quota are verified, the
administrator can opt in using `LAB_GATEWAY_CLOUDFLARE_ENABLED=1` and an
explicit comma-separated `LAB_GATEWAY_ALLOWED_MODELS` list of exact existing
registry keys. Paid-only, gated or unverified entries remain excluded.
HF hosted routes remain catalogued, not connected to this gateway.

Gateway JSON results are checked against provider/model, fixed case ID, all
evidence, reference label and exact output schema, and local metrics are
recomputed. Failed HTTP/auth/availability requests are not model predictions;
partial rows are retained without aggregate or pairwise score. No automatic
retries or fallback provider. Credentials are never logged by client code or
included in result files.

Offline validation: 27/27 original and gateway tests passed using mocked
transport only (14 existing tests and 13 additional tests). Run:

```sh
python -m unittest discover -p 'test_*.py' -v
```

Neither these mocked results nor a catalogue listing constitute observed
hosted-model accuracy, quota access or independent scientific evidence.

### Grouped academic model registration

Provider-specific accordion sections retain 3 local models, 13 currently selectable NVIDIA NIM, 29 quota-eligible Cloudflare candidates and 6 disabled Hugging Face hosted definitions. Select-all/clear actions are available for enabled groups; the run button and server both enforce at most ten hosted models. Each remote model uses the same six fixed cases, so ten models reserve 60 gateway calls; remaining daily quota can stop a batch earlier. A partial response or authentication/quota failure stops further hosted requests. All scored results use identical cases, while failures remain unscored. The protected HTTPS endpoint and server-side credentials remain unchanged.


## 2026-12-26 live UI and gateway update

The [live Space](https://huggingface.co/spaces/cagdasinal/bibliographic-verification-demo) is deployed separately; this section documents the 26 December source release. Newer live changes are verified and then synchronised through source releases. This update aligns the header and panels, avoids duplicate navigation on language switches, preserves successful results, and adds sign-in/sign-out, a short-lived server-side session and an admin-only dashboard with users, roles, quotas, session duration, model runs, and separate opt-in aggregate visitor analytics. Daily hosted application quota is 60 attempted API calls per account, not shared across users; six cases per model. Unattempted reservations are returned, and a separate conservative Cloudflare cost guard remains in force. Provider limits still apply independently. NVIDIA Gemma 3 4B and 12B returned HTTP 404 and are temporarily not executable; they are retained transparently as catalogue entries. 17 retired or absent Cloudflare candidates are not executable (12 current candidates remain; their inference availability is not yet universally verified). No paid plan is enabled by this release. Do not enter real records, private data, or API keys in the UI.

## Scientific v2 and accessible research interface (27 December 2026)

The live prototype now includes supplementary versioned metrics for **new** evaluation runs and keyboard-accessible navigation: five interface languages, section deep links, mobile menus, focus restoration and a clearly labelled archived-results link. Runtime source is synchronised with Hugging Face Space revision [`bcbb605`](https://huggingface.co/spaces/cagdasinal/bibliographic-verification-demo/tree/bcbb6053ed01affb0b0e986f9418c7ed9a956ca1). Offline synthetic regression tests and live navigation checks were completed without invoking models or consuming provider credits.

- [Scientific migration and limitations](SCIENTIFIC-MIGRATION-V2.md): the original comparator, prompts and archived results remain frozen. Supplementary metrics distinguish invalid, missing and incorrect outcomes, with explicit denominators, coverage, joint-error and baseline measures. They do not establish independent model reasoning, calibrated confidence, or generalisability.
- [Offline batch runner](BATCH-RUNNER-V2.md): the separate v2 structured-response protocol and checkpointed runner support planning and approved local synthetic fixtures only. No real-model adapter, live provider access or automatic publication is enabled by this runner.
- [Model revision candidates](MODEL-PINS-CANDIDATES.md): candidate revisions are not confirmed execution pins. Review and freeze the proposed 150-case dataset, reference key, model/tokenizer revisions, settings and research protocol before conducting a genuine new evaluation. The 150-case study dataset and private gold labels are not published in this repository.

This release does **not** represent a new scientific inference run, a model ranking, completed human-participant research or a validated benchmark. Any protected hosted execution remains subject to legitimate authorisation, provider credit and quota safeguards. Phase 2 remains conditional upon appropriate independent ethics review and consent.

## Public discovery

- [Static research overview](https://cagdasinal-bibliographic-verification-demo.hf.space/gradio_api/bvl-discovery/overview.html) — accessible, no JavaScript or inference required.
- [Interactive lab](https://cagdasinal-bibliographic-verification-demo.hf.space/) — separate canonical application URL.
- [Sitemap](https://cagdasinal-bibliographic-verification-demo.hf.space/gradio_api/bvl-discovery/sitemap.xml) — lists the static overview within this path scope.
- [RSS](https://cagdasinal-bibliographic-verification-demo.hf.space/gradio_api/bvl-discovery/rss.xml) — curated public project updates.
- [LLM summary](https://cagdasinal-bibliographic-verification-demo.hf.space/gradio_api/bvl-discovery/llms.txt) and [extended summary](https://cagdasinal-bibliographic-verification-demo.hf.space/gradio_api/bvl-discovery/llms-full.txt) — optional machine-readable aids.

The managed Gradio SSR host intercepts conventional root discovery URLs. Use the exact prefixed resource URLs above. Search-engine and AI indexing are not guaranteed.
