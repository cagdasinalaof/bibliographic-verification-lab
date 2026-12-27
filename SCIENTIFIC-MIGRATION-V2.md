# Scientific benchmark v2 — isolated candidate

**Status:** offline implementation candidate; no production calls, no deployment, no change to archived results. Civilian fictional bibliographic records only.

## Version boundaries

| Component | Legacy (frozen) | New opt-in |
|---|---|---|
| Comparator | `public-synthetic-v1.0` existing semicolon records, historical exact whitespace/casefold-only rule | `bvl-comparator-nfc-v2.0`: structured object, Unicode NFC before and after casefold, title whitespace trim/collapse, positive whole numeric metadata, null means missing |
| Response | original exactly one label, existing 12-token run constraints | `bvl-response-json-v2.0`: exactly `case_id`, `label`, `confidence`; strict JSON, duplicate keys/wrong ID/non-finite/out-of-range values rejected |
| Metrics | original archived v1.0 counts, retained unchanged | `bvl-metrics-v2.0`: invalid, missing, valid incorrect reported separately; coverage and denominators explicit |

The v2 comparator **does not** perform locale-specific Turkish casing, punctuation replacement, spelling correction or semantic equivalence. Thus composed/decomposed accented and Hangul text are treated alike in v2 but not silently reinterpreted in v1; curly versus straight apostrophes and Turkish dotted/dotless I discrepancies remain conflicts under this explicit rule. Keep the Unicode version and cross-language fixture outputs in manifests. Do not ingest personal or confidential texts.

`benchmark_core.py` stays byte-for-byte unchanged. Do not replace `reference`, `analyse`, `pairwise`, `CASES`, old CSV headings or historical summary strings. **Do not describe old pilot results as having used the new comparator, structured protocol, or confidence data.**

## Integration points

1. **New research mode only:** Add a versioned run manifest with dataset ID/hash, comparator version, response schema, metrics version, app revision, code/prompt hash, model/tokenizer commit, decoding and token cap (choose a suitable explicit cap only after offline mock parser/format validation). Include exact Python and Unicode database versions for the random baseline and normalization. Separate the scoring answer key from the model input; never transmit gold. `compile_v2_cases` returns the separate comparator key for labelled synthetic records, and fails on duplicate IDs. For Tier 5 where a simple rule is not adequate, use independently blinded human adjudication under ethics review. A deterministic reference is not proof of truth outside these synthetic rules.
2. **Fresh legacy runs without changing their prompt:** An optional explicitly named supplementary v2-metrics panel should call `from_legacy_rows` on the just-produced nine-column rows and `analyse_v2` / `pairwise_v2` with matching expected gold. Confidence remains missing; do not rename them as v2 structured responses. Adapter enforces legacy comparator/gold/outcome consistency and duplicate model/case and metadata identity. Existing frozen archive stays unchanged; no automatic historical rescoring. If separately re-analysing original raw records in future, identify it as a secondary analysis, version and cite exact source data.
3. **New structured mode:** Use `V2_RULE` and pass only anonymized/synthetic candidate/evidence plus the case ID per generation. Parse via `parse_prediction_json`; invalid JSON/prose/schema, invalid confidence, duplicate JSON keys and case mismatch yield invalid—not a guessed label. Do not modify current hosted gateway fixed-six/12-token contract without a coordinated separately versioned response endpoint, budget confirmation and provider coverage check; no provider calls in this stage.
4. **Scoring:** Predeclare requested gold IDs to `analyse_v2` so missing transport outputs cannot silently shrink the denominator. `accuracy_all_expected` penalizes missing/invalid as not correct while `incorrect_valid` remains separate; `accuracy_valid_only` is conditional. Per-label recall is correct / expected truth-label cases, valid-only recall and coverage separate. Null means denominator zero, never 0%. Pairwise common is actual shared IDs; valid_common excludes invalid responses. `both_valid_agree` only counts equal legitimate labels. `both_wrong_same_label` is a subset of both-wrong-valid. `joint_error_given_valid_agreement` = both_wrong_same_label / both_valid_agree. Cohen’s kappa is defined only where the chance denominator is positive. A model constant on the common set is flagged; associations are descriptive only, and constant predictors do not support shared-reasoning claims.
5. **Baselines:** Constant predictions for each class and expected uniform random accuracy plus a seeded realized draw on lexicographically sorted IDs. The exact expected shuffled same-label rate among both-wrong rows is computed independently within truth classes (preserves the class mix/marginals); it is a descriptive conditional baseline, not a significance test. Store seed and software version. Add preregistered CI/bootstrap and sample-size planning outside this module as the actual dataset and independent held-out cases become available. Identical deterministic repeats are not independent evidence.
6. **Confidence:** The JSON numbers are model-stated certainty, never authority. Record missing confidence explicitly; Brier score refers to binary correctness, not full multiclass calibration. No claim about human-AI team effectiveness until preregistered human-only, AI-only and combined study arms, independently reviewed consent, ethics and sufficient data.

## Regression tests

Run from the staged directory:

```sh
python -m unittest -v test_benchmark_v2
```

13 grouped, isolated tests validate all 24 frozen cases, explicit NFC handling, positive numerics, missing/conflict precedence, exact JSON schema and confidence validation, duplicate keys/records and inconsistent gold rejection, separate invalid/missing/incorrect outputs, no invalid=invalid agreement, undefined conditional denominators, constant predictor/kappa, seeded baselines, calibration and explicit legacy compatibility. No model, network, gateway, human participant or GPU/API activity.

**Research limitations:** The previous 24-case counts remain a smoke-test record, not evidence of shared reasoning. SmolLM2’s constant MATCH predictions explain the reported agreement structure. A real held-out tiered dataset is still a separate scientific task, not the existing 150-case import fixture. No additional funding or scientific results are claimed by this code.
