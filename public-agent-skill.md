---
name: bibliographic-verification
description: Explain the public Bibliographic Verification Lab prototype, its fictional catalogue-record verification method, and the published smoke-test evidence and limits. This is read-only documentation, not a model execution tool.
---

# Bibliographic Verification Lab

This documentation skill assists readers in interpreting the early-stage civilian research prototype by Çağdaş İNAL. Its research examines model agreement, correctness and independent evidence using fictional bibliographic records. Consult the [public implementation and methods](https://github.com/cagdasinalaof/bibliographic-verification-lab), [public aggregate smoke-test summaries](https://huggingface.co/datasets/cagdasinal/bibliographic-verification-smoke-test-aggregates), and the [public research overview](https://cagdasinal-bibliographic-verification-demo.hf.space/gradio_api/bvl-discovery/overview.html).

## Interpreting the documented method

1. Use only fictional library catalogue records. The fields are title, publication year and page count. The deterministic reference comparator is distinct from model predictions.
2. MATCH denotes agreement on all required fields under the documented rules; REVIEW denotes incomplete data without a confirmed conflict; CONFLICT denotes disagreement in any corresponding nonmissing field and takes precedence over missingness. Check the public rule version before comparing records; do not infer missing evidence.
3. Keep the historical illustrative 24-case runs and subsequent 6-case functional smoke tests separate. Read the public aggregate summaries and report the run date, denominator, model configuration, invalid outputs, and any unavailable evidence. Agreement of models does not establish correctness.
4. Treat the prototype as early-stage engineering and methodological research, not a validated benchmark, human-participant study, generalisable ranking or safety guarantee. Future study remains prospective; human research requires appropriate review and consent.

Do not upload real personal records, credentials, hidden cases or unpublished research. Do not execute or trigger any model, private API, remote endpoint or hosted inference through this skill. It documents public evidence only; it neither grants access nor authorises research actions.
