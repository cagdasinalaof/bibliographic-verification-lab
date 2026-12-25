# Bibliographic Verification Lab


**Çağdaş İNAL | Independent research demonstration**


[Open the interactive GPU demonstration on Hugging Face](https://huggingface.co/spaces/cagdasinal/bibliographic-verification-demo)


This educational lab compares selected open-weight language models on the same fictional library catalogue records. It is a transparent illustration of evidence verification and abstention, not a validated benchmark or decision-authority system. It does not contain private research data, books, real personal records, or human-subject responses.


## Features
- Five interface languages: 🇬🇧 English, 🇹🇷 Türkçe, 🇰🇷 한국어, 🇫🇷 Français, 🇨🇳 简体中文 (`locales.py`).
- Localised controls, metric labels, tables and outcome pie charts. Interface language does not alter the English prompts or machine-readable exports. Download results before switching language.
- 24 fixed fictional examples: eight matches, eight missing-evidence reviews, eight conflicts.
- Independent deterministic reference comparator and startup assertions.
- Sequential evaluation of Qwen2.5-1.5B-Instruct, SmolLM2-1.7B-Instruct, and TinyLlama-1.1B-Chat-v1.0.
- Exact label validation, accuracy, macro F1, invalid responses, false conflict flags, missed conflicts and reviews, elapsed inference time, and confusion matrices.
- CSV and JSON checkpoints after each model, including errors without treating failed runs as zero scores.


## Reproducible method
Open the live Space, choose the models and 6, 12 or 24 balanced cases, and run the sequential evaluation. Use the downloadable CSV and JSON to verify each result. The source is compatible with Hugging Face Spaces ZeroGPU. The public demonstration uses fixed prompts and greedy decoding; model-specific chat templates are applied.


## Observed illustrative run (26 December 2026, Türkiye)
All three models completed 24 cases each; 72 responses were processed. Qwen: 11/24 correct; SmolLM2: 8/24; TinyLlama: 0/24 (24 invalid responses). These are observations from one illustrative run, not model rankings or generalizable research findings.


## Multilingual release smoke test
All five languages checked live. Three models completed six cases each (18 responses); localised charts and CSV/JSON checkpoints were produced. This is a functional check, not a new benchmark claim.

## Running the source
The primary supported environment is a Hugging Face Gradio Space with ZeroGPU and the dependencies in requirements.txt. GitHub hosts the source and documentation; it does not supply a live GPU runtime. Use the Hugging Face link above to try the app.


## Limitations
The reference labels are public, the dataset is synthetic, and the model registry is a small subset of Hugging Face models. No calibrated confidence, comparative human performance, or novel scientific claim is established. Future research requires independent held-out examples, repeated runs, version pinning, and appropriate ethics review before participant studies.


Repository content is for inspection; no licence has been selected yet. Third-party models retain their own licences.

