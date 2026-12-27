# Candidate immutable local-model revisions

Public official Hugging Face model metadata, checked 27 December 2026. Only metadata was requested; no weights or inference.

| Model | Candidate current repository revision | Metadata last modified |
|---|---|---|
| [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/api/models/Qwen/Qwen2.5-1.5B-Instruct) | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | 2024-09-25 |
| [HuggingFaceTB/SmolLM2-1.7B-Instruct](https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-1.7B-Instruct) | `31b70e2e869a7173562077fd711b654946d38674` | 2025-04-21 |
| [TinyLlama/TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/api/models/TinyLlama/TinyLlama-1.1B-Chat-v1.0) | `fe8a4ea1ffedaf415f4da2f062534de366a451e6` | 2024-03-17 |

These are **future pin candidates**, not proven historical or currently loaded revisions. Do not assign them retrospectively. They are not forced into the current public inference path; model/tokenizer cache, memory, compatibility and actual revision must be checked in an explicitly approved future run. The new public run export records runtime-reported immutable-shaped model/tokenizer revisions or null and labels the status as not pinned. Hosted model versions stay unknown/null unless an immutable provider revision is explicitly reported and verified.

No model change or paid quota change is part of this release. Current Hugging Face ZeroGPU and protected fixed-six hosted gateway rules remain unchanged; no model or provider call was run during this integration.
