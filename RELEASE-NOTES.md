# Bibliographic Verification Lab — hosted model catalogue source release
**26 December 2026 | Public catalogue source release**

- Existing three local Hugging Face models, 24 fictional records, five
  interface languages, charts, custom sandbox and export formats preserved.
- 168 public registry entries, grouped by provider: 3 local HF, 81 NVIDIA,
  78 Cloudflare Workers AI, 6 exact HF hosted routes.
- All 33 identifiers returned by NVIDIA's current public /v1/models snapshot
  preserved, plus the official LLM API documentation entries. 15 current
  compatible chat candidates; 42 documented but absent from current live
  listing; 24 excluded/unverified specialised models.
- Cloudflare: 29 pricing-listed candidates (access untested), 10 paid-only
  blocked, two gated blocked, one unverified rate blocked, 36 incompatible.
- Separate private CLI for matched fixed-case comparisons and audit exports.
- External calls disabled by default and absent from public Gradio UI.
- 14/14 mocked/offline tests pass. Python syntax and dry-run pass.
- No actual provider calls, new charges, model performance figures, keys; no hosted calls or
  live deployments. Live GPU and hosted API behaviour must be verified
  separately after authorisation.

For an existing Hugging Face Space, preserve its YAML README metadata and
runtime settings; add the new Python modules and JSON snapshot alongside
app.py. Deploy the public read-only catalogue first, without secrets.
