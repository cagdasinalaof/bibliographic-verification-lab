# Protected model comparison gateway

Authenticated fixed six-case synthetic evaluation. The hard limits are 60 provider calls per UTC day and 30 authentication attempts per 15-minute global bucket. No upstream credentials are exported.

Deploy worker.mjs with D1 binding DB and Workers AI binding AI. Store only encrypted Worker Secrets NVIDIA_API_KEY and LAB_ACCESS_PASSWORD. CF_FREE_ENABLED is false until free-tier eligibility is verified. Create the database schema from schema.sql. Keep preview endpoints disabled. Never commit secrets, arbitrary prompts or authorization headers. The username admin is lab-only. Run mocked tests with node test_worker.mjs.
