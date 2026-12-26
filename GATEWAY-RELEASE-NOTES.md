# Protected model-comparison panel
- 15 NVIDIA hosted candidates added to the main comparison model list.
- Maximum one hosted model and six fixed records, 12 output-token ceiling.
- Password masked and cleared, no credentials in queue, State, output or repo.
- Exact verified HTTPS Worker route pinned; non-secret deployment variable must match.
- Public local workflow and custom record sandbox unchanged.
- Cloudflare selection remains disabled unless its backend entitlement is verified and explicit config is set. HF hosted remains catalog-only.
- 27/27 offline tests passed; no actual API calls or authentic operator credentials used in tests.

## Session and personal quota release
- 30-minute server-issued authenticated sessions, explicit logout and admin-only operational records. Passwords are cleared; only server-side short-lived session tokens persist, and token digests are stored in D1.
- Per-account 60 attempted API calls per UTC day, separate Cloudflare cost guard and existing guest lifetime caps. Unattempted reservations refunded after partial responses.
- Two NVIDIA Gemma endpoints returning HTTP 404 are rejected before reservation. No provider substitution.
- Verify database migration before deployment. Test with Node 24+ using `node gateway/test_session.mjs` and `node gateway/test_quota_users.mjs`; provider calls are mocked.

## Model availability and administrator dashboard
- Current Cloudflare registry checked: 12 eligible candidates, 17 older candidates rejected before quota reservation. NVIDIA Gemma 3 4B and 12B remain unavailable; catalogue membership does not imply success.
- Responsive account/language cards, gold sign-in controls and five-language administrative view. Only an authenticated admin may fetch dashboard data; sign-out clears it.
- Admin dashboard shows roles, usage, session duration, run history and separate opt-in visitor aggregates. No raw IP or private credential values are returned; network pseudonyms are counted approximately across the last 24 hours, not associated with user accounts.
- All five gateway mock test suites passed; live guest denial was confirmed without spending inference quota.
