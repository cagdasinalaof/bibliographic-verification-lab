# V2 terminology and accessibility — scoped regression record

Scope: public UI text and navigation only. No change to authentication, guest access, quotas, provider integration, database settings, scientific comparator or scoring algorithms, published aggregate bytes, dataset confidentiality or retention. This is not a new scientific result or independent security certification.

## Reproduced on the deployed V2 base

Direct protocol route and full reload at the public Space app preserved the section/hash and focused the protocol heading. Language switching preserved the active section; a full reload used the default English locale. The generic document title did not identify the active section. The always-visible back-to-top button reached scroll position zero but left keyboard focus in a floating control. The existing metrics explanation described the distinction between invalid outputs and failures but lacked a user-facing glossary for denominator and kappa interpretation. No guest private-payload exposure was observed; detailed archive and dataset manager remained locked. These are browser observations, not a claim to have exhaustively security-tested every live endpoint.

## Scoped improvement

- Localized document titles from the active public navigation item. Direct hash route, browser back/forward and language updates remain supported. No new cookie, local storage, tracking or cross-origin navigation.
- Back-to-top retains the requested always-visible arrow, closes open mobile selectors, returns scroll position to zero and places keyboard focus on the current navigation item (desktop) or hamburger (mobile). It does not change section or route.
- Public research protocol includes a versioned five-language metric glossary with valid/invalid/unscored, coverage and denominator, agreement, joint error, Cohen kappa (including negative values), baseline, model-stated confidence and null/scope definitions. Historical public results explicitly identify unverified model revisions and lack of independent human adjudication. It does not include hidden answers or unpublished cases.
- Historical numbers/unknowns are unchanged. The deterministic comparison rule remains a narrow reference; independent blinded label review remains pending for the new private synthetic 150-case draft. Future candidate model revision hashes do not retrospectively identify historical inference runs. No DOI or claim of scientific validation.

## Validation

81 dependency-free Python tests passed, 13 JavaScript test files passed, and the expanded public archive approval/validation regressions passed with network connections explicitly blocked. Mocked tests cover five localized glossary renders, guest/member isolation, existing historical aggregate bytes, title update, route/history/keyboard focus, mobile menu exclusivity and arrow focus restoration. Model/provider calls, account sign-ins and private data access were not used. Browser checks of the previously deployed V2 base are distinct from the candidate's offline unit tests; candidate real-view and live verification are separately required before release. The future 150-case held-out data and gold key are excluded.

## Released browser verification

Hugging Face release [64b15ba8](https://huggingface.co/spaces/cagdasinal/bibliographic-verification-demo/commit/64b15ba8cd7704fa60fd0dd51c82ed033ff0ad17) reached official RUNNING state. Public raw `app.py` SHA-256 `f02fc67063b0193cb9fe0f5f41117e24f87744eaf3444aee8c445c8fd54a19b8` matched the tested candidate; `benchmark_v2.py`, public aggregate JSON and CSV hashes were unchanged. The exact static candidate fixture was checked in Chrome at 1440×900 and 390×844 across five languages; all eight glossary terms rendered and title and arrow focus behaved as designed. The deployed public app then passed the same ten language/viewport checks. A cold direct protocol route focused the correct heading; mobile navigation reached Laboratory, About, Results, Dataset and Protocol. The public archive still displayed its five original UI summary rows and the dataset manager displayed the member-only restriction with no member payload found in the guest DOM. Shared official credit remained visible. These are frontend navigation and visible guest-state checks, not a live signed-in or inference test. No model/provider calls were made.
