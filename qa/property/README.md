# Generated metadata regression tests

This separate test-only directory exercises the actual `public_metadata.js` script in a bounded synthetic JavaScript DOM. It does not affect the Gradio runtime, model parameters, archive results, authentication or provider quotas.

Use Node 22.12+ (the existing public CI uses Node 24). The official npm registry lock pins fast-check 5.0.1 and pure-rand 8.4.2 with SHA-512 integrity. Install only in this directory; do not publish or copy `node_modules`.

```bash
npm ci --prefix qa/property --ignore-scripts --no-audit --no-fund --registry=https://registry.npmjs.org
node qa/property/metadata.property.mjs
```

The 1,000 generated scenarios have fixed seed 27012027, synthetic metadata arrays bounded to 48 entries and 80-character random values. The property oracle checks exact and unique canonical/title/description/social fields, preservation of unrelated records, selective removal of known platform default values and idempotent repeated hydration. The harness separately rejects a deliberately mutated copy with duplicate-removal disabled, without modifying runtime source. VM executions are individually time-bounded; the VM is a synthetic fixture, not a security sandbox or real browser.

Local execution on Linux x86_64, Node 24.24.0, npm 11.21.3, source revision `f9b1c687913af2703070642496efd0c6c9335e87`, verified 1,000 generated scenarios and the negative mutation case. This is offline behavior/property testing, not exhaustive browser compatibility, a security certification, or proof that OpenSSF's independent scoring has recognised the new test. No real user data, network target, model calls or provider credentials were used. The package-install step downloads only the two locked test packages; test execution denies fetch and the VM exposes only synthetic document objects.
