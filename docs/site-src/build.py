#!/usr/bin/env python3
"""Build the Bibliographic Verification Lab site. Python 3.9+, standard library only.

    python3 site-src/build.py          build, then check
    python3 site-src/build.py --check  check the built files only

Text lives in site-src/content/*.json. Pages are written next to site-src/.
If assets/bvl-evaluation-architecture-gold.svg exists, the diagram is included.
"""
import json
import re
import sys
from html import escape
from html.parser import HTMLParser
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
UPDATED = "2026-12-30"
BASE = "https://cagdasinalaof.github.io/bibliographic-verification-lab/"
NAME = "Bibliographic Verification Lab"
GITHUB = "https://github.com/cagdasinalaof/bibliographic-verification-lab"
README = GITHUB + "#readme"
ISSUE = GITHUB + "/issues/33"
SPACE = "https://huggingface.co/spaces/cagdasinal/bibliographic-verification-demo"
DATA = "https://huggingface.co/datasets/cagdasinal/bibliographic-verification-smoke-test-aggregates"
MANIFUND = "https://manifund.org/projects/dynamic-decision-authority--phase-1-review-reliability-lab"
WEBSITE = "https://www.cagdasinal.com.tr/"
ORCID = "https://orcid.org/0009-0006-2721-8749"
AUTHOR = "Çağdaş İNAL"
MODELS = ["Qwen2.5-1.5B-Instruct", "SmolLM2-1.7B-Instruct", "TinyLlama-1.1B-Chat-v1.0"]
ORDER = ["en", "tr", "zh-hans", "es", "ko"]
SUPPLIED = ["assets/bvl-logo.svg", "assets/manifox.png"]  # added by the integrator
DIAGRAM = "assets/bvl-evaluation-architecture-gold.svg"   # optional, added by the integrator
GLYPH = {"MATCH": "✓", "REVIEW": "◐", "CONFLICT": "✕"}
# Invented record pairs for the worked example: (A, B) for title, year, pages.
EXAMPLES = {
    "MATCH": [("The Orvane Tide Ledger", "THE ORVANE TIDE LEDGER"), ("1987", "1987"), ("214", "214")],
    "REVIEW": [("The Orvane Tide Ledger", "The Orvane Tide Ledger"), ("1987", "1987"), ("214", None)],
    "CONFLICT": [("The Orvane Tide Ledger", "The Orvane Tide Ledger"), ("1987", "1989"), ("214", None)],
}
LOCALES = {c: json.loads((SRC / "content" / f"{c}.json").read_text("utf-8")) for c in ORDER}


def page_url(loc):
    return BASE + (loc["dir"] + "/" if loc["dir"] else "")


def reference_label(pair):
    """The published rule, applied to the worked example so that page and rule cannot drift apart."""
    norm = [tuple(" ".join(v.split()).casefold() if v else None for v in p) for p in pair]
    if any(a and b and a != b for a, b in norm):
        return "CONFLICT"
    return "REVIEW" if any(not a or not b for a, b in norm) else "MATCH"


def chip(label):
    return (f'<span class="chip {label.lower()}" lang="en" translate="no">'
            f'<span class="glyph" aria-hidden="true">{GLYPH[label]}</span>{label}</span>')


def render(loc):
    c, sub = loc, bool(loc["dir"])
    root = "../" if sub else ""
    ui, nav = c["ui"], c["nav"]

    def t(text):
        """Escape text; mark label codes, and English names on non-English pages."""
        out = escape(text, quote=False).replace("CC BY 4.0", "CC\u00a0BY\u00a04.0")
        out = re.sub(r"\d+ (?:个 )?(?:MATCH|REVIEW|CONFLICT)|(?:MATCH|REVIEW|CONFLICT) \d+개|human–AI", r'<span class="nw">\g<0></span>', out)
        out = re.sub(r"MATCH|REVIEW|CONFLICT", r'<span class="code" lang="en" translate="no">\g<0></span>', out)
        if c["code"] != "en":
            out = re.sub(r"(Dynamic Decision Authority|Review Reliability Lab)", r'<span lang="en">\1</span>', out)
        return out

    def a(text):
        return escape(text, quote=True)

    def ext(url, label, cls=""):
        cls = f' class="{cls}"' if cls else ""
        return (f'<a{cls} href="{url}" target="_blank" rel="noopener noreferrer"><span>{t(label)}'
                f'<svg class="ext" aria-hidden="true" width="10" height="10"><use href="#ext"/></svg></span>'
                f'<span class="vh"> {t(ui["new_tab"])}</span></a>')

    def lang_links():
        items = []
        for code in ORDER:
            o = LOCALES[code]
            href = "./" if o is c else root + (o["dir"] + "/" if o["dir"] else "")
            cur = ' aria-current="page"' if o is c else ""
            items.append(f'<li><a href="{href}" lang="{o["lang"]}" hreflang="{o["lang"]}"{cur}>{o["autonym"]}</a></li>')
        return "".join(items)

    def side(num, key):
        return f'<p class="side"><span class="num">{num}</span> <span>{t(nav[key])}</span></p>'

    def section(num, key, body):
        return (f'<section class="sec" id="{key}" aria-labelledby="{key}-h"><div class="wrap grid">'
                f'{side(num, key)}<div class="main"><h2 id="{key}-h">{t(c[key]["h2"])}</h2>{body}</div></div></section>')

    def dl(items, cls):
        return f'<dl class="{cls}">' + "".join(f"<div><dt>{t(k)}</dt><dd>{t(v)}</dd></div>" for k, v in items) + "</dl>"

    anchors = "".join(f'<li><a href="#{k}">{t(nav[k])}</a></li>' for k in ("programme", "method", "evidence", "prototype", "roadmap"))
    outward = f'<li>{ext(SPACE, "Hugging Face")}</li><li>{ext(GITHUB, "GitHub")}</li>'
    support_link = f'<li><a class="nav-support" href="#support">{t(nav["support"])}</a></li>'

    header = f'''<header class="site-head"><div class="wrap bar">
<a class="brand" href="./" aria-label="{a(ui["home"])}"><img src="{root}assets/bvl-logo.svg" alt="" class="logo"><span lang="en">Bibliographic <br>Verification Lab</span></a>
<nav class="nav-wide" aria-label="{a(ui["nav_label"])}"><ul>{anchors}{support_link}{outward}</ul></nav>
<details class="menu menu-lang"><summary><span class="vh">{t(ui["language"])}: </span>{c["autonym"]}</summary><ul>{lang_links()}</ul></details>
<details class="menu menu-nav"><summary>{t(ui["menu"])}</summary><nav aria-label="{a(ui["menu"])}"><ul>{anchors}{support_link}{outward}</ul><p class="lang-label">{t(ui["language"])}</p><ul class="lang-list">{lang_links()}</ul></nav></details>
</div></header>'''

    h, s = c["hero"], c["schema"]
    eyebrow = "".join(f"<li>{t(x)}</li>" for x in h["eyebrow"])
    gloss = f'<p class="gloss">{t(h["gloss"])}</p>' if h["gloss"] else ""
    statuses = "".join(f"<li>{chip(k)}<p>{t(s[k.lower()])}</p></li>" for k in GLYPH)
    hero = f'''<section class="hero" aria-labelledby="hero-h"><div class="wrap">
<div class="hero-text"><ul class="eyebrow">{eyebrow}</ul>
<h1 id="hero-h" lang="en">{NAME}</h1>{gloss}
<p class="thesis">{t(h["thesis"])}</p><p class="lead">{t(h["lead"])}</p>
<p class="actions">{ext(SPACE, h["cta_demo"], "btn btn-ivory")}{ext(GITHUB, h["cta_source"], "btn btn-ghost")}</p>
<p class="part-of">{t(h["part_of"])}</p></div>
<div class="card-index"><h2>{t(s["title"])}</h2>
<p class="fields"><span>{t(s["fields_label"])}</span> {t(s["fields"])}</p>
<ul class="statuses">{statuses}</ul><p class="foot">{t(s["foot"])}</p></div>
</div></section>
<section class="facts" aria-label="{a(c["facts"]["label"])}"><div class="wrap">{dl(c["facts"]["items"], "")}</div></section>'''

    p = c["programme"]
    routes = "".join(f"<li><h3>{t(k)}</h3><p>{t(v)}</p></li>" for k, v in p["routes"])
    lacks = "".join(f"<li>{t(x)}</li>" for x in p["callout_items"])
    programme = section("01", "programme", f'''<div class="split"><div><p>{t(p["p1"])}</p><ul class="routes">{routes}</ul><p>{t(p["p2"])}</p></div>
<aside class="callout" aria-labelledby="stand-h"><h3 id="stand-h">{t(p["callout_h3"])}</h3><p>{t(p["callout_p"])}</p><ul>{lacks}</ul><p>{t(p["callout_end"])}</p></aside></div>
<h3 class="sub">{t(p["factors_h3"])}</h3>{dl(p["factors"], "factors")}''')

    m = c["method"]
    rules = "".join(f'<tr><td class="ord">{i}</td><td>{t(txt)}</td><td>{chip(lab)}</td></tr>' for i, (txt, lab) in enumerate(m["rules"], 1))
    flow = "".join(f"<li><h4>{t(k)}</h4><p>{t(v)}</p></li>" for k, v in m["flow"])
    examples = ""
    for lab, why in m["examples"]:
        assert reference_label(EXAMPLES[lab]) == lab, lab
        rows = ""
        for field, pair in zip(m["example_fields"], EXAMPLES[lab]):
            tl = ' lang="en"' if pair is EXAMPLES[lab][0] else ""
            cells = "".join(f"<td{tl}>{v}</td>" if v else f'<td class="gap">{t(ui["missing"])}</td>' for v in pair)
            rows += f'<tr><th scope="row">{t(field)}</th>{cells}</tr>'
        examples += (f'<li class="pair"><table><caption>{chip(lab)} <span>{t(ui["example_data"])}</span></caption>'
                     f'<thead><tr><th scope="col">{t(ui["field"])}</th><th scope="col">{t(ui["record_a"])}</th><th scope="col">{t(ui["record_b"])}</th></tr></thead>'
                     f'<tbody>{rows}</tbody></table><p>{t(why)}</p></li>')
    diagram = ""
    if (ROOT / DIAGRAM).exists():
        d = c["diagram"]
        diagram = (f'<h3 class="sub">{t(d["h3"])}</h3><figure class="diagram"><img src="{root}{DIAGRAM}" alt="{a(d["alt"])}" loading="lazy">'
                   f'<figcaption>{t(d["caption"])}</figcaption></figure>')
    rh = m["rule_head"]
    method = section("02", "method", f'''<p>{t(m["intro"])}</p>
<table class="rule"><caption>{t(m["rule_caption"])}</caption><thead><tr><th scope="col">{t(rh[0])}</th><th scope="col">{t(rh[1])}</th><th scope="col">{t(rh[2])}</th></tr></thead><tbody>{rules}</tbody></table>
<h3 class="sub">{t(m["flow_h3"])}</h3><ol class="flow">{flow}</ol>{diagram}
<h3 class="sub">{t(m["example_h3"])}</h3><p>{t(m["example_note"])}</p><ul class="pairs">{examples}</ul>
<h3 class="sub">{t(m["norm_h3"])}</h3>{dl(m["norm"], "norm")}''')

    e = c["evidence"]
    runs = ""
    for i, run in enumerate(e["runs"], 1):
        when = f'<time datetime="{run["iso"]}">{t(run["date"])}</time>' if run["iso"] else t(run["date"])
        tables = ""
        if "models" in run:
            body = ""
            for name, score, note in run["models"]:
                label = t(name[1:]) if name.startswith("*") else f'<span class="model" lang="en" translate="no">{name}</span>'
                small = f'<span class="note">{t(note)}</span>' if note else ""
                body += f'<tr><th scope="row">{label}{small}</th><td>{t(score)}</td></tr>'
            tables += (f'<table class="ledger"><thead><tr><th scope="col">{t(e["model_head"][0])}</th><th scope="col">{t(e["model_head"][1])}</th></tr></thead><tbody>{body}</tbody></table>')
        if "pairs" in run:
            body = "".join(f'<tr><th scope="row">{t(k)}</th><td>{t(v)}</td></tr>' for k, v in run["pairs"])
            tables += (f'<table class="ledger"><thead><tr><th scope="col">{t(e["pair_head"][0])}</th><th scope="col">{t(e["pair_head"][1])}</th></tr></thead><tbody>{body}</tbody></table>')
        note = f'<p class="run-note">{t(run["note"])}</p>' if "note" in run else ""
        runs += (f'<article class="run" aria-labelledby="run-{i}"><div><h3 id="run-{i}">{t(run["title"])}</h3><p class="when">{when}</p></div>'
                 f"<div>{tables}{note}</div></article>")
    evidence = section("03", "evidence", f'''<p>{t(e["intro"])}</p>{runs}
<div class="callout reading"><h3>{t(e["reading_h3"])}</h3><p>{t(e["reading_p"])}</p></div>
<p>{t(e["archive_p"])}</p><p>{ext(DATA, e["archive_link"], "textlink")}</p>''')

    q = c["prototype"]
    cards = "".join(f"<li><h3>{t(k)}</h3><p>{t(v)}</p></li>" for k, v in q["cards"])
    models = "".join(f"<li>{x}</li>" for x in MODELS)
    prototype = section("04", "prototype", f'''<ul class="cards">{cards}</ul>
<div class="split even"><div><h3>{t(q["models_label"])}</h3><ul class="models" lang="en" translate="no">{models}</ul><p>{t(q["quota_p"])}</p></div>
<div class="callout"><h3>{t(q["notice_h3"])}</h3><p>{t(q["notice_p"])}</p></div></div>
<p class="actions">{ext(SPACE, q["cta"], "btn btn-navy")}</p>''')

    r = c["roadmap"]
    kinds = ["now", "planned", "conditional"]
    heads = "".join(f'<th role="columnheader" scope="col">{t(x)} <span class="state {k}">{t(st)}</span></th>' for x, st, k in zip(r["head"], r["state"], kinds))
    rows = "".join(f'<tr role="row"><th role="rowheader" scope="row">{t(row[0])}</th>'
                   + "".join(f'<td role="cell" data-label="{a(hd)}">{t(v)}</td>' for hd, v in zip(r["head"], row[1:])) + "</tr>" for row in r["rows"])
    # Explicit roles keep the table semantics when CSS stacks the cells on small screens.
    roadmap = section("05", "roadmap", f'''<table class="matrix" role="table" aria-labelledby="roadmap-h"><thead role="rowgroup"><tr role="row"><td role="cell"></td>{heads}</tr></thead><tbody role="rowgroup">{rows}</tbody></table>
<p>{t(r["note"])}</p>''')

    qa = "".join(f"<details><summary>{t(k)}</summary><p>{t(v)}</p></details>" for k, v in c["faq"]["items"])
    faq = (f'<section class="sec" id="faq" aria-labelledby="faq-h"><div class="wrap grid"><h2 class="side-h" id="faq-h">{t(c["faq"]["h2"])}</h2>'
           f'<div class="main faq">{qa}</div></div></section>')

    u = c["support"]
    trans = "".join(f"<li>{t(x)}</li>" for x in u["trans_items"])
    support = f'''<section class="support" id="support" aria-labelledby="support-h"><div class="wrap"><div class="support-in">
<div class="s-main"><p class="side"><span class="num">06</span> <span>{t(u["label"])}</span></p><h2 id="support-h">{t(u["h2"])}</h2><p>{t(u["p1"])}</p><p>{t(u["p2"])}</p>
<p class="actions equal">{ext(MANIFUND, u["cta_manifund"], "btn btn-navy")}{ext(ISSUE, u["cta_github"], "btn btn-line")}</p>
<p class="platform"><img src="{root}assets/manifox.png" alt="{a(u["logo_alt"])}" loading="lazy"><span>{t(u["logo_note"])}</span></p></div>
<div class="s-side"><h3>{t(u["trans_h3"])}</h3><ul>{trans}</ul><p>{ext(README, u["trans_link"], "textlink")}</p></div>
</div></div></section>'''

    f = c["footer"]
    footer = f'''<footer class="site-foot"><div class="wrap cols">
<div><h2>{t(f["author_h"])}</h2><p class="who" lang="tr">{AUTHOR}</p><p>{t(f["author_role"])}</p><ul><li>{ext(WEBSITE, f["website"])}</li><li>{ext(ORCID, f["orcid"])}</li></ul></div>
<div><h2>{t(f["sources_h"])}</h2><ul><li>{ext(GITHUB, f["src_github"])}</li><li>{ext(SPACE, f["src_space"])}</li><li>{ext(DATA, f["src_data"])}</li></ul></div>
<div><h2>{t(f["licence_h"])}</h2><p>{t(f["licence_p"])}</p></div>
<nav aria-labelledby="foot-lang"><h2 id="foot-lang">{t(f["lang_h"])}</h2><ul>{lang_links()}</ul></nav>
</div><p class="wrap privacy">{t(f["privacy"])}</p></footer>'''

    meta, url = c["meta"], page_url(c)
    person = {"@type": "Person", "@id": BASE + "#author", "name": AUTHOR, "url": WEBSITE, "sameAs": [ORCID]}
    ld = {"@context": "https://schema.org", "@graph": [
        {"@type": "WebSite", "@id": BASE + "#website", "url": BASE, "name": NAME, "alternateName": "BVL",
         "description": meta["description"], "inLanguage": [LOCALES[x]["lang"] for x in ORDER], "author": person},
        {"@type": "SoftwareSourceCode", "@id": BASE + "#software", "name": NAME, "description": meta["app_description"],
         "codeRepository": GITHUB, "license": "https://opensource.org/licenses/MIT", "author": {"@id": BASE + "#author"},
         "isPartOf": {"@id": BASE + "#website"}}]}
    alternates = "\n".join(f'<link rel="alternate" hreflang="{LOCALES[x]["lang"]}" href="{page_url(LOCALES[x])}">' for x in ORDER)
    og_alt = "\n".join(f'<meta property="og:locale:alternate" content="{LOCALES[x]["og_locale"]}">' for x in ORDER if x != c["code"])
    return f'''<!DOCTYPE html>
<html lang="{c["lang"]}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(meta["title"], quote=False)}</title>
<meta name="description" content="{a(meta["description"])}">
<meta name="keywords" content="{a(meta["keywords"])}">
<meta name="author" content="{AUTHOR}">
<link rel="canonical" href="{url}">
{alternates}
<link rel="alternate" hreflang="x-default" href="{BASE}">
<meta property="og:type" content="website">
<meta property="og:site_name" content="{NAME}">
<meta property="og:title" content="{a(meta["title"])}">
<meta property="og:description" content="{a(meta["description"])}">
<meta property="og:url" content="{url}">
<meta property="og:locale" content="{c["og_locale"]}">
{og_alt}
<meta property="og:image" content="{BASE}assets/og-{c["code"]}.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="{a(meta["title"])}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:image" content="{BASE}assets/og-{c["code"]}.png">
<link rel="ard" href="https://cagdasinalaof.github.io/.well-known/ard.json">
<meta name="theme-color" content="#0E1B2E">
<link rel="icon" href="{root}assets/bvl-logo.svg" type="image/svg+xml">
<link rel="stylesheet" href="{root}assets/site.css">
<script src="{root}assets/site.js" defer></script>
<script type="application/ld+json">{json.dumps(ld, ensure_ascii=False).replace("</", "<\\/")}</script>
</head>
<body>
<a class="skip" href="#main">{t(ui["skip"])}</a>
<svg width="0" height="0" class="defs" aria-hidden="true"><symbol id="ext" viewBox="0 0 10 10"><path d="M3 1h6v6M9 1 1 9" fill="none" stroke="currentColor" stroke-width="1.4"/></symbol></svg>
{header}
<main id="main" tabindex="-1">
{hero}
{programme}
{method}
{evidence}
{prototype}
{roadmap}
{faq}
{support}
</main>
{footer}
</body>
</html>
'''


def sitemap():
    links = "".join(f'\n    <xhtml:link rel="alternate" hreflang="{LOCALES[x]["lang"]}" href="{page_url(LOCALES[x])}"/>' for x in ORDER)
    links += f'\n    <xhtml:link rel="alternate" hreflang="x-default" href="{BASE}"/>'
    urls = "".join(f"\n  <url>\n    <loc>{page_url(LOCALES[x])}</loc>\n    <lastmod>{UPDATED}</lastmod>{links}\n  </url>" for x in ORDER)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" '
            f'xmlns:xhtml="http://www.w3.org/1999/xhtml">{urls}\n</urlset>\n')


def llms():
    pages = "\n".join(f"- [{LOCALES[x]['autonym']}]({page_url(LOCALES[x])}): {LOCALES[x]['meta']['description']}" for x in ORDER)
    return f"""# {NAME}

> Independent, open research prototype within the Dynamic Decision Authority programme. It uses fictional bibliographic record pairs to study when an AI system may decide, when it should defer to a person, and when a human decision needs independent review.

Author: {AUTHOR}, independent researcher, project owner, lead developer and maintainer ({WEBSITE}, {ORCID}).

## Limits

- Not a validated benchmark and not a scientific ranking of models.
- No human-subject data, no evidence of human-AI complementarity or causal benefit, and no algorithm that assigns decision authority.
- All records are fictional: 24 cases, 8 each for MATCH, REVIEW and CONFLICT.

## Reference rule

1. Any field present in both records holds conflicting values: CONFLICT.
2. Otherwise, any required value is missing: REVIEW.
3. Otherwise: MATCH.

Fields: title, year, pages. v1 normalises whitespace and case-folds titles. v2 adds explicit Unicode NFC normalisation, applies to future runs only and does not rescore earlier results.

## Runs (separate records, not to be combined or generalised)

- 26 December 2026, 24-case illustrative run: Qwen2.5-1.5B-Instruct 11/24, SmolLM2-1.7B-Instruct 8/24, constant MATCH baseline 8/24. TinyLlama-1.1B-Chat-v1.0 returned 24/24 invalid labels, which was not a provider failure.
- 27 December 2026, 6-case smoke test: Qwen 3/6, SmolLM2 2/6. TinyLlama had no output because the quota ran out and was not scored. Qwen and SmolLM2 agreed on 5 of 6; both correct 2, both wrong 3, only Qwen correct 1.
- Separate 24-case repeat with Qwen and SmolLM2: agreed on 19, both wrong 13, identical wrong predictions 11.
- The public aggregates hold 8 summaries: 7 completed, 1 unscored because of quota. They do not contain complete per-case predictions.

## Plan

- Phase 1, AI only: January-February 2027, planned; initial target of 150 synthetic cases, subject to design and resources.
- Phase 2, human-AI: June-July 2027, conditional on independent ethics review, informed consent and funding.

## Pages

{pages}

## Sources

- [Source code]({GITHUB}): MIT licence, README and CITATION.cff
- [Live prototype]({SPACE}): interface in English, Turkish, Korean, French and Chinese; fictional records only
- [Public aggregates]({DATA}): CC BY 4.0

## Optional

- [Phase 1 proposal on Manifund]({MANIFUND}): voluntary funding request, not an award or an endorsement
- [Replication and method review, issue 33]({ISSUE})
"""


class Scan(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links, self.ids, self.alt, self.canon, self.lang, self.ld, self._ld = [], [], {}, None, None, "", False

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        if tag == "html":
            self.lang = d["lang"]
        if "id" in d:
            self.ids.append(d["id"])
        for k in ("href", "src"):
            if d.get(k):
                self.links.append((tag, d[k], d))
        if tag == "link" and d.get("rel") == "canonical":
            self.canon = d["href"]
        if tag == "link" and d.get("hreflang"):
            self.alt[d["hreflang"]] = d["href"]
        self._ld = tag == "script" and d.get("type") == "application/ld+json"

    def handle_data(self, data):
        if self._ld:
            self.ld += data


def shape(o, path=""):
    if isinstance(o, dict):
        return [x for k, v in o.items() for x in shape(v, f"{path}/{k}")]
    if isinstance(o, list):
        return [f"{path}#{len(o)}"] + [x for i, v in enumerate(o) for x in shape(v, f"{path}/{i}")]
    return [path]


def check():
    """Static checks. Supplied artwork that is still missing is a warning, everything else an error."""
    errors, warnings, alts, ids = [], [], None, None
    for code in ORDER:
        loc = LOCALES[code]
        file = ROOT / loc["dir"] / "index.html"
        page = Scan()
        page.feed(file.read_text("utf-8"))
        name = file.relative_to(ROOT)
        if sorted(shape(loc)) != sorted(shape(LOCALES["en"])):
            errors.append(f"{code}: content structure differs from en")
        if page.lang != loc["lang"] or page.canon != page_url(loc) or page.alt.get(loc["lang"]) != page.canon or page.alt.get("x-default") != BASE:
            errors.append(f"{name}: lang, canonical or hreflang wrong")
        alts, ids = alts or page.alt, ids or page.ids
        if page.alt != alts:
            errors.append(f"{name}: hreflang set is not reciprocal")
        if page.ids != ids or len(set(page.ids)) != len(page.ids):
            errors.append(f"{name}: ids differ between languages or repeat")
        json.loads(page.ld)
        for tag, href, d in page.links:
            if href.startswith("http"):
                if tag == "a" and (d.get("rel") != "noopener noreferrer" or d.get("target") != "_blank"):
                    errors.append(f"{name}: unsafe external link {href}")
                if tag in ("img", "script", "use") or d.get("rel") in ("stylesheet", "icon"):
                    errors.append(f"{name}: loads third-party file {href}")
            elif href.startswith("#"):
                if href[1:] not in page.ids:
                    errors.append(f"{name}: broken anchor {href}")
            else:
                target = (file.parent / href).resolve()
                target = target / "index.html" if href.endswith("/") else target
                if not target.exists():
                    rel = target.relative_to(ROOT).as_posix()
                    (warnings if rel in SUPPLIED else errors).append(f"{name}: missing {rel}")
    for w in sorted({w.split(": ")[1] for w in warnings}):
        print("WARNING still to be supplied:", w.replace("missing ", ""))
    for x in errors:
        print("ERROR", x)
    print(f"Checked {len(ORDER)} pages: {len(errors)} errors")
    return not errors


if __name__ == "__main__":
    if "--check" not in sys.argv:
        for code in ORDER:
            out = ROOT / LOCALES[code]["dir"] / "index.html"
            out.parent.mkdir(exist_ok=True)
            out.write_text(render(LOCALES[code]), "utf-8", newline="\n")
        (ROOT / "sitemap.xml").write_text(sitemap(), "utf-8", newline="\n")
        (ROOT / "robots.txt").write_text(f"User-agent: *\nAllow: /\n\nSitemap: {BASE}sitemap.xml\n", "utf-8", newline="\n")
        (ROOT / "llms.txt").write_text(llms(), "utf-8", newline="\n")
        (ROOT / ".nojekyll").write_text("", "utf-8")
        print("Built, diagram", "included" if (ROOT / DIAGRAM).exists() else "left out (file not present)")
    sys.exit(0 if check() else 1)
