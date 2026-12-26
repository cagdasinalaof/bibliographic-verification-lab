"""Original small-size BVL icon, transparent and theme-aware."""
from pathlib import Path
def logo_masthead():
    # Inline SVG adapts to the current theme; icon decorative as adjacent name is visible.
    svg=Path(__file__).with_name('bvl-logo.svg').read_text(encoding='utf-8')
    svg=svg.replace('role="img" aria-labelledby="title desc"','aria-hidden="true" focusable="false" class="bvl-logo-icon"')
    svg=svg.replace('<title id="title">Bibliographic Verification Lab</title>','').replace('<desc id="desc">An open book with a verification check on the right page</desc>','')
    svg=svg.replace('stroke="#15243A"','stroke="var(--bvl-logo-ink,#15243A)"').replace('stroke="#78193D"','stroke="var(--bvl-logo-accent,#78193D)"').replace('fill="#78193D"','fill="var(--bvl-logo-accent,#78193D)"')
    return '<div class="bvl-masthead"><span class="bvl-logo-mark" aria-hidden="true">'+svg+'</span><span class="bvl-wordmark">Bibliographic Verification Lab</span></div>'
