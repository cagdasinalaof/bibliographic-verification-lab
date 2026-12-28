import unittest
from pathlib import Path
from bvl_globe import ASSETS,COPY,SCRIPTS,globe_head,globe_html

class GlobeTest(unittest.TestCase):
    def test_all_five_languages_and_accessible_fallback(self):
        self.assertEqual(set(COPY),{"en","tr","ko","fr","zh"})
        for lang,copy in COPY.items():
            page=globe_html(lang)
            for term in copy:
                self.assertIn(term,page)
            self.assertIn('data-bvl-ig-root',page)
            self.assertIn(' hidden>',page)
            self.assertEqual(page.count('type="button"'),2)
            self.assertIn('aria-pressed="false"',page)
            self.assertNotIn('<script',page)
    def test_head_local_pinned(self):
        head=globe_head()
        self.assertEqual(head.count("<script>"),len(SCRIPTS))
        self.assertEqual(head.count("</script>"),len(SCRIPTS))
        self.assertNotIn('<script src=',head)
        self.assertLess(len(head.encode()),200_000)
        for name in ('d3-array','d3-geo','topojson-client','world-atlas'):
            self.assertTrue((ASSETS/f"LICENSE-{name}.txt").is_file())
        source=(ASSETS/"globe.js").read_text()
        for forbidden in ("fetch(","XMLHttpRequest","sendBeacon","localStorage","document.cookie","WebSocket","postMessage"):
            self.assertNotIn(forbidden,source)
    def test_existing_banner_static_fallback(self):
        from evidence_network import evidence_network_html
        for lang in COPY:
            banner=evidence_network_html(lang)
            self.assertIn('class="bvn-svg"',banner)
            self.assertIn(globe_html(lang),banner)
            self.assertIn('class="bvn-disclaimer"',banner)

    def test_unknown_language(self):
        self.assertEqual(globe_html("xx"),globe_html("en"))

if __name__=="__main__":
    unittest.main()
