"""Regression: shared credit identifies the author once per rendered line."""
import unittest
from html.parser import HTMLParser
from bvl_credit import CREDIT, NAME, URL, credit_html, credit_js

class CreditParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.links.append(dict(attrs))

class TestCredit(unittest.TestCase):
    def test_every_locale_has_one_credit_link(self):
        for lang, label in CREDIT.items():
            with self.subTest(lang=lang):
                html = credit_html(lang)
                parser = CreditParser()
                parser.feed(html)
                self.assertEqual(html.count(NAME), 1)
                self.assertIn("© 2026", html)
                self.assertIn(label, html)
                self.assertEqual(len(parser.links), 1)
                self.assertEqual(parser.links[0]["href"], URL)
                self.assertEqual(parser.links[0]["rel"], "noopener noreferrer")
    def test_fallback_and_js_use_single_name(self):
        self.assertEqual(credit_html("unknown"), credit_html("en"))
        self.assertEqual(credit_js().count(NAME), len(CREDIT))

if __name__ == "__main__":
    unittest.main()
