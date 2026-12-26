import unittest
from unittest.mock import patch
from access_forms import FORM_URLS, FORM_STATUS, access_form

class AccessFormTests(unittest.TestCase):
    def setUp(self):
        self.status_patch = patch.dict(FORM_STATUS, {lang: 'draft' for lang in FORM_URLS})
        self.status_patch.start()
        self.addCleanup(self.status_patch.stop)

    def test_five_unique_language_urls(self):
        self.assertEqual(set(FORM_URLS), {"en", "tr", "ko", "fr", "zh"})
        self.assertEqual(len(set(FORM_URLS.values())), 5)
        for url in FORM_URLS.values():
            self.assertTrue(url.startswith("https://docs.google.com/forms/d/e/"))
            self.assertTrue(url.endswith("/viewform"))

    def test_draft_hides_all_links(self):
        for lang in FORM_URLS:
            label, notice, link = access_form(lang)
            self.assertTrue(label and notice)
            self.assertIsNone(link)

    def test_preview_closed_is_individual_and_explicit(self):
        with patch.dict(FORM_STATUS, {"en": "preview_closed"}):
            label, notice, link = access_form("en")
            self.assertIn("submissions closed", label)
            self.assertIn("not accepting", notice)
            self.assertEqual(link, FORM_URLS["en"])
            self.assertIsNone(access_form("tr")[2])

    def test_unknown_status_fails_closed(self):
        with patch.dict(FORM_STATUS, {"en": "invalid"}):
            self.assertIsNone(access_form("bad-language")[2])

    def test_open_is_individual_and_opt_in_research(self):
        with patch.dict(FORM_STATUS, {"en": "open"}):
            _, notice, link = access_form("en")
            self.assertIn("optional", notice)
            self.assertEqual(link, FORM_URLS["en"])
            self.assertIsNone(access_form("tr")[2])

if __name__ == "__main__":
    unittest.main()
