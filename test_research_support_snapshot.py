"""Offline assertions for the published research-support snapshot."""
import ast
from pathlib import Path
import unittest


class ResearchSupportSnapshotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).with_name("app.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        names = {"support_copy", "support_providers", "support_provider_reasons"}
        values = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in names:
                        values[target.id] = ast.literal_eval(node.value)
        cls.locales = values["support_copy"]
        cls.records = {record[0]: record for record in values["support_providers"]}
        cls.reasons = values["support_provider_reasons"]

    def test_named_statuses_and_dates(self):
        expected = {"ModelBest / OpenBMB": 0, "ModelScope": 1,
                    "AMD Developer Cloud": 1, "Cerebras": 6, "Verda": 6, "Groq": 6}
        for provider, code in expected.items():
            with self.subTest(provider=provider):
                self.assertEqual(self.records[provider][1], code)
                self.assertEqual(self.records[provider][4], "2026-12-28")
                self.assertEqual(set(self.reasons[provider]), {"en", "tr", "ko", "fr", "zh"})

    def test_moonshot_current_research_support_status(self):
        self.assertEqual(self.records["Moonshot AI"][1:3], (6, "https://moonshot.ai/"))
        self.assertEqual(self.records["Moonshot AI"][4], "2026-12-29")
        self.assertEqual(set(self.reasons["Moonshot AI"]), {"en", "tr", "ko", "fr", "zh"})
        self.assertIn("not currently offered", self.reasons["Moonshot AI"]["en"])
        self.assertIn("No project credits were awarded", self.reasons["Moonshot AI"]["en"])

    def test_preliminary_review_is_not_award(self):
        self.assertIn("passed preliminary review", self.reasons["ModelBest / OpenBMB"]["en"])
        self.assertIn("scholarship decision is not final", self.reasons["ModelBest / OpenBMB"]["en"])
        scope = self.reasons["ModelScope"]["en"]
        self.assertIn("up to 10,000", scope)
        self.assertIn("three months from activation", scope)
        self.assertIn("No programme credits have been received or activated", scope)
        self.assertIn("not a confirmed project grant", self.reasons["AMD Developer Cloud"]["en"])

    def test_declines_are_specific_not_generalised(self):
        self.assertIn("currently available", self.reasons["Cerebras"]["en"])
        self.assertIn("currently offered", self.reasons["Verda"]["en"])
        groq = self.reasons["Groq"]["en"]
        self.assertIn("shared infrastructure was at capacity", groq)
        self.assertIn("US$176,000 annually", groq)
        self.assertIn("not a BVL cost estimate, award or accepted paid service", groq)
        self.assertIn("No additional research credits were awarded", groq)

    def test_no_contacts_or_exchange_value(self):
        for provider in self.reasons.values():
            for reason in provider.values():
                self.assertNotIn("@", reason)
                self.assertNotIn("US$40", reason)

    def test_snapshot_dates_for_all_locales(self):
        for lang, fields in self.locales.items():
            with self.subTest(lang=lang):
                self.assertIn("29", fields["date"])
                self.assertIn("29", fields["source"])


if __name__ == "__main__":
    unittest.main()
