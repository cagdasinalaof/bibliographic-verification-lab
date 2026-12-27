"""Bounded deterministic property tests for fictional catalogue records only.

No model calls, external inputs, provider credentials, or live services.
Fixed seeds permit replay; change seeds deliberately during local exploration.
"""
import json
import random
import unittest

from benchmark_v2 import COMPARATOR_V2, parse_prediction_json, reference_versioned


class ParserProperties(unittest.TestCase):
    def parse(self, raw):
        return parse_prediction_json(raw, model="synthetic-fixture", case_id="fixture-1", gold="MATCH")

    def test_valid_json_round_trip(self):
        rng = random.Random(31037)
        for _ in range(500):
            confidence = rng.random()
            label = rng.choice(("MATCH", "REVIEW", "CONFLICT"))
            fields = [("case_id", "fixture-1"), ("label", label), ("confidence", confidence)]
            rng.shuffle(fields)
            result = self.parse(json.dumps(dict(fields), indent=rng.choice((None, 1, 2))))
            self.assertEqual((result.status, result.label, result.confidence), ("valid", label, confidence))

    def test_invalid_structured_mutations_fail_closed(self):
        rng = random.Random(31038)
        valid = {"case_id": "fixture-1", "label": "MATCH", "confidence": 0.5}
        for _ in range(1000):
            candidate = dict(valid)
            variant = rng.randrange(7)
            if variant == 0:
                candidate["case_id"] = "other-" + str(rng.randrange(1000000))
            elif variant == 1:
                candidate["confidence"] = rng.choice((-rng.random()-1, 1+rng.random()+1, None, True, "0.5", []))
            elif variant == 2:
                candidate["label"] = rng.choice(("INVALID", "match", None, [], {"x": "MATCH"}))
            elif variant == 3:
                del candidate[rng.choice(tuple(candidate))]
            elif variant == 4:
                candidate["extra-" + str(rng.randrange(1000000))] = "fixture"
            if variant == 5:
                raw = json.dumps(candidate)[:-1] + ', "label":"MATCH"}'
            elif variant == 6:
                raw = json.dumps(candidate) + " trailing"
            else:
                raw = json.dumps(candidate)
            result = self.parse(raw)
            self.assertEqual((result.status, result.label, result.confidence), ("invalid", None, None))

    def test_arbitrary_bounded_text_never_raises(self):
        rng = random.Random(31039)
        alphabet = '{}[]":,0123456789 abcdeftruefalseNULL\n\r\t\x00\u0301\u202e\u00e9'
        for _ in range(2000):
            raw = "".join(rng.choices(alphabet, k=rng.randrange(513)))
            result = self.parse(raw)
            self.assertEqual((result.status, result.label, result.confidence), ("invalid", None, None))
        for raw in ("[" * 1500 + "]" * 1500, " " * 4097, '{"case_id":"fixture-1","label":"MATCH","confidence":1e999}'):
            self.assertEqual(self.parse(raw).status, "invalid")

    def test_comparator_symmetry_and_conflict_precedence(self):
        rng = random.Random(31040)
        for _ in range(1000):
            year, pages = rng.randint(1900, 2099), rng.randint(1, 999)
            left = {"title": " CAFÉ   REEDS ", "year": year, "pages": pages}
            right = {"title": "cafe\u0301 reeds", "year": str(year), "pages": str(pages)}
            mode = rng.randrange(3)
            if mode == 1:
                left["pages"] = None
            elif mode == 2:
                left["pages"] = None
                right["year"] = year + 1
            expected = ("MATCH", "REVIEW", "CONFLICT")[mode]
            self.assertEqual(reference_versioned(left, right, comparator_version=COMPARATOR_V2), expected)
            self.assertEqual(reference_versioned(right, left, comparator_version=COMPARATOR_V2), expected)


if __name__ == "__main__":
    unittest.main()
