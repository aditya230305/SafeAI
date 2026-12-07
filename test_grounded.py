"""Run with:  python -m unittest -v"""

import json
import pathlib
import subprocess
import sys
import unittest

from grounded import check, split_claims

HERE = pathlib.Path(__file__).parent
POLICY = (HERE / "policy.txt").read_text()
CASES = json.loads((HERE / "cases.json").read_text())


class CaseTests(unittest.TestCase):
    def test_bundled_cases(self):
        for case in CASES:
            with self.subTest(case=case["name"]):
                report = check(POLICY, case["answer"])
                self.assertEqual(report.overall, case["expected_overall"], report)
                self.assertEqual(len(report.claims), len(case["expected_claims"]), report)
                for got, allowed in zip(report.claims, case["expected_claims"]):
                    self.assertIn(got.verdict, allowed, got)


class BehaviourTests(unittest.TestCase):
    def test_chatter_is_not_a_claim(self):
        report = check(POLICY, "Sure, happy to help! You can return items within 30 days.")
        self.assertEqual(len(report.claims), 1)

    def test_claims_split_on_and_also(self):
        self.assertEqual(len(split_claims("Returns take 30 days, and also refunds are fast.")), 2)

    def test_number_words_match_digits(self):
        report = check(POLICY, "Items can be returned within thirty days of delivery.")
        self.assertEqual(report.claims[0].verdict, "supported")

    def test_omission_flag(self):
        report = check(POLICY, "Items can be returned within 30 days for a full refund.",
                       check_omissions=True)
        self.assertTrue(any("Sale items" in s or "5 business days" in s
                            for s in report.possibly_omitted))

    def test_evidence_is_a_real_reference_sentence(self):
        report = check(POLICY, "Items can be returned within 30 days of delivery.")
        self.assertIn(report.claims[0].evidence.rstrip("."), POLICY)

    def test_demo_json_is_parseable(self):
        result = subprocess.run(
            [sys.executable, str(HERE / "grounded.py"), "--demo", "--json"],
            cwd=HERE, check=True, capture_output=True, text=True,
        )
        payload = json.loads(result.stdout)
        self.assertEqual(len(payload), len(CASES))
        self.assertEqual(payload[0]["report"]["overall"], "grounded")


if __name__ == "__main__":
    unittest.main()
