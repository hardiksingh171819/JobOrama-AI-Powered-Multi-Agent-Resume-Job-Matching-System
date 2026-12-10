import json
import unittest

from joborama.main import build_candidate_report


class FitScoreTests(unittest.TestCase):
    def test_weighted_score(self):
        data = {
            "criteria": [
                {
                    "criterion": "Python",
                    "priority": "Mandatory",
                    "status": "Supported",
                    "evidence": "Python is listed in the resume.",
                },
                {
                    "criterion": "SQL",
                    "priority": "Core Responsibility",
                    "status": "Partially Supported",
                    "evidence": "The resume lists basic SQL.",
                },
                {
                    "criterion": "AWS",
                    "priority": "Preferred",
                    "status": "Not Evidenced",
                    "evidence": "No AWS experience is listed.",
                },
            ]
        }

        report = build_candidate_report(json.dumps(data))

        # Points: 3*1.0 + 2*0.5 + 1*0 = 4
        # Total weight: 3 + 2 + 1 = 6
        # Score: 100 * 4 / 6 = 66.7
        self.assertIn("66.7/100", report)
        self.assertIn("Partial Match", report)
        self.assertIn("Total weighted points: **4.0**", report)
        self.assertIn("Total possible weight: **6**", report)

    def test_duplicate_criteria_are_rejected(self):
        data = {
            "criteria": [
                {
                    "criterion": "Python",
                    "priority": "Mandatory",
                    "status": "Supported",
                    "evidence": "Python is listed.",
                },
                {
                    "criterion": "Python",
                    "priority": "Mandatory",
                    "status": "Supported",
                    "evidence": "Python is listed again.",
                },
            ]
        }

        with self.assertRaisesRegex(ValueError, "Duplicate criterion"):
            build_candidate_report(json.dumps(data))


if __name__ == "__main__":
    unittest.main()