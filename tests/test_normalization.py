import unittest

from agent_compression_eval.normalization import (
    normalize_argument,
    normalize_text,
    normalize_time,
)


class NormalizationTests(unittest.TestCase):
    def test_text_collapses_whitespace_and_case(self):
        self.assertEqual(normalize_text("  Meeting   with Ana "), "meeting with ana")
        self.assertEqual(normalize_text("Cafe\u0301"), "café")

    def test_time_variants(self):
        cases = {
            "10:00": "10:00",
            "10:00 AM": "10:00",
            "10:00 pm": "22:00",
            "12:00 AM": "00:00",
            "12:00 PM": "12:00",
            "1:05 PM": "13:05",
            "09:30:00": "09:30",
            "25:00": "25:00",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(normalize_time(raw), expected)

    def test_nested_arguments(self):
        value = {"title": "  Project Sync  ", "time": "9:05 AM", "tags": [" Alpha "]}
        normalized = normalize_argument("payload", value)
        self.assertEqual(normalized["title"], "project sync")
        self.assertEqual(normalized["time"], "09:05")
        self.assertEqual(normalized["tags"], ["alpha"])
        self.assertEqual(
            normalize_argument("time", "9:05 AM"),
            "09:05",
        )
        self.assertEqual(normalize_argument("count", 3), 3.0)
        self.assertEqual(normalize_argument("flag", True), True)
        self.assertIsNone(normalize_argument("empty", None))


if __name__ == "__main__":
    unittest.main()
