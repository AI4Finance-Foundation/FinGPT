import importlib.util
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


MODULE_PATH = (
    Path(__file__).parents[1]
    / "fingpt"
    / "FinGPT_Benchmark"
    / "benchmarks"
    / "ashare_factor.py"
)
SPEC = importlib.util.spec_from_file_location("ashare_factor", MODULE_PATH)
ashare_factor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ashare_factor)


class AShareFactorBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.valid_record = {
            "symbol": "600000.SH",
            "as_of": "2026-01-01",
            "factors": [
                {
                    "name": "earnings",
                    "direction": "positive",
                    "evidence": "revenue growth",
                }
            ],
            "risks": ["valuation"],
            "recommendation": "buy",
            "confidence": 0.8,
        }

    def test_complete_record_is_valid(self):
        result = ashare_factor.evaluate_record(self.valid_record)

        self.assertTrue(result["valid"])
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(result["errors"], [])

    def test_invalid_confidence_is_reported(self):
        record = dict(self.valid_record, confidence=1.2)

        result = ashare_factor.evaluate_record(record)

        self.assertFalse(result["valid"])
        self.assertIn("confidence must be a number between 0 and 1", result["errors"])

    def test_invalid_symbol_is_reported(self):
        for symbol in ("not-a-ticker", "600000.NS", "600000.ß", "", 600000):
            with self.subTest(symbol=symbol):
                result = ashare_factor.evaluate_record(dict(self.valid_record, symbol=symbol))

                self.assertFalse(result["valid"])
                self.assertEqual(result["score"], 0.8)
                self.assertEqual(len(result["errors"]), 1)
                self.assertIn("symbol", result["errors"][0])

    def test_six_digit_codes_and_exchange_suffixes_are_accepted(self):
        for symbol in ("000001", "000001.SZ", "920002.bj", "600000.SS"):
            with self.subTest(symbol=symbol):
                result = ashare_factor.evaluate_record(dict(self.valid_record, symbol=symbol))

                self.assertTrue(result["valid"])
                self.assertEqual(result["score"], 1.0)

    def test_invalid_calendar_date_is_reported(self):
        for as_of in ("2026-02-30", "20260101", "2026-01-01T12:00:00", None):
            with self.subTest(as_of=as_of):
                result = ashare_factor.evaluate_record(dict(self.valid_record, as_of=as_of))

                self.assertFalse(result["valid"])
                self.assertEqual(result["score"], 0.8)
                self.assertEqual(len(result["errors"]), 1)
                self.assertIn("as_of", result["errors"][0])

    def test_leap_day_is_accepted(self):
        result = ashare_factor.evaluate_record(dict(self.valid_record, as_of="2024-02-29"))

        self.assertTrue(result["valid"])

    def test_missing_metadata_counts_each_field_once(self):
        record = self.valid_record.copy()
        del record["symbol"]
        del record["as_of"]

        result = ashare_factor.evaluate_record(record)

        self.assertEqual(result["errors"], ["missing field: as_of", "missing field: symbol"])
        self.assertEqual(result["score"], 0.6)

    def test_malformed_recommendation_does_not_stop_the_batch(self):
        records = [
            dict(self.valid_record, recommendation=["buy"]),
            dict(self.valid_record, recommendation={"rating": "hold"}),
            self.valid_record,
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "reports.jsonl"
            path.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
            result = ashare_factor.evaluate_file(path)

        self.assertEqual(result["records"], 3)
        self.assertEqual(result["valid_records"], 1)
        self.assertEqual([row["line"] for row in result["results"]], [1, 2, 3])
        for row in result["results"][:2]:
            self.assertFalse(row["valid"])
            self.assertEqual(row["errors"], ["recommendation must be buy, hold, or sell"])
        self.assertTrue(result["results"][2]["valid"])


if __name__ == "__main__":
    unittest.main()
