import unittest
from src.inference import build_prompt, generate
from src.summary import load_results
from tempfile import TemporaryDirectory

class PromptTests(unittest.TestCase):
    def test_abstract(self):
        self.assertEqual(build_prompt("  abstract text  ", "abstract", "U.S.", "news"), "abstract text")

    def test_metadata_order(self):
        self.assertEqual(build_prompt("a", "metadata", "U.S.", "battery"), "topic: U.S. keywords: battery abstract: a")

    def test_missing_metadata(self):
        self.assertEqual(build_prompt("a", "metadata", None, "nan"), "topic: None keywords: None abstract: a")

    def test_empty_abstract(self):
        with self.assertRaises(ValueError):
            build_prompt(" ", "abstract")

    def test_invalid_mode(self):
        with self.assertRaises(ValueError):
            build_prompt("a", "invalid")

    def test_missing_adapter(self):
        with TemporaryDirectory() as path:
            with self.assertRaises(FileNotFoundError):
                generate("a", path)

class SummaryTests(unittest.TestCase):
    def test_reported_results(self):
        rows = load_results()
        self.assertEqual(len(rows), 6)
        self.assertEqual({row["ROUGE_Articles"] for row in rows}, {"19280"})
        self.assertEqual({row["BERTScore_Articles"] for row in rows}, {"19279"})
        self.assertEqual(max(rows, key=lambda row: float(row["ROUGEL"]))["Model"], "PEGASUS v2")

if __name__ == "__main__":
    unittest.main()
