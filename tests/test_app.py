import unittest
from app import compare


class ComparisonTests(unittest.TestCase):
    def test_compare_uses_matching_prompts_and_adapters(self):
        calls = []
        def fake(prompt, adapter, device):
            calls.append((prompt, adapter, device))
            return f"output-{adapter}"
        a, b, elapsed = compare("example", "U.S.", "research", "v1", "v2", "cpu", fake)
        self.assertEqual(calls, [("example", "v1", "cpu"),
                                 ("topic: U.S. keywords: research abstract: example", "v2", "cpu")])
        self.assertEqual((a, b), ("output-v1", "output-v2"))
        self.assertIn("includes model loading", elapsed)

    def test_blank_input_fails_before_model_load(self):
        def fake(*args):
            self.fail("Model must not load on invalid input")
        with self.assertRaises(ValueError):
            compare(" ", "", "", "v1", "v2", generator=fake)


if __name__ == "__main__":
    unittest.main()
