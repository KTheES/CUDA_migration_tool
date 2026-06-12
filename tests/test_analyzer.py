import unittest
from pathlib import Path

from cuda_auto_optimizer.analyzer import analyze_source


class AnalyzerTests(unittest.TestCase):
    def test_detects_kernel_pattern_fields(self):
        report = analyze_source(Path("examples/vector_add/vector_add.cu"))
        self.assertEqual(report["kernel_count"], 1)
        kernel = report["kernels"][0]
        self.assertEqual(kernel["name"], "vector_add_kernel")
        self.assertIn("pattern", kernel)
        self.assertIn("recommendations", kernel)


if __name__ == "__main__":
    unittest.main()
