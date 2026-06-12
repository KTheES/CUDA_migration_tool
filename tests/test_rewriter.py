import tempfile
import unittest
from pathlib import Path

from cuda_auto_optimizer.analyzer import analyze_source
from cuda_auto_optimizer.rewriter import rewrite_source


class RewriterTests(unittest.TestCase):
    def test_rewriter_outputs_diff(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "vector_add.optimized.cu"
            report = rewrite_source(Path("examples/vector_add/vector_add.cu"), output)
            self.assertTrue(output.exists())
            self.assertTrue(Path(report["diff"]).exists())
            self.assertEqual(analyze_source(output)["kernel_count"], 1)


if __name__ == "__main__":
    unittest.main()
