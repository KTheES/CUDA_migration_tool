import unittest
from pathlib import Path

from cuda_auto_optimizer.tuner import Tuner


class VariantGenerationTests(unittest.TestCase):
    def test_vector_add_config_generates_expected_count(self):
        tuner = Tuner.from_config(Path("configs/vector_add.json"))
        variants = tuner._variants()
        self.assertEqual(len(variants), 36)
        self.assertIn("BLOCK_SIZE", variants[0].defines)
        self.assertIn("UNROLL", variants[0].defines)


if __name__ == "__main__":
    unittest.main()
