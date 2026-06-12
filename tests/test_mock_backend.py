import unittest
from pathlib import Path

from cuda_auto_optimizer.tuner import Tuner


class MockBackendTests(unittest.TestCase):
    def test_mock_backend_selects_best_without_cuda(self):
        result = Tuner.from_config(Path("configs/vector_add.mock.json")).run()
        self.assertEqual(len(result.results), 36)
        self.assertIsNotNone(result.best)
        self.assertTrue(result.report_path.exists())
        self.assertTrue(result.json_path.exists())
        self.assertEqual(result.best.backend, "mock")


if __name__ == "__main__":
    unittest.main()
