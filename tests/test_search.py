import unittest
from pathlib import Path

from cuda_auto_optimizer.search import run_search


class SearchTests(unittest.TestCase):
    def test_budgeted_random_search_dry_run(self):
        result = run_search(Path("configs/vector_add.json"), strategy="random", budget=5, dry_run=True)
        self.assertEqual(len(result.variants), 5)


if __name__ == "__main__":
    unittest.main()
