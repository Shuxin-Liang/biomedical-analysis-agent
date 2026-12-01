import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from importlib.util import find_spec

import numpy as np
from scipy import sparse
from sklearn.datasets import make_swiss_roll
from threadpoolctl import threadpool_limits

from .data import describe, load_dataset, prepare
from .methods import LIMITS, catalog, embed, propose
from .pipeline import Evaluator, analyze


class Project1Test(unittest.TestCase):
    def test_csv_mixed_features_and_metadata(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "mixed.csv"
            path.write_text("id,group,value,constant,category\n"
                            "a,red,1,0,x\nb,red,,0,y\nc,blue,5,0,y\nd,red,6,0,\n"
                            "e,blue,10,0,x\nf,blue,12,0,y\n")
            data = load_dataset(path, label="group", row_id="id")
            profile = describe(data)
            self.assertEqual(profile["features"], 3)
            self.assertEqual(profile["categorical_features"], 1)
            self.assertAlmostEqual(profile["missing_fraction"], 2 / 18)
            output = Path(tmp) / "run"
            result = analyze(data, output, methods=["pca"])
            self.assertEqual(result["winner"], "pca")
            prep = json.loads((output / "preprocessing.json").read_text())
            self.assertEqual(prep["dropped_features"], ["constant"])
            self.assertIn("1,b,", (output / "pca/coordinates.csv").read_text())

    def test_sparse_count_preprocessing_preserves_sparse_storage(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "counts.npz"
            rng = np.random.default_rng(7)
            counts = sparse.csr_matrix(rng.poisson(.4, (40, 9)))
            sparse.save_npz(path, counts)
            data = load_dataset(path)
            profile = describe(data)
            matrix, _, prep = prepare(data, profile, seed=42, max_samples=30, counts=True)
            self.assertTrue(sparse.issparse(matrix))
            self.assertTrue(prep["sampled_rows"])
            plan, _ = propose(matrix, 42, "auto", 2)
            self.assertEqual(plan["candidates"][0]["method"], "truncated_svd")

    def test_evaluation_identity_recovers_every_neighbor(self):
        points = np.random.default_rng(41).normal(size=(35, 2))
        result = Evaluator(points, 42, "auto").measure(points)
        for name, value in result.items():
            with self.subTest(name=name):
                self.assertAlmostEqual(value, 1.0)

    def test_method_catalog_executes_on_small_manifold(self):
        points = make_swiss_roll(n_samples=85, noise=.06, random_state=42)[0]
        methods = catalog(points)
        expected = set(LIMITS) - ({"umap"} if find_spec("umap") is None else set())
        self.assertEqual(set(methods), expected)
        with threadpool_limits(limits=2):
            for method, candidate in methods.items():
                with self.subTest(method=method):
                    coords, _ = embed(points, candidate, 42)
                    self.assertEqual(coords.shape, (85, 2))
                    self.assertTrue(np.isfinite(coords).all())


if __name__ == "__main__":
    unittest.main()
