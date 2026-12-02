"""Small deterministic tests; no network or external data required."""
import tempfile
import unittest
from pathlib import Path
import h5py
import numpy as np
import torch
from scipy.io import savemat
from data import import_filters, split, toy
from model import CurveNet, fit_ensemble, predict, random_masks
from sweep import Instrument, run, metrics, pca_fit


class Tests(unittest.TestCase):
    def test_mat_import(self):
        f = np.linspace(1, 10, 11)
        s = np.zeros((2, 2, len(f)), complex)
        s[1, 0] = .3 + .4j
        s[0, 1] = .1  # distinguish S21 from S12
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            savemat(root/'classic.mat', {'dataset': {'solution': {'S': s, 'Freq': f}}})
            with h5py.File(root/'modern.mat', 'w') as h:
                g = h.create_group('solution')
                ref = h.create_group('#refs#')
                ds = ref.create_dataset('s', data=s.transpose(2, 1, 0))
                df = ref.create_dataset('f', data=f[None, :])
                g.create_dataset('S', (1, 1), dtype=h5py.ref_dtype)[0, 0] = ds.ref
                g.create_dataset('Freq', (1, 1), dtype=h5py.ref_dtype)[0, 0] = df.ref
            grid, y, groups = import_filters(root)
            np.testing.assert_allclose(grid, f)
            self.assertEqual(y.shape, (2, 11))
            np.testing.assert_allclose(y, .5)

    def test_instrument(self):
        y = np.arange(14).reshape(2, 7)
        vna = Instrument(y)
        vna.measure([2, 3])
        self.assertEqual(vna.mask.sum(), 2)
        self.assertEqual(vna.values[0, 2], 2)
        self.assertEqual(vna.values[1, 3], 10)
        self.assertEqual(vna.values[1, 5], 0)
        with self.assertRaises(ValueError):
            vna.measure([2, 3])

    def test_split(self):
        _, y, groups = toy(n=20, points=33)
        groups = np.array(['A']*15+['B']*5)
        tr, va, te = split(y, groups, 'B')
        self.assertEqual(len(set(tr)|set(va)|set(te)), 20)
        self.assertTrue(np.all(groups[te] == 'B'))
        self.assertFalse(np.any(groups[tr] == 'B'))

    def test_budget_and_observed_values(self):
        _, y, _ = toy(n=12, points=33)
        models = [CurveNet(33).eval(), CurveNet(33).eval()]
        pca = pca_fit(y[:8], 4)
        for method in ('uniform', 'slope', 'pca', 'neural-uniform', 'smart'):
            for budget in (5, 17, 33):
                pred, mask = run(y[8:], budget, method, models, pca)
                self.assertTrue((mask.sum(axis=1) == budget).all())
                np.testing.assert_array_equal(pred[mask], y[8:][mask])
                if budget == 33:
                    np.testing.assert_allclose(pred, y[8:])

    def test_metrics(self):
        _, y, _ = toy(n=3, points=257)
        m = np.ones_like(y, dtype=bool)
        result = metrics(y, y, m)
        self.assertEqual(result['rmse'], 0)
        self.assertEqual(result['peak_recall'], 1)
        self.assertEqual(result['peak_precision'], 1)
        self.assertEqual(result['peak_sample_recall'], 1)

    def test_training(self):
        torch.set_num_threads(1)
        _, y, _ = toy(n=30, points=33)
        models = fit_ensemble(y[:20], y[20:25], epochs=1, members=2, max_budget=17)
        m = random_masks(5, 33, np.random.default_rng(4), 17).numpy().astype(bool)
        a, v, r = predict(models, y[25:]*m, m)
        self.assertEqual(a.shape, (5, 33))
        self.assertTrue(np.isfinite(a).all() and (v >= 0).all())
        self.assertTrue(((r >= 0)&(r <= 1)).all())
        np.testing.assert_array_equal(a[m], y[25:][m])


if __name__ == '__main__':
    unittest.main()
