import unittest

import numpy as np
import pandas as pd
import train as t


class PriceTests(unittest.TestCase):
    def test_units(self):
        self.assertEqual(t.rmse([1, 2], np.array([3, 4])), 2)

    def test_features(self):
        df = pd.DataFrame(columns=["id", "Price", "Size"])
        self.assertEqual(list(t.features(df)), ["Size"])

    def test_split(self):
        a, b = t.split(pd.DataFrame({"id": range(100)}))
        self.assertFalse(set(a.id) & set(b.id))

    def test_chunks(self):
        batch = pd.DataFrame({t.WEIGHT: [1, 2], "Price": [20, 10]})
        result = t.aggregate([batch, batch])
        self.assertEqual(result.loc[1, "sum"], 40)

    def test_smoothing(self):
        stats = pd.DataFrame({"sum": [100], "count": [1]})
        self.assertEqual(t.smooth(stats, 60, 1)[0], 80)

    def test_unknown(self):
        x = pd.DataFrame({t.WEIGHT: [None, 2]})
        stats = pd.DataFrame({"sum": [100], "count": [1]})
        self.assertTrue(t.auxiliary(x, stats, 60).mean_10.eq(60).all())

    def test_brand(self):
        x = pd.DataFrame({"Brand": ["a"]})
        _, z, _ = t.encode(x, x.assign(Brand="b"))
        self.assertTrue(z.Brand.isna().all())

    def test_output(self):
        df = pd.read_csv("submission.csv")
        self.assertTrue(df.id.equals(t.read("test").id))
        self.assertTrue(np.isfinite(df.Price).all())
