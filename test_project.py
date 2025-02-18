import unittest

import numpy as np
import pandas as pd
import train as t


class PriceTests(unittest.TestCase):
    def test_units(self):
        self.assertEqual(t.rmse([1, 2], np.array([3, 4])), 2)
