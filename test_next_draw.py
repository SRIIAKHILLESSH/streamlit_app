"""Run with python -m unittest test_next_draw from the Streamlit directory."""
import unittest

import numpy as np
import pandas as pd

from lib import data, next_draw as nd


def sample(seq):
    return pd.DataFrame({"date": ["2020-01-01"] * len(seq), "session": "Evening",
                         "num": [f"{n:03d}" for n in seq], "n": seq})


class NextDrawTests(unittest.TestCase):
    def test_boundaries_and_pending(self):
        rows, test = nd.five_draws(sample([899, 900, 101, 101, 101, 101, 100, 999, 0]))
        self.assertEqual(rows.High.tolist(), ["900", "999"])
        self.assertEqual(rows.Status.tolist(), ["At least one", "Pending"])
        self.assertEqual(rows["Lows seen"].tolist(), [1, 1])
        self.assertEqual((test["n"], test["yes"], test["all_five"]), (1, 1, 0))
        self.assertEqual(test["offsets"].tolist(), [0, 0, 0, 0, 1])
        self.assertIsNone(nd.five_draws(sample([900, 0, 0, 0, 0]))[1])

    def test_overlapping_highs(self):
        rows, test = nd.five_draws(sample([900, 999, 0, 1, 2, 3, 100, 900, 200, 201, 202, 203, 101]))
        self.assertEqual(rows.Status.tolist(), ["At least one", "All five", "None"])
        self.assertEqual((test["n"], test["yes"], test["all_five"]), (3, 2, 1))

    def test_snapshot(self):
        saved = data._read_csv("Daily 3")
        saved = saved[saved.date <= "2026-12-26"]
        for mode, n, yes, outputs, hits in [
            ("Combined", 2430, 1041, ["553", "118", "763", "103"], [5, 6, 4, 6]),
            ("Midday", 1037, 415, ["416", "409", "059", "844"], [3, 4, 3, 1]),
            ("Evening", 1393, 599, ["932", "605", "847", "205"], [1, 2, 3, 1]),
        ]:
            with self.subTest(mode=mode):
                s = data.stream(saved, mode)
                _, test = nd.five_draws(s)
                self.assertEqual((test["n"], test["yes"], test["all_five"]), (n, yes, 0))
                if mode == "Combined":
                    self.assertAlmostEqual(test["p"], .31768092607)
                table, rules, p = nd.forecast(s, mode)
                self.assertEqual(rules["Next output"].tolist(), outputs)
                self.assertEqual(rules["Exact hits"].tolist(), hits)
                self.assertEqual(table.Number.tolist(), [f"{i:03d}" for i in range(1000)])
                for col in ["Fair probability", "Equation estimate"]:
                    self.assertAlmostEqual(table[col].sum(), 1.)
                    self.assertTrue((table[col] > 0).all())
                self.assertEqual(p[0], .001)
                self.assertTrue(np.isfinite(p).all())
                # Truncating before a result must reproduce its replay probability.
                previous, _, _ = nd.forecast(s.iloc[:-1], mode)
                self.assertAlmostEqual(p[-1], previous["Equation estimate"].iloc[s.n.iloc[-1]])


if __name__ == "__main__":
    unittest.main()
