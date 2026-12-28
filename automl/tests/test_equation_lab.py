"""Run with python -m unittest automl.tests.test_equation_lab."""
import datetime as dt
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from automl.equation_data import features, history
from automl.equation_math import metrics, passed, assess, calculate
from automl.rise_cycle import _measure


class FormulaTests(unittest.TestCase):
    def test_history_boundaries(self):
        with tempfile.TemporaryDirectory() as td:
            file = Path(td)/"sample.csv"
            file.write_text("date,midday,evening\n2009-12-31,120,120\n2010-01-01,000,099\n"
                            "2025-12-31,,991\n2026-01-01,invalid,invalid\n")
            self.assertEqual(history(file).actual.tolist(), [0, 99, 991])

    def test_climb_uses_only_prior_observations(self):
        x = [150]*14 + [100, 101, 899, 900, 0, 901, 900, 1]
        frame = pd.DataFrame({"date":pd.date_range("2020-01-01",periods=len(x)),
                              "actual":x, "S":0})
        original = features(frame)
        self.assertEqual(original.B.tolist(), [0,0,0,0,1,0,0,0])
        frame.loc[18:, "actual"] = 245
        pd.testing.assert_frame_equal(original.head(5).drop(columns="actual"),
                                      features(frame).head(5).drop(columns="actual"))

    def test_strict_definition(self):
        samples = np.array([[0,101,999,100,200], [100,900,0,100,900],
                            [0,101,101,999,100], [100,101,899,900,100]])
        self.assertEqual(_measure(samples)[0][:,0].tolist(), [1,0,0,1])

    def test_no_code_execution(self):
        for text in ["open('data')", "X.shape", "__import__('os')", "actual", "2**100", "X[0]"]:
            with self.assertRaises(ValueError):
                calculate(text, {"X":np.ones(4)})

    def test_near_misses_cannot_pass(self):
        x = np.array([0,1,50,2,3])
        s = metrics(x, x+1)
        self.assertGreater(s["score"], .99)
        self.assertFalse(passed(s))
        self.assertTrue(passed(metrics(x, x)))

    def test_fit_uses_only_provided_training_prefix(self):
        prediction, offsets, _ = assess("X", "global", {"X":np.array([998.,100.,15.])},
                                         np.array([1,103]))
        self.assertEqual(offsets,[3])
        self.assertEqual(prediction.tolist(),[1,103,18])

    def test_locked(self):
        from automl.equation_lab import heldout
        with tempfile.TemporaryDirectory() as td, patch("automl.equation_lab.history") as loader:
            self.assertEqual(heldout(Path(td),False,{}),{"state":"locked"})
            loader.assert_not_called()

    def test_review_schedule(self):
        from automl.equation_lab import schedule
        today = dt.date(2026,4,8)
        history_log = [dict(date=(today-dt.timedelta(days=i)).isoformat(),
                            select=dict(score=.9,exact=.1)) for i in range(7,0,-1)]
        self.assertEqual(schedule(history_log,today),(7,True,.8))
        self.assertFalse(schedule(history_log[1:],today)[1])
        self.assertFalse(schedule(history_log[:-1],today)[1])

    def test_calendar_choice_boundaries(self):
        from automl.calendar_formulas import WEEK
        from automl.calendar_policy import compare, select_rules
        candidates = [{"expr":"X", "kind":"none"}, {"expr":"500","kind":"global"}]
        with self.assertRaises(ValueError):
            select_rules(features(history(year=2024)), candidates, WEEK)
        for result in compare(candidates, WEEK).values():
            self.assertEqual(sum(row["select"]["n"] for row in result["rows"]), 1460)
            self.assertEqual(sum(row["replay"]["n"] for row in result["rows"]), 1462)
            self.assertEqual(sum(row["replay"]["hits"] for row in result["rows"]),
                             result["replay"]["hits"])

    def test_evolution_and_rewards(self):
        from automl.formula_search import search
        df = features(history(year=2023))
        ranked, _, _, _ = search(df,20261228,[],[],.4,generations=2,batch=18)
        candidates = {(r["expr"],r["kind"]):r for r in ranked}
        self.assertGreater(sum(r["reward"] is not None for r in ranked), 15)
        for record in ranked:
            if record["parent"]:
                parent = candidates[tuple(record["parent"])]
                self.assertAlmostEqual(record["fitness"]-parent["fitness"],record["reward"])
                change = record["select"]["hits"]-parent["select"]["hits"]
                if change:
                    self.assertGreater(change*record["reward"],0)
        with self.assertRaises(ValueError):
            search(features(history(year=2024)),20261228,[],[],.4)


if __name__ == "__main__":
    unittest.main()
