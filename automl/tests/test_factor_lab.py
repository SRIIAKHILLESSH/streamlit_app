"""Run with python -m unittest automl.tests.test_factor_lab."""
import unittest

import numpy as np
import pandas as pd

from automl import factor_lab as lab
from automl.equation_data import history
from automl.factor_rules import History, rules


def ledger(days, start="2023-01-01"):
    dates = pd.date_range(start, periods=days).strftime("%Y-%m-%d").repeat(2)
    return pd.DataFrame(dict(date=dates, S=np.arange(2*days) % 2,
                             actual=np.arange(2*days) % 1000))


class FactorTests(unittest.TestCase):
    def test_definitions_and_pre_draw_invariance(self):
        frame = ledger(370)
        ix = [730, 731]
        before = list(rules(History(frame).windows(ix)))
        self.assertEqual(len(before), 100)
        self.assertEqual(len({name for name, *_ in before}), 100)
        self.assertEqual(len({desc for _, desc, *_ in before}), 100)
        frame.loc[731:, "actual"] = 0
        for original, changed in zip(before, rules(History(frame).windows(ix)), strict=True):
            name, description, mask, active = original
            self.assertEqual((name, description), changed[:2])
            self.assertEqual(mask.shape, (2, 1000))
            self.assertEqual(mask.dtype, bool)
            np.testing.assert_array_equal(mask, changed[2], err_msg=name)
            np.testing.assert_array_equal(active, changed[3], err_msg=name)

    def test_calendar_dates_and_rolling_draws_at_evening(self):
        frame = ledger(366)
        window = History(frame).windows([731])
        # At evening, 730 is the current midday and 729 is yesterday evening.
        np.testing.assert_array_equal(window.positions(365)[1], np.arange(729, -1, -1))
        np.testing.assert_array_equal(window.positions(7)[1], np.arange(729, 715, -1))
        np.testing.assert_array_equal(window.positions(14, "rolling")[1], np.arange(730, 716, -1))
        masks = [m[0] for _, _, m, _ in rules(window)]
        self.assertEqual(masks[0][[716, 730]].tolist(), [False, True])
        self.assertEqual(masks[2][[716, 730]].tolist(), [True, False])
        self.assertEqual(masks[7].sum(), 270)
        # A missing result must not extend the calendar window into day eight.
        short = History(frame.drop(index=720)).windows([730])
        self.assertEqual(len(short.positions(7)[1]), 13)
        self.assertEqual(len(short.positions(14, "rolling")[1]), 14)

    def test_reset_and_climb_boundaries(self):
        frame = ledger(13)
        frame.loc[13:19, "actual"] = [0, 100, 101, 899, 900, 999, 0]
        window = History(frame).windows(np.arange(14, 21))
        by_name = {name: (mask, active) for name, _, mask, active in rules(window)}
        reset, high = by_name["Reset after a high"]
        self.assertEqual(high.tolist(), [False, False, False, False, True, True, False])
        np.testing.assert_array_equal(np.flatnonzero(reset[4]), np.arange(101))
        higher, low = by_name["Higher after a low"]
        self.assertEqual(low.tolist(), [True, True, False, False, False, False, True])
        self.assertEqual(higher[0, :2].tolist(), [False, True])
        self.assertEqual(higher[1, 100:102].tolist(), [False, True])
        climb, active = by_name["Climb to a high"]
        self.assertTrue(active[2])
        np.testing.assert_array_equal(np.flatnonzero(climb[2]), np.arange(900, 1000))

    def test_all_tied_digits_qualify(self):
        frame = ledger(8)
        frame["actual"] = [0, 100] * 8
        masks = [m[0] for _, _, m, _ in rules(History(frame).windows([14]))]
        np.testing.assert_array_equal(np.flatnonzero(masks[20]), np.arange(200, 1000))
        np.testing.assert_array_equal(np.flatnonzero(masks[30]), np.arange(200))

    def test_null_probabilities_and_adjustment(self):
        sizes = np.array([[-1, 0, 1000, 500], [100, 1000, 0, 500]])
        hits = np.array([[0, 0, 1, 1], [0, 1, 0, 0]], dtype=bool)
        result = lab.summarize(sizes, hits)
        np.testing.assert_array_equal(result.draws, [1, 2, 2, 2])
        np.testing.assert_allclose(result.expected, [.1, 1, 1, 1])
        np.testing.assert_allclose(result.variation, [.09, 0, 0, .5])
        np.testing.assert_allclose(result.p, 1)
        with self.assertRaises(ValueError):
            lab.summarize(sizes, ~hits)

        # A path and its complement must have identical two-sided evidence.
        sizes = np.tile([200, 800, 500], (24, 1))
        hits = np.tile([True, False, True], (24, 1))
        hits[::2, 2] = False
        result = lab.summarize(sizes, hits)
        p = 1 / np.mean((lab.TILTS / (.8 + .2*lab.TILTS))**24)
        np.testing.assert_allclose(result.p, [p, p, 1])
        np.testing.assert_allclose(result.holm, [3*p, 3*p, 1])

    def test_frozen_weights_and_date_limits(self):
        rows = history(year=2024)
        frame = rows[rows.date.between("2010-12-01", "2010-12-31")
                     | rows.date.between("2023-11-01", "2024-02-29")].reset_index(drop=True)
        original, _ = lab.experiment(frame)
        replay = frame.date >= "2024-01-01"
        frame.loc[replay, "actual"] = (frame.loc[replay, "actual"] + 17) % 1000
        changed, _ = lab.experiment(frame)
        pd.testing.assert_frame_equal(original.filter(regex="^fit_"), changed.filter(regex="^fit_"))
        np.testing.assert_array_equal(original.weight, changed.weight)
        self.assertTrue((original.replay_hits != changed.replay_hits).any())
        frame.loc[len(frame)-1, "date"] = "2026-01-01"
        with self.assertRaises(ValueError):
            lab.experiment(frame)

    def test_archived_absence_counts(self):
        frame = history(year=2025)
        archived = pd.read_csv(lab.FOLDER / "factors.csv").set_index("id").loc[1]
        dates = pd.DatetimeIndex(frame.date).to_numpy(dtype="datetime64[D]")
        for stage, start, end, hits in (("fit", lab.FIRST, lab.SPLIT, 9369),
                                        ("replay", lab.SPLIT, "2026-01-01", 1443)):
            ix = np.flatnonzero((frame.date >= start) & (frame.date < end))
            # Direct date slices independent of the rolling window implementation.
            values = frame.actual.to_numpy()
            left = dates.searchsorted(dates[ix] - np.timedelta64(7, "D"))
            right = dates.searchsorted(dates[ix])
            direct = sum(values[i] not in values[a:b] for i, a, b in zip(ix, left, right))
            self.assertEqual(direct, hits)
            self.assertEqual(archived[stage + "_hits"], hits)
            self.assertEqual(archived[stage + "_draws"], len(ix))


if __name__ == "__main__":
    unittest.main()
