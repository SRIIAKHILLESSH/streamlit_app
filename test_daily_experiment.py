"""Offline checks for the Daily 3 forecast ledger. Run with python -m unittest test_daily_experiment."""
import datetime as dt
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from automl import common, daily_experiment as experiment
from automl.calendar_checks import calendar_report, holiday_flags


def history(*extra):
    draws = [
        ("2026-12-29", "midday", "001"), ("2026-12-29", "evening", "234"),
        ("2026-12-30", "midday", "343"), ("2026-12-30", "evening", "830"),
        ("2026-12-31", "midday", "006"), *extra,
    ]
    frame = pd.DataFrame(draws, columns=["date", "draw_type", "number"])
    frame["n"] = frame.number.astype(int)
    return frame


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))

    def update(self, frame, now=None):
        last = frame.iloc[-1]
        now = now or common.draw_time_utc(last.date, last.draw_type) + dt.timedelta(minutes=10)
        return experiment.update(frame, out=self.out, clock=Mock(return_value=now))

    def test_preview_and_nightly_are_independent_and_immutable(self):
        first = self.update(history())
        self.assertEqual([(r["date"], r["session"], r["stage"]) for r in first], [
            ("2026-12-31", "evening", "update"),
            ("2027-01-01", "midday", "preview"),
            ("2027-01-01", "evening", "preview"),
        ])
        for row in first:
            self.assertEqual((row["trained"], row["previous"], row["source"]), (5, "006", "midday"))
            self.assertEqual(len(row["picks"]), 100)
            self.assertEqual(len(set(row["picks"])), 100)
            self.assertTrue(all(len(n) == 3 and n.isdigit() for n in row["picks"]))
            self.assertEqual(row["holiday"], row["date"] == "2027-01-01")
        # Pick a synthetic hit, then a miss against both independent midday lists.
        evening = ("2026-12-31", "evening", first[0]["picks"][9])
        nightly = self.update(history(evening))
        self.assertEqual([(r["date"], r["session"], r["stage"]) for r in nightly], [
            ("2027-01-01", "midday", "nightly"), ("2027-01-01", "evening", "nightly")])
        self.assertEqual(experiment.load_archive(self.out), first + nightly)
        self.assertEqual([r["trained"] for r in nightly], [6, 6])
        miss = next(f"{i:03}" for i in range(1000)
                    if f"{i:03}" not in first[1]["picks"] + nightly[0]["picks"])
        midday = ("2027-01-01", "midday", miss)
        self.update(history(evening, midday))
        scores = experiment.read_scores(self.out)
        self.assertEqual([(r["stage"], r["actual"], r["hit"], r["rank"]) for r in scores], [
            ("update", evening[2], "1", "10"), ("preview", miss, "0", ""), ("nightly", miss, "0", "")])
        self.assertEqual(json.loads((self.out / "calendar.json").read_text())["draws"], 7)
        before = {f: f.read_bytes() for f in self.out.iterdir()}
        self.assertEqual(self.update(history(evening, midday)), [])
        changed = (*midday[:2], "444" if miss != "444" else "555")
        with self.assertRaises(ValueError):
            self.update(history(evening, changed))
        self.assertEqual(before, {f: f.read_bytes() for f in self.out.iterdir()})

    def test_duplicate_and_future_inputs_rejected_before_writing(self):
        with self.assertRaises(ValueError):
            self.update(history(("2026-12-31", "midday", "008")))
        with self.assertRaises(ValueError):
            self.update(history(), common.draw_time_utc("2026-12-31", "midday") - dt.timedelta(seconds=1))
        self.assertEqual(list(self.out.iterdir()), [])

    def test_deadline_at_start_and_after_fitting(self):
        deadline = common.draw_time_utc("2026-12-31", "evening") - dt.timedelta(minutes=2)
        before = deadline - dt.timedelta(seconds=1)
        for times, expected in [([before] * 3, 3), ([deadline] * 3, 2), ([before, before, deadline], 2)]:
            with self.subTest(times=times), tempfile.TemporaryDirectory(dir=self.out) as out:
                clock = Mock(side_effect=times + [deadline] * 8)
                new = experiment.update(history(), out=Path(out), clock=clock)
                self.assertEqual(len(new), expected)
                self.assertEqual(sum(r["stage"] == "update" for r in new), expected - 2)
                self.assertEqual(new, experiment.load_archive(Path(out)))

    def test_archive_rejects_duplicate_and_late_entries(self):
        row = self.update(history())[0]
        archive = self.out / "forecasts.jsonl"
        archive.write_text((json.dumps(row) + "\n") * 2, encoding="utf8")
        with self.assertRaises(ValueError):
            experiment.load_archive(self.out)
        row["created"] = common.draw_time_utc(row["date"], row["session"]).isoformat()
        archive.write_text(json.dumps(row) + "\n", encoding="utf8")
        with self.assertRaises(ValueError):
            experiment.load_archive(self.out)

    def test_goal_counts_only_nightly_and_persists(self):
        scores = [{"stage": "nightly", "hit": int(i < 584), "session": "midday" if i % 2 == 0 else "evening",
                   "date": (dt.date(2025, 1, 1) + dt.timedelta(days=i // 2)).isoformat()} for i in range(730)]
        self.assertFalse(experiment.achieved(scores[:-1] + [{"stage": "preview", "hit": 1}]))
        self.assertFalse(experiment.achieved(scores[1:] + [{"stage": "nightly", "hit": 0}]))
        self.assertTrue(experiment.achieved(scores + [{"stage": "update", "hit": 0}]))
        with patch.object(experiment, "read_scores", return_value=scores):
            self.assertEqual(self.update(history()), [])
        self.assertTrue((self.out / "goal.json").exists())
        self.assertEqual(self.update(history()), [])
        self.assertEqual(experiment.load_archive(self.out), [])


class CalendarTests(unittest.TestCase):
    def test_actual_observed_and_ordinary_dates(self):
        days = ["2020-06-19", "2021-06-18", "2021-06-19", "2021-12-31", "2022-01-01",
                "2026-07-03", "2026-07-04", "2026-07-05", "2026-11-26", "2026-11-27"]
        self.assertEqual(holiday_flags(days).tolist(), [False, True, True, True, True, True, True, False, True, False])

    def test_all_calendar_tests_use_one_holm_family(self):
        report = calendar_report(common.load_stream())
        self.assertEqual(report["n_tests"], 24)
        self.assertEqual(report["correction"], "Holm")
        adjusted = 0
        for i, row in enumerate(sorted(report["tests"], key=lambda r: r["p"])):
            adjusted = min(1.0, max(adjusted, (24 - i) * row["p"]))
            self.assertAlmostEqual(row["p_adjusted"], adjusted)


if __name__ == "__main__":
    unittest.main()
