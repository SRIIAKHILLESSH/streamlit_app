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

    def archive_legacy(self):
        """Reproduce the old three forecasts, with their original evidence and cutoff."""
        stamp = common.draw_time_utc("2026-12-31", "midday") + dt.timedelta(minutes=5)
        rows = []
        for target in experiment.targets("2026-12-31", "midday"):
            row = experiment.fit(history(), *target)
            row.pop("pool_size", None)
            row.update(version="pairs-links-1", created=stamp.isoformat(), picks=row["picks"][:100])
            rows.append(row)
        (self.out / "forecasts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows),
                                                 encoding="utf8")
        return rows

    def test_preview_and_nightly_are_independent_and_immutable(self):
        first = self.update(history())
        self.assertEqual((experiment.POOL_SIZE, experiment.VERSION), (500, "pairs-links-2"))
        self.assertEqual([(r["date"], r["session"], r["stage"]) for r in first], [
            ("2026-12-31", "evening", "update"),
            ("2027-01-01", "midday", "preview"),
            ("2027-01-01", "evening", "preview"),
        ])
        for row in first:
            self.assertEqual((row["trained"], row["previous"], row["source"]), (5, "006", "midday"))
            self.assertEqual((row["pool_size"], row["version"]), (500, "pairs-links-2"))
            self.assertEqual(len(row["picks"]), 500)
            self.assertEqual(len(set(row["picks"])), 500)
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
        self.assertEqual([r["pool_size"] for r in scores], [500, 500, 500])
        self.assertTrue((self.out / "scores500.csv").exists())
        self.assertFalse((self.out / "scores.csv").exists())
        self.assertEqual([(r["stage"], r["actual"], r["hit"], r["rank"]) for r in scores], [
            ("update", evening[2], "1", "10"), ("preview", miss, "0", ""), ("nightly", miss, "0", "")])
        self.assertEqual(json.loads((self.out / "calendar.json").read_text())["draws"], 7)
        before = {f: f.read_bytes() for f in self.out.iterdir()}
        self.assertEqual(self.update(history(evening, midday)), [])
        changed = (*midday[:2], "444" if miss != "444" else "555")
        with self.assertRaises(ValueError):
            self.update(history(evening, changed))
        self.assertEqual(before, {f: f.read_bytes() for f in self.out.iterdir()})

    def test_pending_legacy_expands_once_and_scores_separately(self):
        old = self.archive_legacy()
        archive = self.out / "forecasts.jsonl"
        prior = archive.read_bytes()
        now = common.draw_time_utc("2026-12-31", "midday") + dt.timedelta(minutes=30)
        expanded = self.update(history(), now)
        self.assertEqual(len(expanded), 3)
        self.assertEqual(archive.read_bytes(), prior)
        self.assertEqual(experiment.load_archive(self.out), old + expanded)
        for original in old:
            new = next(r for r in expanded if r["stage"] == original["stage"]
                       and r["session"] == original["session"])
            self.assertEqual(new["created"], now.isoformat())
            self.assertEqual(new["expanded_from"], original["created"])
            self.assertEqual((new["version"], new["pool_size"]), ("pairs-links-2", 500))
            self.assertEqual(new["picks"][:100], original["picks"])
        self.assertEqual(self.update(history(), now + dt.timedelta(minutes=5)), [])
        self.assertEqual(experiment.load_archive(self.out), old + expanded)

        new = next(r for r in expanded if r["stage"] == "update")
        evening = ("2026-12-31", "evening", new["picks"][499])
        self.update(history(evening))
        scores = experiment.read_scores(self.out)
        self.assertEqual(sorted((r["pool_size"], r["hit"], r["rank"]) for r in scores),
                         [(100, "0", ""), (500, "1", "500")])
        for r in scores:
            self.assertEqual(r["actual"], evening[2])
            self.assertEqual(r["created"], old[0]["created"] if r["pool_size"] == 100 else new["created"])
        files = [self.out / name for name in ("scores.csv", "scores500.csv")]
        saved = [f.read_bytes() for f in files]
        self.assertEqual(self.update(history(evening)), [])
        self.assertEqual([f.read_bytes() for f in files], saved)

    def test_rank_501_misses(self):
        row = self.update(history())[0]
        rank = experiment.ranking(row)
        self.assertEqual(row["picks"][-1], f"{rank[499]:03d}")
        self.update(history(("2026-12-31", "evening", f"{rank[500]:03d}")))
        [outcome] = experiment.read_scores(self.out)
        self.assertEqual((outcome["pool_size"], outcome["hit"], outcome["rank"]), (500, "0", ""))

    def test_scored_legacy_is_preserved_and_only_pending_previews_expand(self):
        old = self.archive_legacy()
        evening = ("2026-12-31", "evening", old[0]["picks"][0])
        now = common.draw_time_utc(*evening[:2]) + dt.timedelta(minutes=10)
        legacy = self.out / "scores.csv"
        legacy.write_text("date,session,stage,created,actual,hit,rank,scored\n"
                          f"2026-12-31,evening,update,{old[0]['created']},{evening[2]},1,1,{now.isoformat()}\n",
                          encoding="utf8")
        saved = legacy.read_bytes()
        rows = self.update(history(evening), now)
        self.assertEqual(sorted(r["stage"] for r in rows), ["nightly", "nightly", "preview", "preview"])
        for row in rows:
            self.assertEqual(row["date"], "2027-01-01")
            if row["stage"] == "preview":
                original = next(r for r in old[1:] if r["session"] == row["session"])
                self.assertEqual(row["picks"][:100], original["picks"])
                self.assertEqual(row["previous"], "006")
                self.assertEqual(row["trained"], 5)
        self.assertEqual(legacy.read_bytes(), saved)
        self.assertFalse((self.out / "scores500.csv").exists())
        [outcome] = experiment.read_scores(self.out)
        self.assertEqual(outcome["pool_size"], 100)
        with self.assertRaises(ValueError):
            self.update(history((*evening[:2], old[0]["picks"][1])), now)
        self.assertEqual(legacy.read_bytes(), saved)

    def test_legacy_expansion_respects_deadline(self):
        old = self.archive_legacy()
        deadline = common.draw_time_utc("2026-12-31", "evening") - dt.timedelta(minutes=2)
        expanded = self.update(history(), deadline)
        self.assertEqual([r["stage"] for r in expanded], ["preview", "preview"])
        self.assertEqual(experiment.load_archive(self.out), old + expanded)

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
        archive = self.out / "forecasts500.jsonl"
        archive.write_text((json.dumps(row) + "\n") * 2, encoding="utf8")
        with self.assertRaises(ValueError):
            experiment.load_archive(self.out)
        row["created"] = common.draw_time_utc(row["date"], row["session"]).isoformat()
        archive.write_text(json.dumps(row) + "\n", encoding="utf8")
        with self.assertRaises(ValueError):
            experiment.load_archive(self.out)

    def test_archive_rejects_invalid_pool_sizes_and_duplicate_picks(self):
        row = self.update(history())[0]
        archive = self.out / "forecasts500.jsonl"
        for invalid in (dict(row, version="pairs-links-1"), dict(row, pool_size=100),
                        dict(row, picks=row["picks"][:100]), dict(row, picks=["000"] * 500)):
            archive.write_text(json.dumps(invalid) + "\n", encoding="utf8")
            with self.assertRaises(ValueError):
                experiment.load_archive(self.out)

    def test_legacy_goal_does_not_pause_larger_pool(self):
        legacy = self.out / "goal.json"
        legacy.write_text("{}", encoding="utf8")
        self.assertEqual(len(self.update(history())), 3)
        self.assertEqual(legacy.read_text(encoding="utf8"), "{}")

    def test_published_expansions_match_original_evidence_and_scores(self):
        archive = experiment.load_archive()
        originals = {experiment.forecast_key(r)[:3]: r for r in archive
                     if experiment.pool_size(r) == 100}
        expanded = [r for r in archive if "expanded_from" in r]
        self.assertTrue(expanded)
        for row in expanded:
            original = originals[experiment.forecast_key(row)[:3]]
            self.assertEqual(row["expanded_from"], original["created"])
            for field in ("cutoff", "source", "previous", "pairs", "links"):
                self.assertEqual(row[field], original[field])
            self.assertEqual(row["picks"][:100], original["picks"])
            order = experiment.ranking(row)
            self.assertEqual(row["picks"], [f"{n:03d}" for n in order[:500]])
            scores, terms = experiment.explain(row)
            self.assertEqual(terms.shape, (1000, 6))
            self.assertTrue(all(scores[i] >= scores[j] - 1e-13 for i, j in zip(order, order[1:])))

    def test_goal_counts_only_nightly_and_persists(self):
        scores = [{"stage": "nightly", "pool_size": 500, "hit": int(i < 584),
                   "session": "midday" if i % 2 == 0 else "evening",
                   "date": (dt.date(2025, 1, 1) + dt.timedelta(days=i // 2)).isoformat()} for i in range(730)]
        self.assertFalse(experiment.achieved([dict(r, pool_size=100) for r in scores]))
        self.assertFalse(experiment.achieved(scores[:-1] + [dict(scores[-1], pool_size=100, hit=1)]))
        self.assertFalse(experiment.achieved(scores[:-1] + [dict(scores[-1], stage="preview", hit=1)]))
        self.assertFalse(experiment.achieved(scores[1:] + [dict(scores[0], hit=0)]))
        self.assertTrue(experiment.achieved(scores + [dict(scores[-1], stage="update", hit=0)]))
        with patch.object(experiment, "read_scores", return_value=scores):
            self.assertEqual(self.update(history()), [])
        self.assertEqual(json.loads((self.out / "goal-500.json").read_text())["pool_size"], 500)
        self.assertFalse((self.out / "goal.json").exists())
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
