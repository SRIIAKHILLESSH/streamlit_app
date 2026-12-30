"""Offline Daily 3 wheel checks. Run with python -m unittest test_wheel."""
import datetime as dt
import math
import tempfile
import unittest
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from automl import common, daily_experiment as exp, wheel
from test_daily_experiment import history


class WheelMathTests(unittest.TestCase):
    def test_distinct_orders_preserve_zeroes(self):
        self.assertEqual(wheel.orders("600"), ("006", "060", "600"))
        self.assertEqual(wheel.orders("030"), ("003", "030", "300"))
        self.assertEqual(wheel.orders("310"), ("013", "031", "103", "130", "301", "310"))
        self.assertEqual(wheel.orders("000"), ("000",))

    def test_uniform_ties_and_total_straight_coverage(self):
        tickets = wheel.tickets({"links": [[0] * 10 for _ in range(3)]})
        self.assertEqual(len(tickets), 210)
        self.assertEqual(Counter(t["ways"] for t in tickets), {6: 120, 3: 90})
        self.assertEqual([t["digits"] for t in tickets],
                         sorted((t["digits"] for t in tickets), key=lambda s: (-len(set(s)), s)))
        for t in tickets:
            self.assertEqual(t["ways"], len(t["orders"]))
            self.assertAlmostEqual(t["prob"], t["ways"] / 1000)
        # At one unit per straight order, all tickets cost 990 units and cover
        # every non-triple exactly once.
        self.assertEqual(sum(t["ways"] for t in tickets), 990)
        covered = sorted(s for t in tickets for s in t["orders"])
        self.assertEqual(covered, [f"{i:03d}" for i in range(1000) if i % 111])

    def test_probability_aggregation_against_each_straight(self):
        counts = [[(j + 1) * (d % 4) + (d == j) for d in range(10)] for j in range(3)]
        row = {"links": counts}
        actual = wheel.probabilities(row)
        self.assertEqual(actual.shape, (3, 10))
        expected = [[(x + 10) / (sum(place) + 100) for x in place] for place in counts]
        np.testing.assert_allclose(actual, expected)
        np.testing.assert_allclose(actual.sum(axis=1), 1)
        # Enumerate straight numbers, accumulating integer numerators so that
        # mathematically tied probabilities stay tied even for unequal counts.
        mass = Counter()
        orders = defaultdict(list)
        for value in range(1000):
            number = f"{value:03d}"
            key = "".join(sorted(number))
            mass[key] += math.prod(counts[j][int(d)] + 10 for j, d in enumerate(number))
            orders[key].append(number)
        denom = math.prod(100 + sum(place) for place in counts)
        self.assertEqual(sum(mass.values()), denom)
        ranked = sorted((key for key in mass if len(set(key)) > 1), key=lambda k: (-mass[k], k))
        for rank, (key, ticket) in enumerate(zip(ranked, wheel.tickets(row), strict=True), 1):
            self.assertEqual((ticket["rank"], ticket["digits"]), (rank, key))
            self.assertEqual(ticket["orders"], tuple(orders[key]))
            self.assertEqual(ticket["ways"], len(orders[key]))
            self.assertAlmostEqual(ticket["prob"], mass[key] / denom)


class WheelLedgerTests(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))

    def update(self, frame, now=None):
        last = frame.iloc[-1]
        now = now or common.draw_time_utc(last.date, last.draw_type) + dt.timedelta(minutes=10)
        return wheel.update(frame, self.out, Mock(return_value=now))

    def test_new_archive_permutations_triples_and_conflicts(self):
        first = self.update(history())
        self.assertEqual([(r["date"], r["session"], r["stage"]) for r in first],
                         exp.targets("2026-12-31", "midday"))
        self.assertEqual(wheel.read_scores(self.out), [])
        self.assertEqual(self.update(history()), [])
        for r in first:
            self.assertEqual(r["previous"], "006")
            self.assertEqual(r["picks"], [t["digits"] for t in wheel.tickets(r)])
            self.assertEqual(len(set(r["picks"])), 210)

        evening = ("2026-12-31", "evening", "600")
        nightly = self.update(history(evening))
        self.assertEqual([(r["date"], r["session"], r["stage"]) for r in nightly],
                         exp.targets(*evening[:2]))
        self.assertEqual(wheel.load_archive(self.out), first + nightly)
        [scored] = wheel.read_scores(self.out)
        self.assertEqual((scored["actual"], scored["digits"], scored["rank"]),
                         ("600", "006", str(first[0]["picks"].index("006") + 1)))

        midday = ("2027-01-01", "midday", "000")
        self.update(history(evening, midday))
        scores = wheel.read_scores(self.out)
        self.assertEqual(len(scores), 3)
        misses = [s for s in scores if s["date"] == midday[0]]
        self.assertEqual({s["stage"] for s in misses}, {"preview", "nightly"})
        for s in misses:
            self.assertEqual((s["actual"], s["digits"], s["rank"]), ("000", "000", ""))
        before = {f: f.read_bytes() for f in self.out.iterdir() if f.is_file()}
        self.assertEqual(self.update(history(evening, midday)), [])
        # Even a change that leaves the sorted digits unchanged is a conflict.
        with self.assertRaises(ValueError):
            self.update(history((*evening[:2], "060"), midday))
        self.assertEqual(before, {f: f.read_bytes() for f in self.out.iterdir() if f.is_file()})

    def test_deadline_and_no_backdating(self):
        cutoff = common.draw_time_utc("2026-12-31", "evening") - dt.timedelta(minutes=2)
        previews = self.update(history(), cutoff)
        self.assertEqual([r["stage"] for r in previews], ["preview", "preview"])
        self.assertTrue(all(dt.datetime.fromisoformat(r["created"]) == cutoff for r in previews))
        late = common.draw_time_utc("2027-01-01", "evening") + dt.timedelta(minutes=1)
        self.assertEqual(self.update(history(("2026-12-31", "evening", "007")), late), [])
        self.assertEqual(wheel.load_archive(self.out), previews)
        self.assertEqual(wheel.read_scores(self.out), [])

    def test_real_link_counts_use_exact_date_and_session(self):
        stream = common.load_stream()
        stream = stream[stream.date <= "2025-12-31"]
        # Reconstruct the matching counts using a plain date and session lookup.
        for source in ("midday", "evening"):
            end = stream[stream.draw_type == source].index[-1]
            frame = stream.loc[:end]
            last = frame.iloc[-1]
            lookup = {(dt.date.fromisoformat(d), session): value
                      for d, session, value in zip(frame.date, frame.draw_type, frame.number)}
            created = self.update(frame)
            self.assertEqual(len(created), len(exp.targets(last.date, source)))
            for r in created:
                delta = dt.date.fromisoformat(r["date"]) - dt.date.fromisoformat(last.date)
                expected = [[0] * 10 for _ in range(3)]
                for (day, session), value in lookup.items():
                    if session != r["session"]:
                        continue
                    previous = lookup.get((day - delta, source))
                    if previous is not None:
                        for j, digit in enumerate(previous):
                            if digit == last.number[j]:
                                expected[j][int(value[j])] += 1
                self.assertTrue(all(sum(place) > 0 for place in expected))
                self.assertEqual(r["links"], expected)


if __name__ == "__main__":
    unittest.main()
