"""Small offline checks for the prior and the published evaluation."""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from report import read_scores
from robustness import frozen_co2, stress_conditions


class ComparisonTests(unittest.TestCase):
    def test_freeze_changes_only_query_co2(self):
        context = np.arange(12).reshape(4, 3)
        query = context.copy() + 10
        original = query.copy()
        (name, calibration, frozen), = frozen_co2(context, query, 1)
        self.assertEqual(name, "frozen-co2")
        np.testing.assert_array_equal(calibration, np.arange(12).reshape(4, 3))
        np.testing.assert_array_equal(frozen[:, :-1], original[:, :-1])
        np.testing.assert_array_equal(frozen[:, -1], original[0, -1])
        np.testing.assert_array_equal(query, original)

    def test_paired_spikes(self):
        x = np.arange(300, dtype=np.float32).reshape(100, 3)
        conditions = {name: (c, q) for name, c, q in stress_conditions(x[:32], x[32:], 1)}
        both = np.concatenate(conditions["both"])
        dense = np.concatenate(conditions["both-double-rate"])
        self.assertTrue(np.any(both != x))
        np.testing.assert_array_equal(dense[both != x], both[both != x])
        np.testing.assert_array_equal(conditions["context-only"][0], both[:32])
        np.testing.assert_array_equal(conditions["context-only"][1], x[32:])
        np.testing.assert_array_equal(conditions["query-only"][0], x[:32])
        np.testing.assert_array_equal(conditions["query-only"][1], both[32:])

    def test_published_scores(self):
        self.assertEqual(len(read_scores(Path("results"), ["42", "43", "44"])), 5170)

    def test_reject_incomplete_or_duplicate_pairs(self):
        with Path("results/occupancy.csv").open() as source:
            header, row = list(csv.reader(source))[:2]
        with tempfile.TemporaryDirectory() as tmp:
            for rows, reason in (([row], "missing"), ([row, row], "duplicate"),
                                 ([row[:5] + ["nan", "0"]], "invalid")):
                with (Path(tmp) / "occupancy.csv").open("w", newline="") as file:
                    csv.writer(file).writerows([header, *rows])
                with self.assertRaisesRegex(ValueError, reason):
                    read_scores(Path(tmp), ["42", "43", "44"])
