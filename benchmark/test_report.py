"""Run with python3 -B -m unittest discover -s benchmark."""
import csv
import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import report


class ReportTests(unittest.TestCase):
    def test_release(self):
        for run in report.RUNS:
            groups = report.aggregate(report.load(run)["rows"])
            self.assertEqual(len(groups), 15 + 7 + 1)
            self.assertEqual(groups["ALL", "ALL"][0], 1939)
        scores = report.aggregate(report.load("r1")["rows"])["ALL", "ALL"]
        self.assertEqual(scores[4::3], (0.8207364904694188, 0.898036723636989, 0.9041533787041732))

    def test_reject_edits(self):
        data = report.load("r1")
        rows = data["rows"]
        for edited in (rows[:-1], rows[::-1], rows[1:] + [rows[1]], [[*rows[0][:5], 2, *rows[0][6:]], *rows[1:]]):
            with self.assertRaises(ValueError):
                report.validate(dict(data, rows=edited), "r1")
        with self.assertRaises(ValueError):
            report.validate(dict(data, protocol={}), "r1")
        with self.assertRaises(ValueError):
            report.report(["r2", "r2"], False)

    def test_macro_and_sample_sd(self):
        # Two objects in A, one in B. Failed frames remain in the denominator.
        zero = ["A", "t", "x", 0, True, *([0] * 6)]
        one = ["A", "t", "x", 1, False, *([1] * 6)]
        rows = [zero, one, ["A", "u", "y", *one[3:]], ["B", "v", "z", *zero[3:]]]
        self.assertEqual(report.aggregate(rows)["ALL", "ALL"][:5], (4, 2, 0.375, 0.375, 0.375))
        stream = io.StringIO()
        inputs = [{"rows": [[*one[:5], *([v] * 6)]]} for v in (0, 1)]
        with patch.object(report, "load", side_effect=inputs), redirect_stdout(stream):
            report.report(report.RUNS, False)
        stats = list(csv.DictReader(io.StringIO(stream.getvalue())))
        self.assertEqual([r["stat"] for r in stats], ["r1", "r2", "mean", "sample_sd"])
        self.assertEqual(float(stats[-2]["diagnostic_OA_fscore"]), 0.5)
        self.assertAlmostEqual(float(stats[-1]["diagnostic_OA_fscore"]), 2 ** -0.5)


if __name__ == "__main__":
    unittest.main()
