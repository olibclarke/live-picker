# SPDX-License-Identifier: AGPL-3.0-only
import json
import math
import unittest

import numpy as np

from filament_metrics import aggregate, compare


def traces(*lines):
    return [dict(id=str(i), points=line) for i, line in enumerate(lines)]


def line(x0=0, x1=100, y=0):
    return [[x0, y], [x1, y]]


def score(pred, refs, **changes):
    return compare(pred, refs, **(dict(psize=1, diameter=20, spacing=10) | changes))


class FilamentMetricsTests(unittest.TestCase):
    def test_reversal_different_vertex_density_and_binning(self):
        a = traces([[0,0], [3,4], [3,4], [3,10]])
        b = traces([[3,10], [3,8], [3,4], [1.5,2], [0,0]])
        row = score(a, b, psize=2, spacing=3)
        self.assertEqual(row["pred_length_A"], 22)
        self.assertEqual(row["pred_segments"], 8)
        self.assertEqual(row["matched_segments"], 8)
        for k in ("coverage", "support", "f1", "trace_recall", "segment_f1"):
            self.assertAlmostEqual(row[k], 1)
        np.testing.assert_allclose(row["errors_A"], 0, atol=1e-12)
        np.testing.assert_allclose(row["angles_deg"], 0, atol=1e-12)

    def test_exact_interval_end_caps_and_single_trace_threshold(self):
        # A 3 Å lateral offset leaves 4 Å along the reference at each end.
        for length in (40, 42):
            pred = traces(line(20, 20+length, 3))
            row = score(pred, traces(line()), spacing=19)
            self.assertEqual(row["covered_ref_A"], length+8)
            self.assertEqual(row["coverage"], (length+8)/100)
            self.assertEqual(row["support"], 1)
            self.assertEqual(row["recovered_traces"], int(length == 42))

    def test_inclusive_radius_after_rotation(self):
        for theta in np.deg2rad([0, 5, 30, 45, 85, 93]):
            c, s = math.cos(theta), math.sin(theta)
            rot = np.array([[c,s], [-s,c]])
            refs = traces(line() @ rot)
            row = score(traces(line(y=5) @ rot), refs)
            self.assertAlmostEqual(row["coverage"], 1)
            self.assertAlmostEqual(row["support"], 1)
            self.assertEqual(row["matched_segments"], 11)
            self.assertAlmostEqual(row["median_error_A"], 5)
            out = score(traces(line(y=5.001) @ rot), refs)
            self.assertEqual(out["proximity_f1"], 0)
            self.assertEqual(out["matched_segments"], 0)

    def test_crossing_and_undirected_angle_limit(self):
        cross = score(traces([[50,-25],[50,25]]), traces(line()))
        self.assertEqual(cross["proximity_coverage"], .1)
        self.assertEqual(cross["proximity_support"], .2)
        self.assertEqual(cross["f1"], 0)
        self.assertEqual(cross["matched_segments"], 0)
        for angle in (30, 30.01):
            x, y = 8*math.cos(math.radians(angle)), 8*math.sin(math.radians(angle))
            out = score(traces([[x,y],[-x,-y]]), traces(line(-8,8)), spacing=20)
            self.assertEqual(out["matched_segments"], int(angle == 30))
            self.assertAlmostEqual(out["coverage"], int(angle == 30))
            self.assertAlmostEqual(out["proximity_coverage"], 1)
            if angle == 30:
                self.assertAlmostEqual(out["median_angle_deg"], 30)

    def test_fragments_joins_and_redundant_predictions(self):
        whole = traces(line())
        pieces = traces(line(0,25), line(35,60), line(70,100))
        split = score(pieces, whole)
        self.assertEqual(split["coverage"], 1)
        self.assertEqual(split["trace_recall"], 0)
        self.assertEqual(split["fragmented_traces"], 1)
        self.assertEqual(split["false_joins"], 0)
        joined = score(whole, pieces)
        self.assertEqual(joined["false_joins"], 1)
        self.assertEqual(joined["recovered_traces"], 3)
        self.assertEqual(joined["fragmented_traces"], 0)
        duplicate = score(traces(line(), line()), whole)
        self.assertEqual(duplicate["fragmented_traces"], 0)
        self.assertEqual(duplicate["coverage"], 1)
        self.assertEqual(duplicate["segment_precision"], .5)
        self.assertEqual(duplicate["matched_segments"], 11)

    def test_segment_assignment_maximizes_count_before_distance(self):
        def centred(x):
            return line(x-.25, x+.25)
        # Greedily pairing 1 with 0 would strand -2.
        pred = traces(centred(1), centred(-2))
        refs = traces(centred(0), centred(3))
        self.assertEqual(score(pred, refs, diameter=8)["errors_A"], [2,2])
        self.assertEqual(score(pred, refs, diameter=24)["errors_A"], [2,2])

    def test_pooled_lengths_counts_and_errors(self):
        a = score(traces(line(y=3)), traces(line()))
        b = score(traces(line(0,20,1)), traces(line(0,20)))
        c = score([], traces(line(0,80)))
        self.assertIsNone(c["support"])
        self.assertIsNone(c["median_angle_deg"])
        self.assertEqual(c["segment_f1"], 0)
        pooled = aggregate(iter([a,b,c]))
        self.assertEqual(pooled["trace_recall"], 2/3)
        self.assertEqual(pooled["segment_recall"], 14/23)
        self.assertEqual(pooled["coverage"], .6)
        self.assertEqual(pooled["support"], 1)
        self.assertAlmostEqual(pooled["f1"], .75)
        self.assertEqual(pooled["median_error_A"], 3)
        self.assertEqual(pooled["p95_error_A"], 3)
        self.assertEqual(pooled, aggregate([aggregate([a,b]),c]))
        self.assertEqual(aggregate([]), score([], []))
        json.dumps([pooled, a, b, c, aggregate([])], allow_nan=False)

    def test_invalid_geometry_or_scale(self):
        for bad in ([], [[0,0]], [[0,0],[0,0]], [[1,2],[3,math.nan]], [[0],[1]]):
            with self.assertRaises(ValueError):
                score(traces(bad), [])
        with self.assertRaises(ValueError):
            score(traces(line())+traces(line()), [])
        for arg in ("psize", "diameter", "spacing"):
            for x in (0, -1, math.inf, math.nan):
                with self.assertRaises(ValueError):
                    score([], [], **{arg:x})


if __name__ == "__main__":
    unittest.main()
