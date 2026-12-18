# SPDX-License-Identifier: AGPL-3.0-only
"""Rotational CC parity and cache checks. Pass --benchmark for CPU timings."""
import sys
from time import perf_counter
import unittest
from unittest.mock import patch

import numpy as np
from scipy.ndimage import rotate

import teach_similarity as ts


def _points(n, shape, rng):
    positions = rng.uniform((0, 0), shape[::-1], (n, 2))
    return [dict(x=x, y=y) for x, y in positions]


class GallerySimilarityTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(417)
        self.a, self.b = rng.normal(size=(2, 257, 283)).astype(np.float32)
        self.example = dict(x=113.35, y=171.1)
        self.picks = [dict(x=x, y=y) for x, y in [
            (0, 0), (13.6, 198.1), (173.22, 249.20), (282.999, 256.999),
            (15.181, 20.83), (141.6, 67.61), (131.5, 193.5)]]
        self.gallery = ts.GallerySimilarity()

    def run_search(self, **override):
        params = dict(field=0, plane=self.a, candidates=self.picks, example_field=1,
                      example_plane=self.b, example=self.example, diameter=23.75, source="raw")
        return self.gallery.score(**(params | override))

    def test_curator_values_including_subpixel_corners_and_antialias(self):
        # Golden values generated with Particle Curator's _crop at x-.5,y-.5,
        # width=1.5*d, side=96, display=False, then describe and rank([0], []).
        # Keep this check self-contained in the standalone release.
        expected = {
            23.75: [.2144167572, .1649022102, .1892023236, .2355533540,
                    .1577968895, .1870182157, .2487414926],
            100.5: [.1221225858, .0911760703, .1353569776, .1272814721,
                    .1407547742, .1246563196, .1541813910],
        }
        for diameter, values in expected.items():
            result = self.run_search(diameter=diameter)
            np.testing.assert_allclose(result, values, atol=3e-5)
            # A sparse query prefilters only the local patch.
            other = ts.GallerySimilarity()
            for i, p in enumerate(self.picks):
                one = other.score(0, self.a, [p], 1, self.b, self.example, diameter, "raw")
                self.assertAlmostEqual(one[0], result[i], places=6)

    def test_rotation_gain_order_and_no_pixel_changes(self):
        y, x = np.mgrid[:96, :96] - 47.5
        a = (np.sin(.12*x - .16*y) + .6*np.cos(.21*x + .07*y)
             + 1.5*np.exp(-((x-11)**2 + (y+9)**2)/45)).astype(np.float32)
        image = np.hstack((a, np.rot90(a), rotate(a, 33.75, reshape=False, mode="reflect"),
                           2.3*a + 20, np.cos(30*np.hypot(x, y)/64), np.zeros_like(a)))
        image = image.astype(np.float32)
        image.setflags(write=False)
        picks = [dict(x=i*96 + 48, y=48, score=i/10) for i in range(6)]
        prior = [p.copy() for p in picks]
        values = self.gallery.score(0, image, picks, 0, image, picks[0], 64, "denoised")
        self.assertEqual(prior, picks)
        self.assertTrue(all(type(v) is float and -1 <= v <= 1 for v in values))
        np.testing.assert_allclose(values[:4], 1., atol=2e-5)
        self.assertLess(values[4], .1)
        self.assertEqual(values[5], 0.)

    def test_blank_partial_crops_and_empty_galleries(self):
        blank = np.full_like(self.b, 7.1)
        self.assertEqual(self.run_search(candidates=[]), [])
        scores = self.run_search(example_plane=blank, example=dict(x=24., y=.5), diameter=64)
        self.assertEqual(scores, [0.] * len(self.picks))

    def test_cache_reorder_and_key_boundaries(self):
        scores = self.run_search()
        with patch.object(ts, "_describe", wraps=ts._describe) as describe:
            self.assertEqual(self.run_search(candidates=self.picks[::-1]), scores[::-1])
            self.assertEqual(self.run_search(candidates=self.picks[:2]*2), scores[:2]*2)
            self.run_search(example_field=0, example_plane=self.a, example=self.picks[1])
            describe.assert_not_called()
            self.run_search(candidates=[dict(self.picks[2], x=173.23)])
            self.assertEqual(describe.call_count, 1)
            self.run_search(field=2)
            self.assertEqual(describe.call_count, 2)
            self.run_search(diameter=24)
            self.assertEqual(describe.call_count, 4)
            changed = self.run_search(source="denoised", plane=self.b, example_plane=self.a)
            self.assertEqual(describe.call_count, 6)
            self.assertFalse(np.allclose(changed, scores))
            self.assertEqual(self.run_search(), scores)

    def test_bounded_work_and_eviction(self):
        picks = _points(211, self.a.shape, np.random.default_rng(442))
        with patch.object(ts, "_CACHE_ROWS", 128), patch.object(
                ts, "_describe", wraps=ts._describe) as encode:
            scores = self.run_search(candidates=picks)
            self.assertEqual(len(self.gallery._cache), 128)
            self.assertTrue(all(len(args[0]) <= ts._BATCH for args, _ in encode.call_args_list))
            repeat = self.run_search(candidates=picks[::-1])
            np.testing.assert_allclose(repeat, scores[::-1], atol=1e-6)

    def test_invalid_requests(self):
        for bad in [dict(candidates=None), dict(candidates=[None]), dict(example=dict(y=3)),
                    dict(example_field=True), dict(field=-1), dict(plane=self.a[0]),
                    dict(example_plane=np.full_like(self.b, np.inf)), dict(source="display"),
                    *(dict(diameter=x) for x in (0, -4, True, np.nan, np.inf)),
                    *(dict(candidates=[dict(x=x, y=1)]) for x in (-.5, np.nan, 283, True))]:
            with self.subTest(keys=list(bad)), self.assertRaises(ValueError):
                self.run_search(**bad)


def _benchmark():
    rng = np.random.default_rng(742)
    plane = rng.normal(size=(1024, 1440)).astype(np.float32)
    picks = _points(512, plane.shape, rng)
    for diameter in (18, 50, 100, 150):
        times = []
        for _ in range(5):
            gallery = ts.GallerySimilarity()
            start = perf_counter()
            gallery.score(0, plane, picks, 0, plane, picks[0], diameter, "raw")
            mid = perf_counter()
            gallery.score(0, plane, picks, 0, plane, picks[1], diameter, "raw")
            times.append((mid - start, perf_counter() - mid))
        first, repeat = np.median(times, axis=0) * 1000
        print(f"512 candidates, {diameter} px diameter, {first:.2f} ms cold, "
              f"{repeat:.2f} ms with a different example")


if __name__ == "__main__":
    if sys.argv[1:] == ["--benchmark"]:
        _benchmark()
    else:
        unittest.main()
