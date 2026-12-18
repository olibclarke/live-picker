# SPDX-License-Identifier: AGPL-3.0-only
"""Offline numerical checks for default single-particle ranking."""
from io import BytesIO
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import teach_discrimination as td
import teach_ranking as rank


class _Detector(nn.Module):
    """Cheap three-scale feature maps with the normal Detect hook interface."""
    def __init__(self):
        super().__init__()
        self.model = nn.ModuleList([nn.Identity()])
        self.shift = nn.Parameter(torch.linspace(-1., 1., 256), requires_grad=False)

    def forward(self, crops):
        levels = []
        for stride, channels in ((8, 64), (16, 128), (32, 256)):
            x = crops[:, :1, ::stride, ::stride]
            levels.append((x + self.shift[None, :channels, None, None]).relu())
        return self.model[-1](levels), None


class RankingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def setUp(self):
        rng = np.random.default_rng(2107)
        self.images = {0: rng.normal(size=(180, 164)).astype('f'),
                       1: rng.normal(size=(194, 184)).astype('f'),
                       2: None}
        self.images[1][100:] *= 4
        self.mask = np.zeros(self.images[1].shape, bool)
        self.mask[128:] = True
        # Field 2 is deliberately unreadable. Merely opening it must never
        # add an image or mask to calibration.
        self.masks = {1: self.mask, 2: object()}
        self.pos = [dict(field=i, x=x, y=y, kind='positive')
                    for i in (0, 1) for x in (31, 87, 131) for y in (24, 58)]
        self.neg = dict(field=1, x=35, y=159, kind='negative')
        self.picks = [dict(x=35, y=159, score=.87654321),
                      dict(x=31, y=24, score=.87654321),
                      dict(x=0., y=0., score=.3)]
        self.net = _Detector().eval()
        self.diameter = 48.

    def fit(self, marks, **options):
        return rank.fit(self.net, self.images, marks, self.masks, self.diameter, **options)

    def restore(self, ranker):
        buf = BytesIO()
        np.savez(buf, **ranker.state_dict())
        buf.seek(0)
        with np.load(buf, allow_pickle=False) as saved:
            return rank.from_state(self.net, saved, self.diameter)

    def test_sparse_contrast_only_preserves_detector_scores_and_indices(self):
        self.net = nn.Identity()
        self.assertIsNone(self.fit([]))
        self.assertIsNone(self.fit([self.neg]))
        with patch.object(rank.features, 'encode', side_effect=AssertionError('no descriptors')):
            for n in (1, 7):
                model = self.fit(self.pos[:n] + [self.neg])
                self.assertEqual(model.active, 'J')
                self.assertEqual(model.apply(self.images[1], []), [])
                result = model.apply(self.images[1], self.picks)
                self.assertEqual(self.restore(model).apply(self.images[1], self.picks), result)
                self.assertEqual(result[1]['combined'], self.picks[1]['score'])
                self.assertLess(result[0]['combined'], .1)
                for row, pick in zip(result, self.picks, strict=True):
                    self.assertLessEqual(row.pop('combined'), pick['score'])
                    self.assertEqual(row, pick)
                    self.assertNotIn('combined', pick)

    def test_review_only_transitions_and_roundtrip(self):
        for marks, expected in [(self.pos[:8], 'JP'), (self.pos + [self.neg], 'JPC')]:
            model = self.fit(marks)
            self.assertEqual(model.active, expected)
            result = model.apply(self.images[1], self.picks)
            self.assertEqual(result, self.restore(model).apply(self.images[1], self.picks))
            self.assertFalse(self.net.model[-1]._forward_pre_hooks)
            for row in result:
                self.assertTrue(0 < row['combined'] <= row['score'])

    def test_pretraining_rejections_only_match_independent_scores(self):
        prior = rank.make_calibration(self.net, self.images, self.pos, self.masks, self.diameter)
        self.assertEqual(prior['positives'].shape, (12, 896))
        self.assertEqual(prior['positives'].dtype, np.float16)
        self.assertEqual(prior['target_stats'].shape, (12, 7))
        self.assertEqual(prior['junk_stats'].shape, (24, 7))
        with patch.object(rank.features, 'encode', side_effect=AssertionError('reuse calibrated features')):
            self.assertEqual(self.fit([], calibration=prior).active, 'JP')
            self.assertEqual(self.fit(self.pos[:1], calibration=prior).active, 'JP')
        model = self.fit([self.neg], calibration=prior)
        self.assertEqual(model.active, 'JPC')
        image = self.images[1]
        a = np.asarray([(p['x'], p['y']) for p in self.picks])
        f = rank._encode(self.net, image, a, self.diameter)
        p = td.typicality(f, model.bank).numpy()
        c = td.discrimination(f, model.bank, model.head).numpy()
        self.assertLess(c[0], 1.)
        expected = td.combine([x['score'] for x in self.picks], model.stats.score(image, a), p, c)
        result = model.apply(image, self.picks)
        np.testing.assert_allclose([r['combined'] for r in result], expected[-1], rtol=1.e-6)

    def test_mask_guard_includes_downsampled_positives(self):
        # Only the middle centre touches the mask. Force the descriptor
        # sample to omit it and check the mask still honours its guard.
        mask = np.zeros(self.images[0].shape, bool)
        mask[53:63, 26:36] = True
        original = mask.copy()
        with patch.object(rank, '_MAX_REVIEW', 1):
            model = rank.fit(self.net, self.images, self.pos[:3], {0: mask}, self.diameter)
        np.testing.assert_array_equal(original, mask)
        np.testing.assert_array_equal(model.stats.coef, 0.)

    def test_bad_calibration_and_checkpoints(self):
        prior = rank.make_calibration(self.net, self.images, self.pos, self.masks, self.diameter)
        for changes in [dict(extra=[]), dict(positives=np.ones((12, 895), np.float16)),
                        dict(target_stats=np.zeros((11, 7), 'f')), dict(junk_stats=np.full((2, 7), np.nan, 'f'))]:
            with self.assertRaises(ValueError):
                self.fit([], calibration={**prior, **changes})
        state = self.fit([self.neg], calibration=prior).state_dict()
        with self.assertRaises(ValueError):
            rank.from_state(self.net, state, self.diameter * 2)
        for changes in [dict(extra=np.zeros(1)), dict(contrast_w=np.zeros(42, 'f')),
                        dict(contrast_limits=np.zeros(2, 'f')), dict(prototype_centers=np.zeros((33, 896), 'f')),
                        dict(prototype_spread=np.zeros(896, 'f')), dict(prototype_mean=np.full(896, np.inf, 'f'))]:
            with self.assertRaises(ValueError):
                rank.from_state(self.net, {**state, **changes}, self.diameter)
        del state['prototype_mean']
        with self.assertRaises(ValueError):
            rank.from_state(self.net, state, self.diameter)


if __name__ == '__main__':
    unittest.main()
