# SPDX-License-Identifier: AGPL-3.0-only
"""Sparse synthetic fields and CPU regression checks for the joint detector."""
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import species_joint as j
import teach_yolo as y


def _fields():
    labels = [np.array([[54, 80, 0], [178, 63, 1], [220, 185, 2], [80, 180, 3]]),
              np.empty((0, 3))]
    images = np.random.default_rng(471).normal(0, .1, (2, 256, 303)).astype('f')
    v, x = np.indices(images.shape[1:]) + .5
    for a, b, k in labels[0]:
        images[0] -= np.exp(-((x-a)**2+(v-b)**2) / (2*(j.DIAMETERS[k]/6)**2))
    masks = np.zeros_like(images, dtype=bool)
    masks[0, :128, :128] = True  # overlaps a positive
    masks[1, :60, :] = True
    negatives = [[], [(60 + 50*k, 30, k) for k in range(j.NC)]]
    return images, labels, masks, negatives


class JointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def test_balanced_rotation_and_mask_guards(self):
        images, labels, masks, negatives = _fields()
        labels[0] = np.concatenate((labels[0], np.tile(labels[0][:1], (12, 1))))
        d, scale = j._geometry(j.DIAMETERS)
        self.assertEqual(scale, 1)
        crops, kinds = j._crops(images, labels, masks, negatives, d, scale, 'cpu', 17)
        self.assertEqual(crops.regions[0, 0, 80, 54], 0)
        self.assertEqual(crops.regions[1, 0, 30, 60], 0)
        self.assertEqual(crops.regions[1, 0, 12, 12], -1)
        self.assertTrue(masks[0, 80, 54])  # caller-owned arrays stay untouched
        draws = j._selections(crops, kinds, 4, 17)
        schedule = crops.points[draws[..., 0], draws[..., 1], 2].long()
        np.testing.assert_array_equal(torch.bincount(schedule[:, :5].flatten()), [5]*4)
        np.testing.assert_array_equal(torch.bincount(schedule[:, -2:].flatten()-4), [2]*4)
        anchors, _ = y._anchors('cpu')
        _, xy, ids, valid, side, _, junk = crops.draw(anchors, selections=draws[0])
        self.assertTrue(junk[-3].any())
        self.assertTrue(valid.all(dim=1).logical_not().all())
        self.assertTrue((ids[-1, :4] >= j.NC).all())
        # Rigid rotation/reflection plus isotropic zoom must preserve distances.
        a, b = labels[0][:2, :2]
        old = np.linalg.norm(a-b)
        torch.testing.assert_close((xy[:5, 0]-xy[:5, 1]).norm(dim=1), old * side[:5] / y.BOX)

    def test_sparse_gradients_are_specific(self):
        # One known target, a class 2 rejection, a junk interior and unmarked ice.
        anchors = torch.tensor([[32., 32.], [112., 32.], [192., 32.], [272., 32.]]
                               + [[float(a), 160.] for a in range(20, 300, 8)])
        junk = torch.zeros(1, len(anchors), dtype=torch.bool)
        junk[0, 2] = True
        raw = torch.full((1, 68, 1, len(anchors)), -7., requires_grad=True)
        loss = j._loss([raw], anchors, torch.full((len(anchors),), 8.), anchors[:2][None],
                       torch.tensor([[1, j.NC+2]]), torch.ones_like(junk),
                       torch.tensor([y.BOX]), None, junk,
                       diameters=torch.tensor(j.DIAMETERS), classes=torch.arange(j.NC),
                       has_rejections=True, reject_weight=.5)
        loss.backward()
        grad = raw.grad[0, 64:, 0].T
        self.assertTrue((grad[0, [0, 2, 3]] > 0).all())
        self.assertLess(grad[0, 1], 0)
        self.assertGreater(grad[1, 2], 0)
        self.assertTrue((grad[1, [0, 1, 3]] < 0).all())
        self.assertTrue((grad[2] > 0).all())
        self.assertTrue((grad[3] < 0).all())  # prior raises vanishing occupied mass
        self.assertFalse(raw.grad[0, :64, 0, 1:].any())

    def test_species_box_sizes_and_late_labels(self):
        # Equal offsets in source pixels have different normalized distances.
        anchors = torch.tensor([[6., 0.], [206., 0.]])
        xy = torch.cat([torch.full((128, 2), 999.), torch.tensor([[0., 0.], [200., 0.]])])[None]
        kinds = torch.tensor([[-1]*128 + [0, 3]])
        d = torch.tensor(j.DIAMETERS)
        d2, ids, _, _ = j._assignment(anchors, xy, kinds, d[kinds]/72, torch.arange(4), False)
        torch.testing.assert_close(ids, torch.tensor([[128, 129]]))
        torch.testing.assert_close(d2, ((6*72)/d[[0, 3]]).square()[None])
        # On-center DFL gradients should favor larger offsets for a larger class.
        raw = torch.zeros(1, 68, 1, 2, requires_grad=True)
        loss = j._loss([raw], anchors-6*torch.tensor([1., 0.]), torch.full((2,), 8.), xy,
                       kinds, torch.ones(1, 2, dtype=torch.bool), torch.tensor([y.BOX]), None,
                       None, diameters=d, classes=torch.arange(4), has_rejections=False,
                       reject_weight=.25)
        loss.backward()
        torch.testing.assert_close(raw.grad[0, :16, 0].argmin(0), torch.tensor([6, 2]))

    def test_per_class_nms_tile_ownership_and_empty_results(self):
        class Detector(nn.Module):
            def __init__(self):
                super().__init__()
                self.param = nn.Parameter(torch.zeros(()))

            def forward(self, batch):
                # Two tiles on a 520px image own x < 260 and x >= 260.
                # Same-site species can coexist. The smaller species can
                # also keep both centers 20px apart. Padding is invalid.
                rows = batch.new_tensor([[60, 20, 90, 90, .9, .8, .0, .7],
                                         [80, 20, 90, 90, .5, .0, .0, .6],
                                         [260, 20, 90, 90, .1, .0, .0, .0],
                                         [100, 90, 90, 90, .9, .9, .9, .9]])
                return rows.T[None].expand(len(batch), -1, -1), None

        image = np.arange(45*520, dtype='f').reshape(45, 520)
        first, second, absent, smallest = j.predict(Detector(), image)
        np.testing.assert_allclose(first, [[60, 20, .9], [260, 20, .9], [460, 20, .1]])
        np.testing.assert_allclose(second, [[60, 20, .8], [260, 20, .8]])
        self.assertEqual(absent.shape, (0, 3))
        np.testing.assert_allclose(smallest[:, 0], [60, 260, 80, 280])
        rows = np.array([[0, 0, .8], [0, 9, .8], [6, 8, .8], [10, 0, .9]], dtype='f')
        expected = [[r['x'], r['y'], r['score']] for r in y._nms(rows, 10)]
        np.testing.assert_allclose(j._nms(rows, 10), expected)

    def test_reject_invalid_annotation(self):
        images, labels, masks, _ = _fields()
        for invalid in ((0, 1, -1), (30, 1, .5), (30, 1, 4), (303, 50, 0)):
            with self.assertRaises(ValueError):
                j.fit(images, labels, masks, negatives=[[invalid], []], steps=1, device='cpu')
        with self.assertRaises(ValueError):
            j.fit(images, labels, masks[:, :-1], steps=1, device='cpu')

    def test_anchor_and_nearby_peaks_have_threshold_independent_gaps(self):
        class Detector(nn.Module):
            def __init__(self):
                super().__init__()
                self.param = nn.Parameter(torch.zeros(()))

            def forward(self, batch):
                # Species 1 is deliberately untrained and has the highest raw
                # score. Species 0 and 2 have a 20 px rivalry radius.
                rows = batch.new_tensor([
                    [20, 20, 60, 60, .75, .99, .003, .005],
                    [100, 20, 60, 60, .75, .99, .125, .005],
                    [115, 20, 60, 60, .05, .99, .625, .005],
                    [180, 20, 60, 60, .625, .99, .05, .005],
                    [200, 20, 60, 60, .50, .99, .625, .005],
                    [250, 20, 60, 60, .50, .99, .06, .005],
                    [271, 20, 60, 60, .40, .99, .94, .005]])
                return rows.T[None].expand(len(batch), -1, -1), None

        image = np.arange(56*300, dtype='f').reshape(56, 300)
        net = Detector()
        active = {0, 2, 3}
        baseline = j.predict(net, image)
        preview = j.predict(net, image, gap_species=active)
        self.assertEqual(preview[1].shape, (0, 4))
        self.assertEqual(preview[3].shape, (0, 4))
        for k in active:
            np.testing.assert_array_equal(preview[k][:, :3], baseline[k])
        gaps = {(k, x): delta for k, rows in enumerate(preview) for x, _, _, delta in rows}
        self.assertAlmostEqual(gaps[0, 20], .745)  # runner below .01
        self.assertEqual(gaps[0, 100], .125)
        self.assertEqual(gaps[2, 115], -.125)
        self.assertEqual(gaps[0, 180], 0.)  # exactly 20 px apart
        self.assertEqual(gaps[2, 200], 0.)
        self.assertAlmostEqual(gaps[0, 250], .44)  # 21 px apart
        self.assertAlmostEqual(gaps[2, 271], .54)  # suppressed runner at the same anchor
        for cutoff in (.01, .5, .73, 1.):
            for k in active:
                selected = j.predict(net, image, min_score=cutoff, selected_species=k,
                                     gap_species=active)
                np.testing.assert_array_equal(selected, preview[k][preview[k][:, 2] >= cutoff])
        alone = j.predict(net, image, gap_species={2})[2]
        np.testing.assert_array_equal(alone[:, 3], alone[:, 2])
        for ids in ([], [1, 1], [False], [5], [1]):
            with self.assertRaisesRegex(ValueError, 'species'):
                j.predict(net, image, gap_species=ids, selected_species=0)

    def test_strongest_rival_across_overlapping_species(self):
        # Three nearby offsets. Independent NMS retains one per species.
        rows = np.array([[10, 10, .625, .0, .0, 0.],
                         [12, 12, 0., .75, .0, 0.],
                         [15, 15, 0., .0, .875, 0.],
                         [12, 19, 0., .0, .0, .125]], dtype=np.float32)
        peaks = j._gap_peaks(rows, [0, 1, 2, 3], j.DIAMETERS, .01, None)
        self.assertEqual([p[0, 3] for p in peaks], [-.25, -.125, .125, -.75])
        self.assertEqual(sum(p[0, 3] > 0 for p in peaks), 1)

    def test_two_class_coordinates_and_rejections(self):
        d, scale = j._geometry((14., 16.))
        self.assertEqual(scale, 5.)
        np.testing.assert_array_equal(d * scale, [70., 80.])
        labels = [[(12.5, 19.75, 0), (40.25, 34.5, 1)]]
        neg = [[(32., 30., 1), (14., 42., 0)]]
        image = np.arange(48 * 54, dtype='f').reshape(48, 54)
        crops, kinds = j._crops([image], labels, None, neg, d, scale, 'cpu', 14)
        np.testing.assert_array_equal(kinds[0], [0, 1, 3, 2])
        np.testing.assert_allclose(crops.points[0, :2, :2], np.array(labels[0])[:, :2]*5)
        draws = j._selections(crops, kinds, 2, 14, nc=2)
        selected = crops.points[draws[..., 0], draws[..., 1], 2].long()
        np.testing.assert_array_equal(torch.bincount(selected.flatten()), [6, 6, 2, 2])
        _, _, _, rejection = j._assignment(
            crops.points[0, 2:, :2], crops.points[..., :2], crops.points[..., 2].long(),
            torch.ones(1, 4), torch.arange(2), True)
        self.assertEqual(rejection.tolist(), [[[False, True], [True, False]]])

        class Detector(nn.Module):
            def __init__(self):
                super().__init__()
                self.param = nn.Parameter(torch.zeros(()))

            def forward(self, batch):
                return batch.new_tensor([[[62.5, 98.75, 70, 70, .91, .1],
                                          [201.25, 172.5, 80, 80, .1, .82]]]).transpose(1, 2), None

        dimer, tetramer = j.predict(Detector(), image, d, min_score=.5)
        np.testing.assert_allclose(dimer, [[12.5, 19.75, .91]])
        np.testing.assert_allclose(tetramer, [[40.25, 34.5, .82]])
        with self.assertRaises(ValueError):
            j.fit([image], labels, None, diameters=d, names=('dimer', 'dimer'), device='cpu')
        with self.assertRaises(ValueError):
            j.fit([image], labels, None, diameters=d, names=('dimer', 'tetramer'),
                  negatives=[[(30, 35, 2)]], device='cpu')

    @unittest.skipUnless(y.availability('cpu')[0], 'Requires local verified YOLO11n weights')
    def test_two_class_native_train_infer_correct_cpu(self):
        args = dict(names=('dimer', 'tetramer'), diameters=(14., 16.), device='cpu', steps=1)
        images = np.random.default_rng(73).normal(size=(1, 66, 74)).astype('f')
        labels = [[(19., 23., 0), (55., 45., 1)]]
        masks = np.zeros_like(images, dtype=bool)
        masks[:, :10, :] = True
        with TemporaryDirectory() as folder, patch.dict(os.environ, YOLO_CONFIG_DIR=folder):
            model = j.fit(images, labels, masks, **args)
            self.assertEqual(model.names, {0: 'dimer', 1: 'tetramer'})
            self.assertEqual([c[-1].out_channels for c in model.model[-1].cv3], [2]*3)
            before = y.state_id(model)
            updated = j.fit(images, labels, masks, initial=model, negatives=[[(41., 20., 1)]], **args)
            self.assertEqual(y.state_id(model), before)
            self.assertNotEqual(y.state_id(updated), before)
            result = j.predict(updated, images[0], (14., 16.), min_score=0)
            self.assertEqual(len(result), 2)
            for rows in result:
                self.assertGreater(len(rows), 0)
                self.assertTrue(np.isfinite(rows).all())
                self.assertTrue(((rows[:, :2] >= 0) & (rows[:, :2] < (74, 66))).all())
            with self.assertRaisesRegex(ValueError, 'class order'):
                j.fit(images, labels, masks, initial=updated, **dict(args, names=('tetramer', 'dimer')))

    @unittest.skipUnless(y.availability('cpu')[0], 'Requires local verified YOLO11n weights')
    def test_native_train_infer_correct_cpu(self):
        images, labels, masks, negatives = _fields()
        with TemporaryDirectory() as folder, patch.dict(os.environ, YOLO_CONFIG_DIR=folder):
            model = j.fit(images, labels, masks, steps=2, device='cpu')
            self.assertEqual(model.model[-1].nc, 4)
            self.assertEqual([c[-1].out_channels for c in model.model[-1].cv3], [4]*3)
            before = y.state_id(model)
            preds = j.predict(model, images[0], min_score=0)
            self.assertEqual(len(preds), 4)
            for rows in preds:
                self.assertEqual(rows.shape[1], 3)
                self.assertGreater(len(rows), 0)
                self.assertTrue(np.isfinite(rows).all())
            corrected = j.fit(images, labels, masks, initial=model, negatives=negatives,
                              steps=1, device='cpu')
            self.assertEqual(y.state_id(model), before)
            self.assertNotEqual(y.state_id(corrected), before)
            self.assertFalse(model.training or corrected.training)
            self.assertFalse(any(p.requires_grad for p in corrected.parameters()))


if __name__ == '__main__':
    unittest.main()
