# SPDX-License-Identifier: AGPL-3.0-only
"""Regression tests for joint live edits, brush supervision and frozen inference."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np
import torch

import species_joint as joint
import teach_joint as live
import teach_yolo as y
import yolo_production as production


SPECIES = [dict(name='dimer', diameter_A=70.), dict(name='tetramer', diameter_A=80.)]


class LiveJointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def setUp(self):
        planes = np.random.default_rng(17).normal(size=(3, 54, 64)).astype('f')
        self.images = dict(zip((4, 7, 12), planes))
        self.labels = [dict(field=4, x=16.5, y=15.5, kind='positive'),
                       dict(field=4, x=44.5, y=26.5, kind='positive', species=1)]
        self.neg = dict(field=7, x=31., y=12., kind='negative', species=1)
        self.junk = {i: a > .2 for i, a in self.images.items()}
        self.engine = live.JointEngine('cpu', SPECIES, 5.)

    def test_one_scoring_pass_cache_and_edits(self):
        rows = [np.array([[8, 9, .76, .76]]), np.array([[21, 19, .87, .23]])]
        models = [torch.nn.Linear(2, 2) for _ in range(6)]
        with patch.object(joint, 'fit', side_effect=models) as fit, \
             patch.object(joint, 'predict', return_value=rows) as predict:
            def score(points, field=12):
                return self.engine.score(self.images, points, field, 14., masks=self.junk)

            picks, info = score(self.labels[:1])
            self.assertEqual(picks, [dict(x=8., y=9., score=.76, species=0, score_gap=.76)])
            self.assertEqual(predict.call_args.kwargs['gap_species'], {0})
            self.assertEqual(predict.call_count, 1)
            # A first positive in another species triggers a full detector fit.
            picks, info = score(self.labels)
            self.assertEqual([p['species'] for p in picks], [1, 0])
            self.assertEqual(info['recipe'], joint.RECIPE)
            self.assertEqual(info['steps'], y.STEPS)
            self.assertIsNone(fit.call_args.kwargs['initial'])
            self.assertEqual(fit.call_args.kwargs['diameters'], (14., 16.))
            self.assertEqual(fit.call_args.args[1], [[(16.5, 15.5, 0), (44.5, 26.5, 1)]])
            self.assertEqual(len(fit.call_args.args[2]), 1)
            self.assertIs(fit.call_args.args[2][0], self.junk[4])
            self.assertEqual(info['fields'], 1)
            self.assertFalse(info['ranking_available'])
            self.assertIs(self.engine.get_model(info['model_id']), models[1])
            # Moving between test and train never contributes new supervision.
            self.junk[12][:] = False
            _, same = score(self.labels, 7)
            self.assertEqual(same['new_steps'], 0)
            self.assertEqual(same['model_id'], info['model_id'])
            self.assertEqual(fit.call_count, 2)
            _, correction = score(self.labels + [self.neg])
            self.assertIs(fit.call_args.kwargs['initial'], models[1])
            self.assertEqual(fit.call_args.kwargs['negatives'], [[], [(31., 12., 1)]])
            self.assertEqual(correction['new_steps'], 8)
            self.assertEqual(correction['species_stats'][1]['negatives'], 1)
            self.assertEqual(correction['fields'], 2)
            _, restored = score(self.labels)
            self.assertEqual(info['model_id'], restored['model_id'])
            self.assertTrue(restored['cache_hit'])
            self.assertEqual(fit.call_count, 3)
            # Changed training masks and repositioned labels invalidate fits.
            self.junk[4][:] = False
            score(self.labels)
            self.assertIsNone(fit.call_args.kwargs['initial'])
            score([dict(self.labels[0], x=17.), self.labels[1]])
            self.assertIsNone(fit.call_args.kwargs['initial'])
            self.assertIsNone(self.engine.get_model(y.state_id(models[0])))

    def test_progress_scores_only_the_visible_image_with_the_same_species_and_gaps(self):
        ready, updates = Event(), []
        ready.set()
        def train(*args, preview, steps, **kwargs):
            net = torch.nn.Linear(2, 2)
            preview(net, steps//2)
            self.assertTrue(net.training)
            self.assertFalse(self.engine._models)
            return net.eval()
        rows = [np.array([[8, 9, .76, .62]]), np.array([[21, 19, .87, .23]])]
        with patch.dict(os.environ, LIVE_PICKER_TWO_STAGE='1'), \
             patch.object(joint, 'fit', side_effect=train), \
             patch.object(joint, 'predict', return_value=rows) as predict:
            picks, info = self.engine.score(self.images, self.labels, 12, 14., progress=(ready, updates.append))
        self.assertEqual(predict.call_count, 2)
        for call in predict.call_args_list:
            self.assertIs(call.args[1], self.images[12])
            self.assertEqual(call.kwargs['gap_species'], {0, 1})
        (draft, meta), = updates
        self.assertEqual(draft, picks)
        self.assertEqual([p['score_gap'] for p in draft], [.23, .62])
        self.assertIsNone(self.engine.get_model(meta['model_id']))
        self.assertIsNotNone(self.engine.get_model(info['model_id']))

    def test_brush_bits_share_the_tile_transform_and_protect_centres(self):
        strokes = [dict(field=4, points=[[2., 15.5], [56., 15.5]], radius=3., species=k)
                   for k in (0, 1)]
        marks = self.labels + [self.neg]
        rev = live._revision(self.images, marks, strokes, self.junk, 2)
        images, pos, neg, _, paint, _ = live._examples(
            rev, self.images, self.junk, strokes, self.engine.diameters)
        self.assertEqual(paint[0][15, 16], 2)  # species 0 protected
        self.assertEqual(paint[0][15, 28], 3)  # both species rejected
        self.assertEqual(paint[0][21, 28], 0)
        masks = [np.ones_like(a, dtype=bool) for a in images]
        d, scale = joint._geometry(self.engine.diameters)
        crops, kinds = joint._crops(images, pos, masks, neg, d, scale, 'cpu', 9, brushes=paint)
        # Both manual bits survive 5x resampling and override weak junk.
        self.assertEqual(crops.regions[0, 0, 77, 82], 2)
        self.assertEqual(crops.regions[0, 0, 77, 142], 3)
        self.assertEqual(crops.regions[0, 0, 10, 10], -1)
        order = joint._selections(crops, kinds, 1, 9, nc=2)
        anchors, _ = y._anchors('cpu')
        _, _, ids, valid, _, bits, weak = crops.draw(anchors, selections=order[0])
        self.assertTrue((bits[-2] == 3).any())
        self.assertTrue((weak[-3] & valid[-3]).any())
        self.assertFalse((bits.bool() & weak).any())
        self.assertEqual(ids[-1, 0], 3)  # class 1 explicit rejection retained

    def test_sparse_update_focus_after_bulk_import(self):
        old = [dict(self.labels[k % 2], x=float(k % 60), y=float(k // 60)) for k in range(380)]
        old.append(dict(self.neg, field=4))
        new = old + [dict(self.neg, field=4, x=1.), dict(self.labels[1], x=20.)]
        rows = [np.empty((0, 4))] * 2
        with patch.object(joint, 'fit', return_value=torch.nn.Linear(2, 2)) as fit, \
             patch.object(joint, 'predict', return_value=rows):
            self.engine.score(self.images, old, 12, 14.)
            _, info = self.engine.score(self.images, new, 12, 14.)
            self.assertEqual(info['new_steps'], 8)
            recent = fit.call_args.kwargs['recent']
            self.assertEqual(recent, {(0, 380), (0, 382)})
            images, pos, _ = fit.call_args.args
            neg = fit.call_args.kwargs['negatives']
        d, scale = joint._geometry(self.engine.diameters)
        crops, kinds = joint._crops(images, pos, None, neg, d, scale, 'cpu', 9)
        draws = joint._selections(crops, kinds, 8, 9, nc=2, recent=recent)
        self.assertTrue((draws[..., 1] == 380).any())
        self.assertTrue((draws[..., 1] == 382).any())
        self.assertTrue((draws[..., 1] < 380).any())

    def test_brush_loss_is_species_specific_including_eighth_bit(self):
        anchors = torch.tensor([[16., 16.], [128., 128.], [160., 160.], [192., 192.]])
        raw = torch.full((1, 72, 1, 4), -12., requires_grad=True)
        loss = joint._loss([raw], anchors, torch.full((4,), 8.), anchors[:1][None],
                           torch.tensor([[-1]]), torch.ones((1, 4), dtype=torch.bool),
                           torch.tensor([y.BOX]), torch.tensor([[0, 128, 129, 0]]), None,
                           diameters=torch.full((8,), 72.), classes=torch.arange(8),
                           has_rejections=False, reject_weight=.5)
        loss.backward()
        grad = raw.grad[0, 64:, 0].T
        self.assertEqual((grad[1] > 0).nonzero().flatten().tolist(), [7])
        self.assertEqual((grad[2] > 0).nonzero().flatten().tolist(), [0, 7])
        self.assertTrue((grad[3] < 0).all())

    def test_invalid_species_and_missing_positives(self):
        for invalid in (-1, 2, .5, True):
            with self.assertRaisesRegex(ValueError, 'species'):
                self.engine.score(self.images, [dict(self.labels[0], species=invalid)], 4, 14.)
            with self.assertRaisesRegex(ValueError, 'species'):
                joint.predict(None, self.images[4], (14., 16.), selected_species=invalid)
        with self.assertRaisesRegex(ValueError, 'centre'):
            self.engine.score(self.images, [self.neg], 4, 14.)
        with self.assertRaisesRegex(ValueError, 'mask'):
            self.engine.score(self.images, self.labels, 4, 14., masks={4: self.junk[4][1:]})

    def test_exclusive_export_rejects_ambiguous_and_low_margin_predictions(self):
        for value in (True, -1, 1.1, float('nan'), float('inf'), '0.1'):
            with self.assertRaisesRegex(ValueError, 'gap'):
                production.validate_score_gap(value)
        with self.assertRaisesRegex(ValueError, 'multispecies'):
            production.validate_score_gap(0, joint=False)
        self.assertIsNone(production.validate_score_gap(None, joint=False))
        self.assertEqual(production.validate_score_gap(1), 1.)

        # The middle species has no labels. Its raw scores must never compete.
        class Detector(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.param = torch.nn.Parameter(torch.zeros(()))

            def forward(self, batch):
                rows = batch.new_tensor([[25., 120., 50., 50., .75, .99, .75],
                                         [90., 75., 50., 50., .75, .99, 1e-8],
                                         [175., 60., 50., 50., .75, .99, .125],
                                         [187., 60., 50., 50., .05, .99, .625],
                                         [245., 120., 50., 50., .5, .99, .75]])
                return rows.T[None].expand(len(batch), -1, -1), None

        net = Detector()
        meta = dict(version=1, identity='demo', labels_sha256='labels', model_id=y.state_id(net),
                    recipe=joint.RECIPE, input='raw', diameter=70., diameter_px=14., psize_A=5.,
                    positives=2, negatives=0, strokes=0, fields=1, species_id=0,
                    species_counts=[1, 0, 1],
                    species=[SPECIES[0], dict(name='Other', diameter_A=75.), SPECIES[1]])
        with TemporaryDirectory() as folder, patch.object(joint, 'make_empty', return_value=net):
            np.savez(Path(folder)/'model.npz', metadata=production._metadata(meta),
                     **production._arrays(net))
            for gap, count in ((None, 4), (0., 2), (.125, 2), (.126, 1), (.5, 1), (1., 0)):
                replay = production.load(folder, meta, 'cpu', min_score_gap=gap)
                self.assertFalse(replay.score_gap_power)
                exported = replay(self.images[12], .01)
                self.assertEqual(len(exported), count, msg=f'gap={gap}')
                if gap is not None and count:
                    self.assertEqual(exported[0], dict(x=17.5, y=14.5, score=.75))
                # Competitor below the export threshold must still contribute.
                self.assertEqual(len(replay(self.images[12], .72)), 3 if gap is None else count)

            signed = production.load(folder, meta, 'cpu', score_gap_power=True)
            self.assertTrue(signed.score_gap_power)
            self.assertFalse(signed.combined)
            rows = signed(self.images[12], .01)
            # Same-anchor tie, a tiny runner-up below the preview floor, a
            # spatially shifted rival, then a clear winner for another species.
            self.assertEqual([p['score_gap'] for p in rows],
                             [0., .75 - float(np.float32(1e-8)), .125, -.25])
            self.assertEqual(signed(self.images[12], .72), rows[:3])
            self.assertEqual(signed(self.images[12], 1.), [])
            independent = production.load(folder, meta, 'cpu')
            self.assertEqual([{k:v for k,v in p.items() if k!='score_gap'} for p in rows],
                             independent(self.images[12], .01))
            for gap in (0., .1):
                with self.assertRaisesRegex(ValueError, 'minimum score gap'):
                    production.load(folder, meta, 'cpu', min_score_gap=gap, score_gap_power=True)

    def test_signed_power_only_for_multiple_trained_species(self):
        preview = dict(species=SPECIES, species_counts=[2, 3])
        self.assertTrue(production.validate_score_gap_power(True, preview))
        self.assertFalse(production.validate_score_gap_power(False, None))
        self.assertFalse(production.validate_score_gap_power(False, preview, .1))
        for invalid in (1, 0, 'true', None, np.bool_(True)):
            with self.assertRaisesRegex(ValueError, 'score gap'):
                production.validate_score_gap_power(invalid, preview)
        for model in (None, {}, dict(species_counts=[1, 1]),
                      *(dict(preview, species_counts=c) for c in ([0, 2], [1, 1, 0], [1, True],
                                                                  [-1, 2], [1.5, 1], None))):
            with self.assertRaisesRegex(ValueError, 'two trained species'):
                production.validate_score_gap_power(True, model)

    @unittest.skipUnless(y.availability('cpu')[0], 'Requires local verified YOLO11n weights')
    def test_real_joint_update_then_checkpoint_and_selected_species_parity(self):
        brush = dict(field=7, points=[[8., 8.], [50., 44.]], radius=5., species=1)
        with TemporaryDirectory() as folder, patch.dict(os.environ, YOLO_CONFIG_DIR=folder), \
             patch.object(y, 'STEPS', 1):
            _, before = self.engine.score(self.images, self.labels, 12, 14.)
            picks, after = self.engine.score(self.images, self.labels + [self.neg], 12, 14.,
                                             strokes=[brush])
            self.assertTrue(after['warm_start'])
            self.assertNotEqual(before['model_id'], after['model_id'])
            self.assertEqual(after['strokes'], 1)
            self.assertEqual(y.state_id(self.engine.get_model(before['model_id'])), before['model_id'])
            model = self.engine.get_model(after['model_id'])
            with patch.object(y, '_model', side_effect=AssertionError('read .pt file')):
                net = joint.make_empty('cpu', self.engine.names)
            net.load_state_dict(model.state_dict(), strict=True)
            self.assertEqual(y.state_id(net), after['model_id'])
            self.assertTrue(picks)
            for k in range(2):
                expected = np.array([[p['x'], p['y'], p['score']] for p in picks
                                     if p['species'] == k]).reshape(-1, 3)
                result = joint.predict(net, self.images[12], self.engine.diameters, selected_species=k)
                np.testing.assert_allclose(result, expected, rtol=1e-6)


if __name__ == '__main__':
    unittest.main()
