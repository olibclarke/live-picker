# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise headless training without a detector download or a GPU."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import gpu_scheduler
import teach_pretrain as trainer
import teach_yolo as y


class TinyHead(nn.Module):
    """Keep the real crops, loss and optimizer, replacing only the detector."""
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(12)
            self.model = nn.ModuleList([nn.Identity()] * 11 + [nn.Conv2d(3, 65, 1)])

    def forward(self, tiles):
        return [self.model[-1](tiles[:, :, ::s, ::s]) for s in y.STRIDES]


class PretrainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def setUp(self):
        self.image = np.arange(128*176, dtype=np.float32).reshape(128,176)
        self.xy = [(27.5, 39.5)]
        self.mask = self.image > self.image.max() * .85
        self.field = self.image, self.xy, None
        model = patch.object(y, '_model', side_effect=lambda *args: TinyHead())
        self.model = model.start()
        self.addCleanup(model.stop)

    def test_chunks_budget_uses_detector_grid_and_registered_masks(self):
        fields = [(self.image, self.xy, self.mask)] * 5
        with patch.object(trainer, 'MAX_PIXELS', self.image.size * 2):
            blocks = list(trainer._chunks(fields, 72))
            self.assertEqual([len(train) for train, _, _ in blocks], [2,2,1])
            with self.assertRaisesRegex(ValueError, 'diameter'):
                list(trainer._chunks(fields, 36))
        with patch.object(trainer, 'MAX_FIELDS', 3):
            a,b = trainer._chunks(fields, 144)
            self.assertEqual([len(a[0]), len(b[0])], [3,2])
            self.assertEqual(a[0][0].shape, (64,88))
            self.assertEqual(a[1][0], [[13.75,19.75,1]])
            self.assertEqual(a[2][0].shape, (64,88))
            self.assertFalse(a[2][0][20,14])
            self.assertTrue(a[2][0][-2,-2])

    def test_every_positive_seeds_a_tile_even_with_junk(self):
        points = [(x + .5, 11.5) for x in range(10,140,10)]
        for mask in (None, self.mask):
            fields = [(self.image, points, mask), self.field]
            train, labels, junk = next(trainer._chunks(fields, 72))
            crops = y._Crops(train, labels, 'cpu', 1, junk=junk)
            rows = trainer._selections(crops, 2)
            if junk:
                rows = torch.cat((rows[:, :-3], rows[:, -2:]), dim=1)
            self.assertEqual(sorted(rows.reshape(-1,2).tolist()[:14]), crops.pos.tolist())

    def test_corrections_change_weights_without_replacing_normalization_statistics(self):
        net = TinyHead()
        norm = nn.BatchNorm2d(3)
        net.model[-1] = nn.Sequential(norm, net.model[-1])
        weights = net.model[-1][1].weight.detach().clone()
        train, labels, junk = next(trainer._chunks([self.field], 72))
        child, _ = y._train(train, labels, {}, torch.device('cpu'), None, 7, 8,
                            initial=net, light=True)
        self.assertFalse(child.training)
        self.assertEqual(norm.num_batches_tracked.item(), 0)
        self.assertFalse(torch.equal(weights, child.model[-1][1].weight))
        y._train(train, labels, {}, torch.device('cpu'), None, 7, 1, initial=net.requires_grad_())
        self.assertEqual(norm.num_batches_tracked.item(), 3)

    @patch.object(trainer, 'MAX_FIELDS', 2)
    @patch.object(y, 'STEPS', 4)
    def test_one_optimizer_across_chunks_reproducible_and_cooperative(self):
        updates = []
        def fields():
            for i in range(5):
                self.assertIsNone(gpu_scheduler.status()['active'])
                yield self.image, self.xy, self.mask if i == 0 else None

        def progress(*args):
            self.assertIsNone(gpu_scheduler.status()['active'])
            updates.append(args)

        def fit():
            return trainer.fit(fields(), 72, 'cpu', progress, total_fields=5, total_positives=5)

        with TemporaryDirectory() as tmp, patch.dict(os.environ, LIVE_PICKER_GPU_QUEUE=str(Path(tmp)/'queue')):
            with patch.object(torch.optim, 'AdamW', wraps=torch.optim.AdamW) as opt:
                net, info = fit()
                opt.assert_called_once()
                self.model.assert_called_once()
                self.assertEqual(updates, [(2,2,2), (4,4,3), (5,5,4)])
                self.assertEqual(info['junk_fields'], 1)
                self.assertEqual(info['steps'], 4)
                self.assertTrue(np.isfinite(info['loss']))
                self.assertFalse(net.training)
                self.assertFalse(any(p.requires_grad for p in net.parameters()))
                self.assertNotEqual(y.state_id(net), y.state_id(TinyHead()))
            again, other = fit()
            self.assertEqual(y.state_id(net), y.state_id(again))
            self.assertEqual(info, other)

    @patch.object(trainer, 'MAX_FIELDS', 1)
    @patch.object(y, 'STEPS', 6)
    def test_late_skips_keep_step_budget_and_validate_both_counts(self):
        skipped = [0,0]
        def fields():
            yield self.field
            yield self.field
            skipped[:] = [1,2]
        _, info = trainer.fit(fields(),72,'cpu',lambda *args: None,total_fields=3,total_positives=4,
                              skipped_counts=lambda: skipped)
        self.assertEqual((info['fields'],info['positives'],info['steps']),(2,2,6))
        for count in ((1,1),(0,0),(1,2)):
            with self.assertRaises(ValueError):
                trainer.fit([self.field],72,'cpu',lambda *args: None,total_fields=3,total_positives=4,
                            skipped_counts=lambda: count)

    @patch.object(trainer, 'STEPS_PER_SLOT', 2)
    def test_cancel_during_single_chunk(self):
        def stop(done, count, steps):
            self.assertEqual((done, count, steps), (0,0,2))
            raise InterruptedError
        with self.assertRaises(InterruptedError):
            trainer.fit([self.field], 72, 'cpu', stop, total_fields=1)

    @patch.object(y, 'STEPS', 1)
    def test_empty_malformed_or_changed_stream_cannot_return_weights(self):
        def fit(rows, **kwargs):
            return trainer.fit(rows, 72, 'cpu', lambda *args: None, **kwargs)
        for xy, mask in (([], None), ([(4, np.nan)], None), ([(176, 1)], None),
                         (self.xy, self.mask[:-1]), (self.xy, self.image)):
            with self.assertRaises(ValueError):
                fit([(self.image, xy, mask)], total_fields=1)
        for rows, count in (([],0), ([],1), ([self.field]*2,1)):
            with self.assertRaises(ValueError):
                fit(rows, total_fields=count)
        self.model.assert_not_called()
        with self.assertRaises(ValueError):
            fit([self.field], total_fields=1, total_positives=2)
        with patch.object(y, '_loss', side_effect=lambda raw, *args: raw[0].mean()*torch.nan):
            with self.assertRaisesRegex(ValueError, 'Nonfinite'):
                fit([self.field], total_fields=1)


if __name__ == '__main__':
    unittest.main()
