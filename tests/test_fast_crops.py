# SPDX-License-Identifier: AGPL-3.0-only
"""Compare the optional CUDA path to the same sampled PyTorch examples."""
import os
import unittest
from unittest.mock import patch

import numpy as np
import torch

import fast_crops
import filament_cnn as f
from filament_model import Frame
import teach_yolo as y


def particle_draws(device, enabled, n, *, uneven=False):
    rng = np.random.default_rng(731)
    train = {i: rng.normal(size=(133 + (i if uneven else 0), 241)).astype('f') for i in range(n)}
    marks = {i: [[.5,3.,1], [230.,130.,1], [64.,117.,0]] for i in train}
    mask = np.zeros((133,241), np.uint8)
    mask[5:60,10:35] = 129
    junk = np.zeros_like(train[n-1], dtype=bool)
    junk[100:115,110:176] = True
    with patch.dict(os.environ, LIVE_PICKER_FUSED_CROPS=str(enabled)):
        crops = y._Crops(train, marks, device, 746, {0:mask}, {n-1:junk}, brush_bits=True)
        anchors = y._anchors(device)[0]
        rows = [crops.draw(anchors) for _ in range(2)]
        return rows, crops.rng.get_state(), crops.junk_rng.get_state()


def filament_draws(device, enabled):
    rng = np.random.default_rng(102)
    frame = Frame(rng.normal(size=(71,99)).astype('f'),1,6.,np.ones((71,99),bool))
    labels = [dict(kind='keep',points=[[1.,1.],[42.,19.],[93.,58.]]),
              dict(kind='junk',points=[[96.,6.],[95.,20.]])]
    data = f.crops(frame,labels,3,device,71)
    gen = torch.Generator(device=device).manual_seed(723)
    with patch.dict(os.environ, LIVE_PICKER_FUSED_CROPS=str(enabled)):
        return [f.batch(data,i,gen) for i in range(3)], gen.get_state()


class FusedCropTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def test_cpu_opt_in_never_imports_triton_or_changes_draws(self):
        with patch.object(fast_crops, '_compile', side_effect=AssertionError):
            a = particle_draws('cpu', 0, 2)
            b = particle_draws('cpu', 1, 2)
            torch.testing.assert_close(a, b, atol=0, rtol=0)
            torch.testing.assert_close(filament_draws('cpu', 0), filament_draws('cpu', 1),
                                       atol=0, rtol=0)

    def test_missing_dependency_falls_back_once(self):
        from contextlib import nullcontext
        with (patch.object(fast_crops, '_compile', side_effect=ImportError) as missing,
              patch.object(fast_crops, '_kernels', None),
              patch.object(fast_crops, '_failed', set()),
              patch.dict(fast_crops._status),
              patch.object(torch.cuda, 'device', return_value=nullcontext())):
            with self.assertWarnsRegex(RuntimeWarning, 'Using PyTorch'):
                self.assertFalse(fast_crops._launch('particle', 'cuda', (1,)))
            self.assertFalse(fast_crops._launch('particle', 'cuda', (1,)))
            self.assertEqual(fast_crops.status()['particle'], 'ImportError')
            missing.assert_called_once()

    @unittest.skipUnless(torch.cuda.is_available() and fast_crops.enabled(),
                         'set LIVE_PICKER_FUSED_CROPS=1 on a CUDA test host')
    def test_cuda_particle_labels_masks_and_rng(self):
        for n, uneven in ((1, False), (3, False), (3, True)):
            expected, *states = particle_draws('cuda', 0, n, uneven=uneven)
            actual, *new_states = particle_draws('cuda', 1, n, uneven=uneven)
            self.assertEqual(fast_crops.status()['particle'], 'triton')
            torch.testing.assert_close(new_states, states, rtol=0, atol=0)
            for row, ref in zip(actual, expected, strict=True):
                self.assertTrue(row[0].is_contiguous(memory_format=torch.channels_last))
                torch.testing.assert_close(row[0], ref[0], rtol=0, atol=1.e-4)
                # Exact anchor coordinates, validity, classes, brush bits and junk.
                torch.testing.assert_close(row[1:], ref[1:], rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available() and fast_crops.enabled(),
                         'set LIVE_PICKER_FUSED_CROPS=1 on a CUDA test host')
    def test_cuda_filament_image_labels_and_axes(self):
        expected, state = filament_draws('cuda', 0)
        actual, new_state = filament_draws('cuda', 1)
        self.assertEqual(fast_crops.status()['filament'], 'triton')
        self.assertTrue(torch.equal(state, new_state))
        torch.testing.assert_close(actual, expected, rtol=0, atol=3.e-5)
