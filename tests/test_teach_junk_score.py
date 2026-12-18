# SPDX-License-Identifier: AGPL-3.0-only
"""Synthetic checks for adaptive junk penalties, without labels from test fields."""
from io import BytesIO
import unittest

import numpy as np
import torch

from teach_junk_score import fit_junk, from_state


class JunkScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous = torch.get_num_threads()
        torch.set_num_threads(min(2, cls.previous))
        cls.rng = np.random.default_rng(3701)
        cls.pos = cls.rng.uniform([24,24], [472,220], (32,2))
        cls.neg = cls.pos + [0,256]
        cls.train, cls.test = [cls.rng.normal(size=(512,512)).astype('f') for _ in range(2)]
        for image in (cls.train, cls.test):
            image[256:] *= 3.
        cls.diameter = 38.
        cls.model = cls.train_model('cpu')

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous)

    @classmethod
    def train_model(cls, device):
        return fit_junk({'review':cls.train}, {'review':cls.pos}, {'review':cls.neg},
                        cls.diameter, torch.device(device))

    def test_unseen_contrast_and_order(self):
        xy = np.concatenate((self.pos,self.neg))[::-1]
        truth = np.where(xy[:,1]>256, .05, 1.)
        pred = self.model.score(self.test,xy)
        self.assertEqual(pred.dtype, np.float32)
        np.testing.assert_allclose(pred, truth, atol=1.e-6)
        np.testing.assert_allclose(self.model.score(self.test+20.,xy), pred, atol=1.e-6)

    def test_mask_classifier_without_extreme_contrast(self):
        # These synthetic labels distinguish bright core vs normal surround.
        # The two regions have the same texture, so SD alone cannot separate them.
        a,b = [np.random.default_rng(k).normal(size=(512,512)).astype('f') for k in (12,13)]
        y,x = np.mgrid[0:512,0:512]+.5
        grid = np.arange(32,512,64,dtype=float)
        pos = np.array([(u,v) for u in grid for v in grid[:4]])
        neg = pos+[0,256]
        for u,v in neg:
            mask = np.hypot(x-u,y-v)<18.
            a[mask] += 3.
            b[mask] += 3.
        alone = fit_junk({1:a}, {1:pos}, {}, 36, 'cpu')
        full = fit_junk({1:a}, {1:pos}, {1:neg}, 36, 'cpu')
        self.assertEqual(full.state_dict()['limits'][-1],1.)
        self.assertGreater(np.mean(alone.score(b,neg)),.99)
        self.assertLess(np.mean(full.score(b,neg)),.6)
        self.assertEqual(np.min(full.score(b,pos)),1.)

    def test_empty_border_and_batches(self):
        self.assertEqual(self.model.score(self.test,[]).shape,(0,))
        xy = [[0.,0.],[511.9,511.9]]*131
        out = self.model.score(self.test,xy)
        np.testing.assert_allclose(out, [1.,.05]*131, atol=1.e-6)
        np.testing.assert_array_equal(self.model.score(np.full_like(self.test,3.),xy[::2]),
                                      np.ones(len(xy[::2])))
        self.assertEqual(self.model.score(np.ones((1,1)),[[0,0]]).shape,(1,))

    def test_calibration_and_portability(self):
        data = BytesIO()
        np.savez(data, **self.model.state_dict())
        data.seek(0)
        with np.load(data,allow_pickle=False) as state:
            other = from_state(state,'cpu')
        # Exercise the continuous transition as well as the two plateaus.
        a = self.test[:256]*1.4
        s = other.score(a,self.pos)
        self.assertTrue(np.any((s>.05)&(s<1.)))
        np.testing.assert_array_equal(s,self.model.score(a,self.pos))
        k = 3.7
        scaled = fit_junk({'a':k*self.train},{'a':self.pos},{'a':self.neg},self.diameter,'cpu')
        np.testing.assert_allclose(scaled.score(k*a,self.pos), s, atol=1.e-5)

    def test_bad_state_and_input(self):
        for key, v in (('header', [0., 11.]),('limits',[0.,1.,1.,1.]),('scale',np.zeros(7)),
                       ('coef',np.full(8,np.nan))):
            state = self.model.state_dict()
            state[key] = v
            with self.assertRaises(ValueError):
                from_state(state,'cpu')
        with self.assertRaises(ValueError):
            fit_junk({1:self.train}, {}, {1:self.neg}, 38., 'cpu')
        for xy in ([[1.,np.nan]],[[-1.,40.]],[[0.,512.]],[[0.,1.,2.]]):
            with self.assertRaises(ValueError):
                self.model.score(self.test,xy)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA not available')
    def test_cuda(self):
        model = self.train_model('cuda')
        self.assertEqual(model.sampler.device.type,'cuda')
        for xy in (self.pos,self.neg):
            np.testing.assert_allclose(model.score(self.test,xy),
                                       self.model.score(self.test,xy), atol=2.e-5)


if __name__ == '__main__':
    unittest.main()
