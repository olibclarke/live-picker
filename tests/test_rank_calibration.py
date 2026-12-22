# SPDX-License-Identifier: AGPL-3.0-only
"""Offline pretraining calibration and sample-isolation checks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import rank_calibration as rc
import teach_ranking
import test_pretrain_setup


def descriptors(n, m=0):
    return dict(positives=np.zeros((n,896),np.float16),
                target_stats=np.zeros((n,7),np.float32), junk_stats=np.zeros((m,7),np.float32))


class RankCalibrationTests(unittest.TestCase):
    def test_only_pretraining_pixels_reach_calibration_and_only_once(self):
        case = test_pretrain_setup.SetupTests()
        self.addCleanup(case.doCleanups)
        case.setUp()
        for key, value in case.refs.items():
            case.refs[key] = np.repeat(value,2,axis=0)
        case.refs['uid'] = np.arange(14,dtype=np.uint64)
        case.refs['location/center_x_frac'] = np.tile([.25,.75],7)
        expected = []

        def train(fields, diameter, device, progress, **kw):
            expected.extend(image for image, xy, mask in fields)
            self.assertEqual(len(expected),4)
            progress(4,8,160)
            return torch.nn.Linear(1,1).eval(), dict(steps=160,fields=4,positives=8)

        def encode(net, images, marks, masks, diameter):
            self.assertFalse(net.training)
            self.assertEqual((len(images),len(marks),masks,diameter),(4,8,{},70.))
            self.assertTrue(all(m['kind']=='positive' for m in marks))
            # The first three reads are reserved images, staged before fitting.
            self.assertEqual(sorted(c.args[1]['idx'] for c in case.read.call_args_list[3:]),[0,4,5,6])
            for i, image in enumerate(expected):
                np.testing.assert_array_equal(images[i],image)
                idx = case.read.call_args_list[i+3].args[1]['idx']
                np.testing.assert_array_equal(image,np.random.default_rng(idx).standard_normal((160,192),dtype=np.float32))
            return original(net,images,marks,masks,diameter)

        case.fit.side_effect = train
        original = teach_ranking.make_calibration
        with patch.object(teach_ranking,'_encode',side_effect=lambda net,image,xy,d:
                          descriptors(len(xy))['positives']), \
                patch.object(teach_ranking,'make_calibration',side_effect=encode) as make:
            probe = case.hub.handle(dict(case.request,action='probe'))
            case.hub.handle(dict(case.request,action='prepare',plan_id=probe['plan_id']))
            result = case.finish()
            self.assertIsNone(result['error'])
            make.assert_called_once()
        self.assertEqual(sorted(c.args[1]['idx'] for c in case.read.call_args_list),list(range(7)))
        sample = case.hub.sample
        bank = rc.load(sample.real,sample.pretraining['model_id'],'raw',70.)
        self.assertEqual(bank['positives'].shape,(8,896))
        self.assertTrue((bank['target_stats'][:,0]>0).all())
        self.assertEqual(list((case.root/'.models').rglob(rc._FILE)),[])
        self.assertEqual(case.room.get('minor').marks,[])

    def test_binding_and_integrity(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        folder = root/'sample'
        folder.mkdir()
        meta = dict(assignment='a'*64,model_id='b'*64,input_kind='denoised',diameter_px=58.)
        def read(model='b'*64, kind='denoised', diameter=58.):
            return rc.load(folder,model,kind,diameter)
        self.assertIsNone(read())
        arrays = descriptors(32,4)
        meta['ranking_sha256'] = rc.save(folder,meta,arrays)
        summary = folder/'pretrain.json'
        summary.write_text(json.dumps(meta))
        for key, expected in arrays.items():
            np.testing.assert_array_equal(read()[key],expected)
        self.assertIsNone(read(model='c'*64))
        self.assertIsNone(read(kind='raw'))
        self.assertIsNone(read(diameter=58.1))
        summary.write_text(json.dumps(dict(meta,assignment='f'*64)))
        self.assertIsNone(read())
        summary.write_text(json.dumps(meta))
        folder = folder.rename(root/'other')
        self.assertIsNone(read())
        folder = folder.rename(root/'sample')
        path = folder/rc._FILE
        self.assertEqual(path.stat().st_mode & 0o077,0)
        path.write_bytes(path.read_bytes()[:-10])
        self.assertIsNone(read())

    def test_memory_bound_sample_and_cooperative_scoring(self):
        image = np.zeros((10,10),np.float32)
        mask = np.ones_like(image,dtype=bool)
        points = [[i+.5,2.] for i in range(4)]
        subset = rc.Subset()
        size = image.nbytes + mask.nbytes + 16*len(points)
        with patch.object(rc,'_MAX_BYTES',2*size):
            for _ in range(10):
                subset.add(image,points,mask)
            self.assertEqual((len(subset.fields),subset.count,subset.size),(2,8,2*size))
        mask[:] = False
        self.assertTrue(subset.fields[0][2].all())
        calls = Mock(return_value=descriptors(4,6))
        with patch.object(rc,'_SLOT_FIELDS',1), patch.object(rc,'_MAX_JUNK',5), \
                patch('teach_ranking.make_calibration',calls), \
                patch.object(rc.gpu_scheduler,'slot',wraps=rc.gpu_scheduler.slot) as slot:
            result = subset.encode(None,10.,lambda:None)
            self.assertEqual((len(result['positives']),len(result['junk_stats'])),(8,5))
            self.assertEqual(slot.call_count,2)
            slot.assert_called_with('production',trim=True,device=torch.device('cpu'))
            with self.assertRaises(InterruptedError):
                subset.encode(None,10.,Mock(side_effect=[None,None,InterruptedError]))
            self.assertEqual(calls.call_count,3)
        self.assertIsNone(rc.Subset().encode(None,10.,lambda:None))


if __name__=='__main__':
    unittest.main()
