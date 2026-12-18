# SPDX-License-Identifier: AGPL-3.0-only
"""Geometry, real fine-tuning and safe replay checks for the filament detector."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from filament_model import Frame
import filament_yolo as yolo


class FilamentYOLOTests(unittest.TestCase):
    def setUp(self):
        old = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,old)
        torch.set_num_threads(2)
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        rng = np.random.default_rng(17)
        self.frame = Frame(rng.standard_normal((57,70),dtype=np.float32),1,6.,np.ones((57,70),bool))
        self.labels = [dict(kind='keep',points=[[4.,27.],[62.,26.]])]

    def test_even_and_odd_shapes_and_registration(self):
        net = yolo.create('cpu').eval()
        with torch.no_grad():
            for h,w in [(13,20),(28,16),(17,21),(16,13)]:
                x = torch.arange(h*w,dtype=torch.float32).view(1,1,h,w)
                torch.testing.assert_close(yolo._expand(x)[:,:,::2,::2],x,rtol=0,atol=0)
                self.assertEqual(net(x).shape,(1,3,h,w))

    def test_refit_changes_encoder_and_both_heads_and_replays(self):
        initial = yolo.create('cpu')
        fitted,info = yolo.train(self.frame,self.labels,steps=3,pretrained=False)
        self.assertEqual(info['steps'],3)
        for name in ('encoder.0.conv.weight','encoder.4.cv2.conv.weight','centre.weight','axis.weight'):
            self.assertFalse(torch.equal(initial.state_dict()[name],fitted.state_dict()[name]))
        raw = yolo.outputs(fitted,self.frame)
        path = self.folder/'fit.npz'
        yolo.save(path,fitted)
        with patch.dict(os.environ,LIVE_PICKER_FILAMENT_WEIGHTS=str(self.folder/'absent.npz')):
            self.assertFalse(yolo.availability()[0])
            np.testing.assert_array_equal(raw,yolo.outputs(yolo.restore(path),self.frame))
            with self.assertRaisesRegex(ValueError,'prepare-yolo'):
                yolo.train(self.frame,self.labels,steps=2)

    def test_tampered_encoder_and_wrong_source_rejected(self):
        path = self.folder/'wrong.npz'
        with patch.dict(os.environ,LIVE_PICKER_FILAMENT_WEIGHTS=str(path)):
            source = self.folder/'fake.pt'
            source.write_bytes(b'invalid')
            with patch('teach_yolo._setup',return_value=(None,None)):
                with self.assertRaisesRegex(ValueError,'checksum'):
                    yolo.prepare_weights(source)
            self.assertFalse(path.exists())
            yolo.save(path,yolo.create('cpu').encoder)
            with self.assertRaisesRegex(ValueError,'verification'):
                yolo.create('cpu',pretrained=True)

    def test_identity_includes_rejections_and_recipe(self):
        first = yolo.training_key('source',self.labels,12)
        rejects = [dict(kind='junk',points=[[10,4],[25,7]])]
        self.assertNotEqual(first,yolo.training_key('source',self.labels+rejects,12))
        with patch.object(yolo,'RECIPE','future'):
            self.assertNotEqual(first,yolo.training_key('source',self.labels,12))

    def test_verified_encoder_matches_original_and_updates(self):
        import teach_yolo
        source = Path('weights/yolo11n-seg.pt')
        if not source.is_file() or teach_yolo._requirements('cpu'):
            self.skipTest('optional official YOLO11n segmentation checkpoint not installed')
        with patch.dict(os.environ,LIVE_PICKER_FILAMENT_WEIGHTS=str(self.folder/'weights.npz')):
            yolo.prepare_weights(source)
            net = yolo.create('cpu',pretrained=True).eval()
            _,load = teach_yolo._setup('cpu')
            # Recheck the bytes for this reference path before deserialization.
            data = source.read_bytes()
            self.assertEqual(yolo.hashlib.sha256(data).hexdigest(),yolo.SOURCE_SHA)
            checked = self.folder/source.name
            checked.write_bytes(data)
            ref,_ = load(str(checked),device='cpu',fuse=False)
            with torch.no_grad():
                x = torch.linspace(.05,.95,3*81*79).view(1,3,81,79).contiguous(memory_format=torch.channels_last)
                for i,layer in enumerate(ref.model[:5]):
                    other = net.encoder[i](x)
                    x = layer(x)
                    torch.testing.assert_close(other,x,atol=1e-5,rtol=1e-5)
            fitted,info = yolo.train(self.frame,self.labels,steps=3)
            self.assertEqual(info['initial_encoder'],yolo.BACKBONE_SHA)
            self.assertFalse(torch.equal(net.encoder[0].conv.weight,fitted.encoder[0].conv.weight))
            self.assertTrue(torch.equal(net.encoder[0].bn.running_mean,fitted.encoder[0].bn.running_mean))
