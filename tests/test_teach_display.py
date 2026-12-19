# SPDX-License-Identifier: AGPL-3.0-only
"""Regression tests for physical display units and independent inference inputs."""
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from teach_display import Display, lowpass, standardize, render
from teach_session import ROOT, Source, TeachingRoom, TeachingSession


class DisplayTests(unittest.TestCase):
    def test_physical_half_amplitude_and_reflecting_boundaries(self):
        for n,period in [(97,12),(100,20)]:
            size = 2.65
            mode = np.cos(np.pi*period*(np.arange(n)+.5)/n)
            a = np.tile(mode,(23,1)).astype(np.float32)
            res = 2*n*size/period
            np.testing.assert_allclose(lowpass(a,size,res),a*.5,atol=2e-6)
            np.testing.assert_allclose(lowpass(a.T,size,res),a.T*.5,atol=2e-6)
            np.testing.assert_allclose(lowpass(a,size,res*2),a/16,atol=2e-6)
            np.testing.assert_array_equal(lowpass(a,size,0),a)
        edge = np.zeros((96,111),np.float32)
        edge[0,0] = 1
        a = lowpass(edge,5,32)
        self.assertAlmostEqual(float(a.sum()),1,places=5)
        self.assertLess(abs(a[-1,-1]),1e-6)
        for res in (float('inf'),float('nan'),-5,9.99,201):
            self.assertRaises(ValueError,lowpass,edge,5,res)

    def test_extreme_tones_and_constant_display(self):
        a = np.array([[-1e6,-9,-5,-3,0,3,5,9,1e6]],np.float32)
        for gain in (.4,1.,2.5):
            out = np.asarray(Image.open(BytesIO(render(a,gain))))
            self.assertTrue(0<out.min()<out.max()<255)
            self.assertTrue(np.all(np.diff(out.astype(int))>0))
            self.assertEqual(out[0,4],128)
        np.testing.assert_array_equal(standardize(np.full((16,31),7.,np.float32)),0)

    @unittest.skipUnless(shutil.which('node'), 'Optional JavaScript runtime unavailable')
    def test_browser_tone_curve_matches_reference_at_every_slider_position(self):
        html = (ROOT/'teach_review.html').read_text()
        curve = html[html.index('function contrastLUT('):html.index('function makeContrastRenderer(')]
        script = ('const clamp=(x,a,b)=>Math.max(a,Math.min(x,b));\n'+curve+
                  'console.log(JSON.stringify(Array.from({length:43},(_,i)=>[...contrastLUT((8+i)/20)])))')
        tables = json.loads(subprocess.check_output(['node','-e',script], timeout=10))
        tail = np.geomspace(1e-6,1e6,8192,dtype=np.float32)
        z = np.concatenate((-tail[::-1], [np.float32(0)], tail))[None,:]
        neutral = np.asarray(Image.open(BytesIO(render(z,1.))))
        for step,table in enumerate(tables,8):
            gain = step/20
            reference = np.asarray(Image.open(BytesIO(render(z,gain))))
            mapped = np.asarray(table)[neutral]
            # Only the browser rounds the neutral PNG before applying gain.
            self.assertLessEqual(int(np.max(np.abs(mapped-reference))), 0 if gain==1 else 2)
            self.assertTrue(np.all(np.diff(mapped)>=0))

    def test_prefetch_cannot_switch_active_sample(self):
        with TemporaryDirectory() as tmp:
            room = TeachingRoom(studies=False)
            plane = np.arange(64,dtype=np.float32).reshape(8,8)
            for name in ('first','second'):
                room.register(Source(name,name,2.,16.,{0:dict(training=True,width=8,height=8)},
                                     [],name,Path(tmp)/(name+'.json'),lambda i:plane,None,lambda i:None))
            path = '/api/teach/image'
            query = dict(sample=['first'],field=['0'],prefetch=['1'])
            with self.assertRaises(ValueError):
                room.read(path,query)
            room.get('first')
            self.assertEqual(room.read(path,query),room.read(path,dict(sample=['first'],field=['0'])))
            active = room.get('second')
            with self.assertRaises(ValueError):
                room.read(path,query)
            self.assertIs(room.current,active)

    def test_only_input_selection_changes_training(self):
        with TemporaryDirectory() as tmp:
            rng = np.random.default_rng(12)
            raw,clean = rng.normal(size=(2,2,90,96)).astype(np.float32)
            original = raw.copy(),clean.copy()
            fields = {i:dict(training=i==0,width=96,height=90) for i in range(2)}
            src = Source('test','Test',5.,18.,fields,[],'hash',Path(tmp)/'journal.json',
                         clean.__getitem__,None,lambda i:None,'denoised',raw.__getitem__)
            session = TeachingSession(src)
            state = session.edit(dict(op='add',kind='positive',field=0,x=41.,y=37.,
                                      version=session.version,sample=src.name))
            before = src.path.read_bytes()
            threads = torch.get_num_threads()
            self.addCleanup(torch.set_num_threads,threads)
            torch.set_num_threads(2)
            for engine in ['A','B']:
                request = dict(engine=engine,sample=src.name,field=1,version=session.version)
                with patch('teach_unet.START',3):
                    result = session.score(request)
                    self.assertEqual(result['input'],'denoised')
                    worker = session.engines[engine]
                    d = session.display
                    png = d.png(1,'raw',16,.9)
                    self.assertNotEqual(d.png(1,'raw',16,1.7),png)
                    self.assertNotEqual(d.png(1,'raw',0,.9),png)
                    self.assertNotEqual(d.png(1,'denoised',16,.9),png)
                    self.assertIs(worker,session.engines[engine])
                    replay = session.score(request)
                    self.assertEqual(replay['picks'],result['picks'])
                    self.assertTrue(replay['info']['cached'])
                    second = session.score(dict(request,input='raw'))
                    self.assertIsNot(worker,session.engines[engine])
                    self.assertFalse(second['info']['cached'])
                    self.assertNotEqual(second['picks'],result['picks'])
                    if engine=='B':
                        self.assertNotEqual(second['info']['model_id'],result['info']['model_id'])
                    np.testing.assert_array_equal(session.images[0],raw[0])
                    self.assertEqual(session.score(request)['picks'],result['picks'])
                    self.assertRaises(ValueError,session.score,dict(request,input='missing'))
            for a,b in zip(original,(raw,clean)):
                np.testing.assert_array_equal(a,b)
            self.assertEqual(session.state(),state)
            self.assertEqual(src.path.read_bytes(),before)


if __name__=='__main__':
    unittest.main()
