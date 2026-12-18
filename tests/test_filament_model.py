# SPDX-License-Identifier: AGPL-3.0-only
"""Numerical and lifecycle regressions with small deterministic phantoms."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.ndimage import correlate
import torch

import filament_model as fm
from filament_fit import Fitter, evaluate
from filament_session import FilamentSession, reviewed


def example(seed=18):
    rng = np.random.default_rng(seed)
    y,x = np.mgrid[:96,:144]
    mid = lambda t: 38 + 13*np.sin(np.pi*(t-14)/115)
    noise = rng.normal(0.,.50,y.shape)
    image = noise-.72*np.exp(-.5*((y-mid(x))/1.35)**2)
    points = [[float(t), float(mid(t))] for t in np.linspace(14,129,32)]
    return image.astype('f'), dict(id='seed',points=points,kind='keep')


class TestLineDetector(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        image, self.line = example()
        self.frame = fm.Frame.prepare(image,7.)
        self.profile = fm.learn(self.frame,[self.line])

    def test_cross_section_and_reversing(self):
        self.assertLess(self.profile[16],-.1)
        self.assertAlmostEqual(float(self.profile.sum()),0.,places=5)
        backwards = dict(self.line,points=self.line['points'][::-1])
        np.testing.assert_allclose(fm.learn(self.frame,[backwards]),self.profile,atol=2.e-6)
        junk = dict(self.line,id='junk',points=[[12.,30.],[80.,30.]],kind='junk')
        self.assertFalse(np.allclose(fm.learn(self.frame,[self.line,junk]),self.profile))
        with self.assertRaises(ValueError):
            fm.learn(self.frame,[junk])

    def test_vectorized_detector_against_direct_correlation(self):
        # Compare the batched Torch convolution and parabolic peak location
        # to 16 independent double-precision CPU correlations.
        f = self.frame
        bank = fm.kernels(self.profile,f.width)
        expected = np.array([correlate(f.pixels.astype(float),k,mode='constant') for k in bank])
        expected /= fm.robust_sd(expected)
        ridge = fm.detect(f,self.profile)
        for y,x in np.argwhere(f.valid)[::29]:
            curve = expected[:,y,x]
            k = curve.argmax()
            a,b,c = curve[k-1],curve[k],curve[(k+1)%len(bank)]
            offset = .5*(c-a)/max(2*b-a-c,1.e-5)
            self.assertAlmostEqual(float(ridge.score[y,x]),b+.25*offset*(c-a),delta=3.e-5)
            if b-np.partition(curve,-2)[-2]>1.e-4:
                theta = np.pi*(k+offset)/len(bank)
                self.assertLess(abs(np.sin(ridge.angle[y,x]-theta)),.0001)

    def test_image_guided_clicks_and_blank_image(self):
        ends = np.array(self.line['points'])[[0,-1]]
        ridge = fm.detect(self.frame,self.profile)
        path = fm.follow(ridge,ends)
        np.testing.assert_array_equal(path[[0,-1]],ends)
        expected = 38+13*np.sin(np.pi*(path[:,0]-14)/115)
        self.assertLess(np.mean(abs(path[:,1]-expected)),2.)
        self.assertGreater(path[:,1].max()-38,9.)
        with self.assertRaises(ValueError):
            fm.follow(ridge,ends[[0,0]])
        blank = fm.Frame.prepare(np.zeros((80,100),'f'),7.)
        self.assertEqual(fm.trace(fm.detect(blank,self.profile),3.5),[])

    def test_crossing_is_not_a_duplicate(self):
        candidate = dict(id='one',points=[[10.,30.],[100.,30.]])
        crossing = dict(id='two',points=[[50.,10.],[50.,70.]])
        negative = dict(candidate,id='manual',kind='junk')
        self.assertEqual(reviewed([candidate,crossing],[negative],7.),[crossing])
        positive = dict(negative,kind='keep')
        self.assertEqual(reviewed([candidate,crossing],[positive],7.),[positive,crossing])

    def test_bend_follows_curved_signal_and_pins_three_points(self):
        # Two competing tracks share endpoints. The curved guide should
        # choose the arch and refine its shoulders onto the local image.
        y,x = np.mgrid[:105,:160]
        t = (x-20)/120
        arc = 25+4*t*(1-t)*57
        target = arc+3.25*np.sin(2*np.pi*t)
        tangent = np.arctan((4*57*(1-2*t)+6.5*np.pi*np.cos(2*np.pi*t))/120)
        curved = 3.8*np.exp(-.5*((y-target)/1.7)**2)
        straight = 4.*np.exp(-.5*((y-25)/1.7)**2)
        ridge=fm.Ridge(np.maximum(curved,straight),np.where(curved>straight,tangent,0.),2,7.)
        ends=np.array([[40.,50.],[280.,50.]])
        bend=np.array([160.,164.])
        p=fm.follow(ridge,ends,bend)
        np.testing.assert_array_equal(p[[0,-1]],ends)
        self.assertEqual(np.sum(np.all(p==bend,axis=1)),1)
        self.assertLess(fm.follow(ridge,ends)[:,1].max(),55.)
        u=(p[:,0]-40)/240
        guide=50+4*u*(1-u)*114
        expected=guide+6.5*np.sin(2*np.pi*u)
        self.assertLess(np.mean(np.abs(p[:,1]-expected)),np.mean(np.abs(guide-expected)))
        other=fm.follow(ridge,ends[::-1],bend)
        np.testing.assert_allclose(p,other[::-1],atol=.02)

    def test_smoothing_preserves_arc_and_bend_but_quiets_repeated_turns(self):
        # A broad 80-diameter arc with a noisy tail like the field 1 trace.
        x=np.linspace(0,800,161)
        y=65*(1-((x-400)/400)**2)
        y+=np.where(x>600,9*np.sin(2*np.pi*(x-600)/50),0)
        p=np.column_stack([x,y])
        path=fm.smooth_path(p,10.,80)
        self.assertTrue(np.any(np.all(path==p[80],axis=1)))
        np.testing.assert_array_equal(path[[0,-1]],p[[0,-1]])
        np.testing.assert_allclose(path[::-1],fm.smooth_path(p[::-1],10.,80),atol=1e-7)
        np.testing.assert_allclose(3*path,fm.smooth_path(3*p,30.,80),atol=1e-6)
        def tail_turns(pts):
            steps=np.diff(fm.resample(pts,5.),axis=0)
            return np.diff(np.unwrap(np.arctan2(steps[:,1],steps[:,0])))[-38:]
        self.assertLess(np.std(tail_turns(path)),.1*np.std(tail_turns(p)))
        self.assertLess(np.max(np.abs(tail_turns(path))),np.deg2rad(5))

    def test_short_sparse_and_nonuniform_traces(self):
        short=np.array([[4.,6.],[5.,8.]])
        np.testing.assert_array_equal(fm.smooth_path(short,7),short)
        x=np.array([0.,.01,2.,10.,11.,40.,94.])
        p=np.column_stack([x,2*x+10])
        smoothed=fm.smooth_path(p,9.,3)
        np.testing.assert_allclose(smoothed[:,1],2*smoothed[:,0]+10,atol=1.e-7)
        with self.assertRaises(ValueError):
            fm.smooth_path(np.vstack((p,p[-1])),7)


class TestFilamentReview(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        folder = self.folder = Path(d.name)
        fields = []
        for i in range(2):
            image, trace = example(18+i)
            np.save(folder/f'{i}.npy',image)
            fields.append(dict(shape=list(image.shape),row=i,uid=str(2**63+i),psize=1.,
                               sha256=hashlib.sha256(image.tobytes()).hexdigest(),refs=[trace]))
        config = self.config = dict(title='Test',diameter=7.,spacing=3.5,fields=fields,initial=[trace])
        (folder/'filaments.json').write_text(json.dumps(config))
        self.s = FilamentSession(folder)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(self.pool.shutdown)
        self.addCleanup(self.worker.shutdown)

    def send(self,action,**kw):
        event = dict(version=self.s.version,action=action,**kw)
        return self.pool.submit(self.s.edit,event,self.worker,self.pool).result()

    def wait(self):
        self.worker.submit(lambda:None).result()
        return self.pool.submit(self.s.state).result()

    def test_reference_blind_and_persistent(self):
        baseline = self.s.state()
        c = json.loads(json.dumps(self.config))
        c['fields'][1]['refs'] = []
        other = Fitter(self.folder,c).fit(c['initial'],force=True)
        self.assertEqual(other['predictions'],self.s.model['predictions'])
        self.assertEqual(evaluate(other['predictions'],c,.65)[0]['ref_traces'],0)
        edited = self.send('label',field=1,kind='keep',points=[[2.,7.],[123.,7.]])
        self.assertEqual(edited['summary'],baseline['summary'])
        self.assertFalse(edited['pending'])
        with self.assertRaises(ValueError):
            self.send('refit')
        self.assertEqual(FilamentSession(self.folder).state(),edited)
        self.assertEqual(self.send('undo')['fields'],baseline['fields'])
        self.assertEqual(self.send('redo')['fields'],edited['fields'])
        self.assertGreater(len(self.s.export()['fields'][1]['segments']),1)

    def test_preview_refit_reset_and_undo(self):
        s = self.s
        version = s.version
        endpoints = [[14.,38.],[129.,38.]]
        path = s.preview(dict(version=version,field=0,points=endpoints))
        self.assertEqual(s.version,version)
        key = s.model['key']
        state = self.send('label',field=0,kind='keep',**path)
        self.assertTrue(state['pending'])
        self.assertEqual(s.model['key'],key)
        self.assertTrue(self.send('refit')['busy'])
        new = self.wait()
        self.assertFalse(new['pending'])
        self.assertEqual(new['round'],2)
        self.assertNotEqual(s.model['key'],key)
        self.assertTrue(self.send('remove',field=0,id='seed')['pending'])
        self.send('undo')
        self.send('clear_training')
        reset = self.wait()
        self.assertEqual(reset['round'],0)
        self.assertFalse(reset['pending'])
        self.assertEqual(s.model['key'],s.fit.key([]))
        self.assertEqual(self.send('undo')['fields'],new['fields'])
        self.assertEqual(self.send('threshold',threshold=1.)['summary']['pred_traces'],0)
        self.assertFalse(s.state()['can_redo'])

    def test_bend_is_only_a_preview_until_save(self):
        s = self.s
        version = s.version
        req = dict(field=0,version=version,points=[[14.,38.],[129.,38.]])
        auto = s.preview(req)
        bend = [54.3,51.7]
        curve = s.preview(dict(req,bend=bend))
        self.assertIn(bend,curve['points'])
        self.assertEqual(auto,s.preview(req))
        for bad in ([],[0],False,None,[54,'1'],[54,np.nan],[-1,9],[144,40],
                    [14.,38.],[16.,38.],[130.,38.],[[54,44],[54,44]]):
            with self.assertRaises(ValueError,msg=str(bad)):
                s.preview(dict(req,bend=bad))
        self.assertEqual(s.version,version)
        old = s.state()
        edited = self.send('label',field=0,kind='keep',**curve)
        self.assertTrue(edited['pending'])
        self.assertEqual(self.send('undo')['fields'],old['fields'])

    def test_smooth_saved_trace_requires_save_and_preserves_rejection(self):
        raw=[[i,30+(i%2)*3] for i in range(5,138,3)]
        before=self.send('label',field=0,points=raw,kind='junk')
        t=before['fields'][0]['labels'][-1]
        req=dict(field=0,version=before['version'],points=t['points'],smooth=True)
        result=self.s.preview(req)
        self.assertEqual(before,self.s.state())
        self.assertNotEqual(result['points'],t['points'])
        self.assertEqual(result['points'][::len(result['points'])-1],[raw[0],raw[-1]])
        for extra in ({'smooth':1},{'bend':[12,30]},{'version':0}):
            with self.assertRaises(ValueError):
                self.s.preview(dict(req,**extra))
        after=self.send('label',field=0,id=t['id'],kind=t['kind'],**result)
        saved=after['fields'][0]['labels'][-1]
        self.assertEqual(saved['id'],t['id'])
        self.assertEqual(saved['kind'],'junk')
        self.assertIn(saved,self.s.export()['fields'][0]['labels'])
        self.assertEqual(self.send('undo')['fields'],before['fields'])
        self.assertEqual(self.send('redo')['fields'],after['fields'])

    def test_moved_path_replaces_the_original_even_after_large_drag(self):
        source = self.config['fields'][1]['refs'][0]
        moved = self.send('label',field=1,points=[[14.,10.],[129.,10.]],kind='keep',
                          original=source['id'])
        labels = moved['fields'][1]['labels']
        self.assertEqual(labels[0]['replaced'],source['points'])
        self.assertEqual(reviewed([source],labels,7.),labels)
        with self.assertRaises(ValueError):
            self.send('label',field=1,points=[[10,30],[20,50]],kind='keep',original='unknown')

    def test_reject_stale_and_bad_input(self):
        with self.assertRaises(ValueError):
            self.s.preview(dict(version=0,field=0,points=[[1,2],[5,4]]))
        for points in ([[0,1]],[[0,1],[0,1]],[[0,0],[0,float('nan')]],[[0,0],[144,0]]):
            with self.assertRaises(ValueError):
                self.send('label',field=0,points=points,kind='keep')
        with self.assertRaises(ValueError):
            self.send('threshold',threshold=float('nan'))
        self.assertFalse(self.s.state()['can_undo'])


if __name__=='__main__':
    unittest.main()
