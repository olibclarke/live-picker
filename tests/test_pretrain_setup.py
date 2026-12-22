# SPDX-License-Identifier: AGPL-3.0-only
"""Run the sample-to-saved-model handoff without credentials or a detector download."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import cs_bridge as cs
from sample_hub import Hub
from teach_session import TeachingRoom
from test_cs_bridge import job


class SetupTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.hub = Hub(self.root,connected=True)
        self.addCleanup(self.hub.jobs.shutdown)
        self.room = TeachingRoom(hub=self.hub)
        n = 7
        ids = np.arange(n,dtype=np.uint64)+np.uint64(2**64-n)
        raw = {'uid':ids,'micrograph_blob/path':['J1/image.mrcs']*n,
               'micrograph_blob/psize_A':[1.]*n,'micrograph_blob/idx':list(range(n)),
               'micrograph_blob/shape':[[160,192]]*n}
        refs = {'uid':np.arange(n,dtype=np.uint64),'location/micrograph_uid':ids,
                'location/center_x_frac':[.5]*n,'location/center_y_frac':[.5]*n}
        for key in ('idx','psize_A','path','shape'):
            refs['location/micrograph_'+key] = raw['micrograph_blob/'+key]
        self.refs = refs
        jobs = {'J1':job('J1',raw),'J2':job('J2',refs,'particle')}
        self.cs = SimpleNamespace(find_job=jobs.__getitem__,create_external_job=Mock())
        self.enterContext(patch.object(cs,'connect',return_value=self.cs))
        self.read = self.enterContext(patch.object(cs,'load_plane',side_effect=lambda *args:
            np.random.default_rng(args[1]['idx']).standard_normal((160,192),dtype=np.float32)))
        self.enterContext(patch('teach_yolo.availability',return_value=(True,'')))
        self.request = dict(name='minor',mode='particle',project='P1',job='J1',references='J2',
                            diameter_A=70,fields=3,training=2,offset=1,pretrain=True)
        self.fit = self.enterContext(patch('teach_pretrain.fit',side_effect=self.training))

    def training(self,fields,diameter,device,progress,*,total_fields,total_positives,skipped_counts):
        self.assertEqual((diameter,total_fields,total_positives),(70.,4,4))
        self.assertEqual([c.args[1]['idx'] for c in self.read.call_args_list],[1,2,3])
        self.assertEqual(len(list(fields)),4)
        self.assertEqual(skipped_counts(),(0,0))
        self.assertEqual(sorted(c.args[1]['idx'] for c in self.read.call_args_list[3:]),[0,4,5,6])
        progress(4,4,160)
        return torch.nn.Linear(1,1),dict(steps=160,fields=4,positives=4)

    def check(self):
        p = self.hub.handle(dict(self.request,action='probe'))
        self.assertEqual(p['pretrain']['excluded'],3)
        self.assertEqual(p['references'],'J2:particles')
        self.read.assert_not_called()
        return dict(self.request,action='prepare',plan_id=p['plan_id'])

    def finish(self):
        self.hub.jobs.submit(lambda:None).result(timeout=15)
        status = self.hub.status()
        self.assertFalse(status['busy'])
        self.assertIsNone(status['pretraining'])
        self.cs.create_external_job.assert_not_called()
        return status

    def test_starts_on_fresh_images_and_survives_reopening(self):
        self.hub.handle(self.check())
        r = self.finish()
        self.assertIsNone(r['error'])
        self.assertEqual(r['sample']['pretraining']['fields'],4)
        self.assertEqual([m['source_index'] for m in self.hub.sample.rows],[1,2,3])
        self.assertEqual(r['sample']['saved_training_picks'],0)
        self.hub.open('minor')
        session = self.room.get('minor')
        model, = session.library.list('particle')
        self.assertEqual(session.start_model,model['id'])
        self.assertEqual(session.marks,[])
        session.edit(dict(op='undo',version=session.version,sample='minor'))
        self.assertIsNone(session.start_model)
        self.assertEqual(session.library.list('particle'),[model])

    def test_invalid_reserved_image_stops_before_training(self):
        self.read.side_effect = [np.zeros((160,192),dtype=np.float32)]*2 + [cs.UnusableImage('constant')]
        self.hub.handle(self.check())
        self.assertIn('Reserved source index 3',self.finish()['error'])
        self.fit.assert_not_called()
        self.assertEqual(list(self.root.iterdir()),[])

    def test_training_skip_counts_survive_reopening_and_keep_holdout_clean(self):
        original = self.read.side_effect
        def read(*args):
            if args[1]['idx']==5:
                raise cs.UnusableImage('nonfinite')
            return original(*args)
        def train(fields,diameter,device,progress,*,total_fields,total_positives,skipped_counts):
            self.assertEqual((total_fields,total_positives),(4,4))
            self.assertEqual(len(list(fields)),3)
            self.assertEqual(skipped_counts(),(1,1))
            progress(3,3,160)
            state = self.hub.status()['pretraining']
            self.assertEqual((state['done'],state['total'],state['target'],state['skipped_fields']),(3,3,3,1))
            return torch.nn.Linear(1,1),dict(steps=160,fields=3,positives=3)
        self.read.side_effect = read
        self.fit.side_effect = train
        self.hub.handle(self.check())
        result = self.finish()
        self.assertIsNone(result['error'])
        self.assertIn('Skipped 1',result['result'])
        self.hub.open('minor')
        s = self.hub.sample.pretraining
        self.assertEqual((s['fields'],s['positives'],s['skipped_fields'],s['skipped_positives']),(3,3,1,1))
        self.assertEqual(s['skipped_indices'],[5])
        self.assertEqual([m['source_index'] for m in self.hub.sample.rows],[1,2,3])

    def test_yolo_run_cutoff_is_separate_from_preview_and_frozen_on_resume(self):
        self.hub.handle(self.check())
        self.assertEqual(self.finish()['sample']['yolo_export_threshold'],.10)
        session = self.room.get('minor')
        with patch('teach_yolo.make_empty',side_effect=lambda *a,**kw:torch.nn.Linear(1,1)), \
                patch('teach_yolo.predict',return_value=[]), patch('teach_yolo.DEFAULT_THRESHOLD',.83):
            session.score(dict(sample='minor',version=session.version,engine='C',field=2,input='raw'))
        self.assertEqual(session.preview_yolo['default_threshold'],.83)
        request = dict(action='launch',sample='minor',version=session.version,encoder='yolo',
                       input='raw',model_id=session.preview_yolo['model_id'])
        with patch.object(self.hub,'submit'):
            for name,settings,expected in [('default',{},.10),('custom',{'threshold':.48},.48),
                                           ('all',{'threshold':0.},0.)]:
                run = dict(request,name=name)
                self.hub.handle(dict(run,**settings))
                self.assertEqual(self.hub.runs[name]['threshold'],expected)
                self.hub.handle(run)
                self.assertEqual(self.hub.runs[name]['threshold'],expected)
            with self.assertRaises(ValueError):
                self.hub.handle(dict(request,name='invalid',threshold=None))

    def test_cancel_cannot_publish_partial_weights(self):
        waiting, release = Event(), Event()
        def train(fields,diameter,device,progress,**kw):
            progress(0,0,8)
            waiting.set()
            release.wait(5)
            progress(0,0,16)
            raise AssertionError
        self.fit.side_effect = train
        state = self.hub.handle(self.check())
        self.assertTrue(waiting.wait(5))
        try:
            self.assertEqual(self.hub.status()['pretraining']['steps'],8)
            with self.assertRaises(ValueError):
                self.hub.handle(dict(action='cancel_pretrain',id='old'))
            self.hub.handle(dict(action='cancel_pretrain',id=state['pretraining']['id']))
        finally:
            release.set()
        self.assertIn('cancelled',self.finish()['result'])
        self.assertEqual(list(self.root.iterdir()),[])

    def test_changed_coordinates_and_invalid_modes(self):
        for options in (dict(mode='filament'),dict(match_training=True),dict(alignment='4D'),
                        dict(gallery={}),dict(seed=True),dict(references='')):
            with self.assertRaises(ValueError):
                self.hub.handle(dict(self.request,action='probe',**options))
        req = self.check()
        self.refs['location/center_x_frac'][4] = .6
        self.hub.handle(req)
        self.assertIn('changed',self.finish()['error'])
        self.read.assert_not_called()
        self.fit.assert_not_called()
        self.assertEqual(list(self.root.iterdir()),[])


if __name__ == '__main__':
    unittest.main()
