# SPDX-License-Identifier: AGPL-3.0-only
"""Two-stage training, tile filtering, cache bounds and frozen precision."""
from unittest import TestCase
from unittest.mock import patch
from threading import Event
import os

import numpy as np
import torch
from torch import nn

import filament_cnn
from filament_model import Frame
import teach_yolo as y
import yolo_production as yp


class PerformanceTests(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, LIVE_PICKER_INCREMENTAL='1',LIVE_PICKER_TWO_STAGE='1'))
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)
        self.engine=y.YoloEngine('cpu')
        self.images={i:np.random.default_rng(i).standard_normal((150,130),dtype='f') for i in range(3)}
        self.mark=dict(field=0,x=45.,y=45.,kind='positive')
        self.neg=dict(field=1,x=65.,y=65.,kind='negative')

    def mock_fit(self):
        self.enterContext(patch.object(y,'availability',return_value=(True,'')))
        self.enterContext(patch.object(y,'predict',return_value=[]))
        def fake(*args,initial=None,light=False,**kwargs):
            if initial is None:
                model=nn.Module()
                head=nn.Module()
                head.dfl=nn.Linear(1,1)
                model.model=nn.ModuleList([head])
                model.register_buffer('edits',torch.tensor(0))
            else:
                model=initial
                self.assertTrue(light)
                self.assertFalse(model.model[-1].dfl.weight.requires_grad)
                model.edits.add_(1)
            return model.eval().requires_grad_(False),.1
        return self.enterContext(patch.object(y,'_train',side_effect=fake))

    def score(self,marks,diameter=72.,**kw):
        return self.engine.score(self.images,marks,2,diameter,**kw)[1]

    def test_incremental_updates_clone_the_parent_and_replay_labels(self):
        fit=self.mock_fit()
        first=self.score([self.mark])
        original=self.engine.get_model(first['model_id'])
        with patch.object(y,'_channels',wraps=y._channels) as channels:
            second=self.score([self.mark,self.neg])
            self.assertEqual(channels.call_count,1)
        self.assertEqual(original.edits.item(),0)
        self.assertEqual(second['new_steps'],8)
        self.assertTrue(second['incremental'])
        self.assertEqual(set(fit.call_args.args[1]),{0,1})
        self.assertIsNot(fit.call_args.kwargs['initial'],original)
        self.assertEqual(self.score([self.mark])['new_steps'],0)
        self.assertEqual(self.score([dict(self.mark,x=44.)])['new_steps'],y.STEPS)

    def test_only_published_revisions_can_be_extended(self):
        self.mock_fit()
        self.engine=y.YoloEngine('cpu',managed=True)
        first=self.score([self.mark])
        self.engine.activate(first['model_id'])
        self.assertTrue(self.score([self.mark,self.neg],provisional=True)['incremental'])
        # Ignore an unpublished response, then accept the restored overlay.
        other=[self.mark,dict(self.neg,x=27.)]
        self.assertTrue(self.score(other,provisional=True)['incremental'])
        self.engine.activate(first['model_id'])
        self.assertTrue(self.score([self.mark,dict(self.neg,x=31.)],provisional=True)['incremental'])
        many=[self.mark]+[dict(self.neg,x=float(i)) for i in range(32)]
        self.assertFalse(self.score(many,provisional=True)['incremental'])

    def test_managed_draft_is_transient_even_with_legacy_incremental_switch(self):
        fit=self.mock_fit()
        self.engine=y.YoloEngine('cpu',managed=True)
        first=self.score([self.mark],provisional=True)
        self.assertFalse(first['provisional'])
        self.engine.activate(first['model_id'])
        marks=[self.mark,self.neg]
        draft=self.score(marks,provisional=True)
        self.assertTrue(draft['provisional'])
        self.assertFalse(draft['trained'])
        self.assertIsNone(self.engine.get_model(draft['model_id']))
        self.assertEqual(draft['new_steps'],8)
        final=self.score(marks)
        self.assertTrue(final['trained'])
        self.assertFalse(final['provisional'])
        self.assertEqual(final['new_steps'],y.STEPS)
        self.assertEqual(final['seed'],y.SEED)
        self.assertNotIn('initial',fit.call_args.kwargs)
        self.assertNotIn('light',fit.call_args.kwargs)
        hit=self.score(marks,provisional=True)
        self.assertTrue(hit['cache_hit'])
        self.assertFalse(hit['provisional'])
        self.assertEqual(hit['model_id'],final['model_id'])

    def test_managed_opt_out_uses_regular_schedule(self):
        self.mock_fit()
        self.engine=y.YoloEngine('cpu',managed=True)
        with patch.dict(os.environ,LIVE_PICKER_TWO_STAGE='0'):
            first=self.score([self.mark],provisional=True)
            self.engine.activate(first['model_id'])
            info=self.score([self.mark,self.neg],provisional=True)
            self.assertFalse(info['provisional'])
            self.assertEqual(info['new_steps'],y.STEPS)

    def test_training_snapshots_are_bounded_and_isolated(self):
        device=torch.device('cpu')
        ready=Event()
        updates=[]
        net=nn.Sequential(nn.BatchNorm2d(1),nn.Dropout())
        net.train()
        net[0].eval()
        before=y.state_id(net)
        seed=torch.random.get_rng_state().clone()
        def score(model):
            self.assertFalse(model.training)
            self.assertIsNot(model,net)
            model[0].running_mean.fill_(5)
            return [dict(x=float(torch.rand(())),y=4.,score=.75)]
        def preview(steps,shape):
            return y._live_preview((ready,updates.append),steps,shape,device,score)
        self.assertIsNone(preview(8,(100,100)))
        self.assertIsNone(preview(160,(4096,4096)))
        snapshot=preview(160,(400,400))
        snapshot(net,80)
        self.assertEqual(updates,[])
        ready.set()
        for i in range(1,161):
            snapshot(net,i)
            if i==100:
                ready.set()
        self.assertEqual([info['steps'] for _,info in updates],[80,120])
        self.assertTrue(all(info['provisional'] and not info['trained'] for _,info in updates))
        self.assertNotEqual(updates[0][1]['model_id'],updates[1][1]['model_id'])
        self.assertEqual(before,y.state_id(net))
        self.assertTrue(net.training and not net[0].training)
        self.assertTrue(torch.equal(seed,torch.random.get_rng_state()))

    def test_unchanged_model_skips_band_preparation_after_eviction(self):
        self.mock_fit()
        self.engine._frames=y._TrainingCache(limit=0)
        labels=[self.mark,self.neg]
        self.score(labels)
        with patch.object(y,'_channels',side_effect=AssertionError('unexpected training upload')):
            self.assertEqual(self.score(labels)['new_steps'],0)

    def test_invalidate_image_mask_scale_and_deleted_labels(self):
        self.mock_fit()
        m=[self.mark,self.neg]
        first=self.score(m)
        self.assertEqual(first['new_steps'],y.STEPS)
        self.assertFalse(self.score([self.mark])['incremental'])
        self.images[0][1,2]+=1
        self.assertFalse(self.score(m)['incremental'])
        self.assertFalse(self.score(m+[dict(self.mark,x=42.)],diameter=80.)['incremental'])
        self.assertFalse(self.score(m+[dict(self.mark,x=42.),dict(self.mark,x=41.)],
                                    diameter=80.,masks={0:self.images[0]>1.})['incremental'])

    def test_periodic_full_refit_and_bounded_memory(self):
        self.mock_fit()
        cache=self.engine._frames=y._TrainingCache(limit=320000)
        labels=[self.mark]
        steps=[]
        for i in range(8):
            steps.append(self.score(labels)['new_steps'])
            labels.append(dict(self.neg,field=1+i%2,x=40.+i))
            self.assertLessEqual(cache.size,cache.limit)
        self.assertEqual(steps,[y.STEPS]+6*[8]+[y.STEPS])

    def test_packed_rows_keep_tile_ownership_and_float_cutoff(self):
        win=[(0,0,0,0,5,8),(3,0,5,0,10,8)]
        rows=torch.tensor([[[2,2,.5],[5,4,.8],[4,1,.5]],[[2,1,.5],[1,5,.9],[7,2,.6]]])
        self.assertEqual(y._compact(rows.clone(),win,.5).tolist(),[[2.,2.,.5],[4.,1.,.5],[5.,1.,.5]])
        self.assertEqual(len(y._compact(rows.clone(),win,.500000000000001)),0)
        rows[0,1,2]=float('nan')
        self.assertFalse(torch.isfinite(y._compact(rows,win,.8)).all())

    def test_precision_flag_is_typed_and_backwards_compatible(self):
        meta=dict(version=1,identity='test',labels_sha256='0'*64,model_id='0'*64,recipe=y.RECIPE,
                  diameter=90.,diameter_px=45.,psize_A=2.,input='raw',fields=1,positives=1,strokes=0,negatives=0)
        self.assertNotIn('mixed',yp._metadata(meta))
        self.assertIn('mixed',yp._metadata(dict(meta,mixed=True)))
        with self.assertRaises(ValueError):
            yp._metadata(dict(meta,mixed='0'))

    def test_incremental_raster_is_exact_for_append_move_and_undo(self):
        image=self.images[0]
        frame=Frame(image,1,6.,np.ones_like(image,bool))
        first=dict(kind='keep',points=[[3.,9.],[16.,27.],[80.,104.]])
        second=dict(kind='junk',points=[[47.,17.],[55.,36.]])
        for labels in ([first],[first,second],[first],[dict(first,points=[[4.,5.],[5.,6.]])]):
            expected,_=filament_cnn.targets(frame,labels)
            actual,_=filament_cnn.targets(frame,labels,cache=True)
            np.testing.assert_array_equal(actual,expected)
