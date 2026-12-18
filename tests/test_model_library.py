# SPDX-License-Identifier: AGPL-3.0-only
"""Cross-sample YOLO training and numeric checkpoint tests. No downloads."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from model_library import ModelLibrary
from teach_session import Source, TeachingSession
import teach_yolo as y
import yolo_production as batch


def tiny():
    return nn.Sequential(nn.Linear(2,3),nn.BatchNorm1d(3))


class LibraryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.lib = ModelLibrary(self.root/'.models')
        self.options = dict(source='sample',input_kind='denoised',diameter_A=80.)
        self.net = tiny()
        self.net[1].num_batches_tracked.fill_(31)
        self.row = self.lib.save('particle','  Example α  ',self.net,**self.options)
        self.key = self.row['id']
        self.weights = self.lib.root/'particle'/self.key/'weights.npz'

    def test_names_are_metadata_and_ids_are_stable(self):
        self.assertEqual(self.row['name'],'Example α')
        self.assertEqual(self.key,y.state_id(self.net))
        self.assertEqual(self.lib.list('filament'),[])
        self.assertEqual(ModelLibrary(self.root/'second').list('particle'),[])
        self.assertRaises(ValueError,self.lib.get,'filament',self.key)
        self.assertRaises(ValueError,self.lib.save,'particle','Copy',self.net,**self.options)
        self.assertRaises(ValueError,self.lib.save,'particle','example Α',tiny(),**self.options)
        for bad in ('  ',None,[],1,'two\nlines','a'*65):
            self.assertRaises(ValueError,self.lib.rename,'particle',self.key,bad)
        for bad in ('../other','../'+self.key,'../',None,False,[],self.key.upper(),'0'*64):
            self.assertRaises(ValueError,self.lib.rename,'particle',bad,'Changed')
        self.assertRaises(ValueError,self.lib.get,'../../particle',self.key)
        original = self.weights.read_bytes()
        self.lib.rename('particle',self.key,'Protein / variant 1')
        row, = self.lib.list('particle')
        self.assertEqual(row,{**self.row,'name':'Protein / variant 1'})
        self.assertEqual(self.weights.read_bytes(),original)
        restored = self.lib.load('particle',self.key,tiny())
        self.assertTrue(restored.training and all(p.requires_grad for p in restored.parameters()))
        self.assertEqual(y.state_id(restored),self.key)
        other = self.lib.load('particle',self.key,tiny().eval().requires_grad_(False))
        self.assertFalse(other.training or any(p.requires_grad for p in other.parameters()))
        restored[1].num_batches_tracked.zero_()
        self.assertEqual(y.state_id(other),self.key)

    def test_tampering_fails_before_mutation(self):
        with np.load(self.weights,allow_pickle=False) as archive:
            arrays=dict(archive)
        net = tiny()
        original = y.state_id(net)
        for bad in (np.ones((2,2)),np.zeros((3,2),np.float64),np.array([None],object),
                    np.full((3,2),np.nan,np.float32),arrays['0.weight']+1.):
            np.savez(self.weights,**{**arrays,'0.weight':bad})
            self.assertRaises(ValueError,self.lib.load,'particle',self.key,net)
            self.assertEqual(y.state_id(net),original)
        self.weights.write_bytes(b'broken')
        self.assertRaises(ValueError,self.lib.load,'particle',self.key,net)
        self.weights.with_name('meta.json').write_text('{}')
        self.assertEqual(self.lib.list('particle'),[])

    def test_particle_projection_is_optional_and_checked_before_registration(self):
        restored = self.lib.load('particle',self.key,tiny())
        self.assertNotIn('rejection_projection',restored.state_dict())
        self.assertEqual(y.state_id(restored),self.key)
        projection = torch.linspace(-1.,1.,65*449,dtype=torch.float32).reshape(65,449)
        self.net.register_buffer('rejection_projection',projection)
        key = self.lib.save('particle','Projected',self.net,**self.options)['id']
        self.assertNotEqual(key,self.key)
        model = self.lib.load('particle',key,tiny())
        self.assertEqual(y.state_id(model),key)
        self.assertTrue(torch.equal(model.get_buffer('rejection_projection'),projection))
        self.assertEqual(model.rejection_projection.device,next(model.parameters()).device)
        self.assertRaises(ValueError,self.lib.save,'filament','Wrong mode',self.net,**self.options)
        path = self.weights.parent.parent/key/'weights.npz'
        with np.load(path,allow_pickle=False) as archive:
            weights = dict(archive)
        for bad in (projection[1:],projection[None,:],projection.double(),projection*float('nan')):
            self.net.rejection_projection = bad
            self.assertRaises(ValueError,self.lib.save,'particle','Invalid',self.net,**self.options)
            np.savez(path,**{**weights,'rejection_projection':bad.numpy()})
            self.assertRaisesRegex(ValueError,'weight array',self.lib.load,'particle',key,restored)
            self.assertEqual(y.state_id(restored),self.key)
        np.savez(path,**{**weights,'rejection_projection':projection.numpy()+1.})
        self.assertRaisesRegex(ValueError,'checksum',self.lib.load,'particle',key,restored)
        self.assertEqual(y.state_id(restored),self.key)


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.lib = ModelLibrary(self.root/'.models')
        self.images = np.random.default_rng(33).standard_normal((2,96,112),dtype=np.float32)
        self.fields = {i:dict(id=i,width=112,height=96,training=i==0) for i in range(2)}
        self.open('variant')
        self.enterContext(patch.object(y,'STEPS',2))
        self.enterContext(patch.object(y,'BATCH',2))

    def open(self,name,diameter=26.,kind='raw'):
        self.s = TeachingSession(Source(name,name,2.,diameter,self.fields,[],name,
            self.root/name/'teach.json',self.images.__getitem__,None,None,default_input=kind),
            library=self.lib)

    def req(self,**options):
        return dict(sample=self.s.source.name,version=self.s.version,**options)

    def edit(self,op,**options):
        return self.s.edit(self.req(op=op,**options))

    def mark(self,positive=True):
        return self.edit('add',field=0,x=45. if positive else 75.,y=30.,
                         kind='positive' if positive else 'negative')

    def preview(self):
        return self.s.score(self.req(engine='C',field=1))

    def save(self,name,key):
        return self.edit('save_model',name=name,input=self.s.model_input,model_id=key)

    def freeze(self,folder,key,**options):
        folder.mkdir()
        return batch.snapshot(self.s,folder,version=self.s.version,model_id=key,
                              input_kind=self.s.model_input,**options)

    def test_combined_preview_still_defaults_to_detector_only_snapshot(self):
        net = tiny().eval().requires_grad_(False)
        def predict(model,*args,min_score=None,mixed=False):
            return [dict(x=32.,y=40.,score=.74)] if min_score is None or min_score<=.74 else []
        self.enterContext(patch.multiple(y,availability=lambda *a,**kw:(True,''),
            make_empty=lambda *a,**kw:tiny(),predict=predict,_train=lambda *a,**kw:(net,.1)))
        self.mark()
        preview=self.s.score(self.req(engine='C',field=1,ranking='combined'))
        key=preview['info']['model_id']
        folder=self.root/'detector'
        meta=self.freeze(folder,key)
        self.assertNotIn('ranking',meta)
        with np.load(folder/'model.npz',allow_pickle=False) as archive:
            self.assertFalse(any(k.startswith(('rank.','feature.')) for k in archive))
        replay=batch.load(folder,meta,'cpu')
        plain=dict(x=31.5,y=39.5,score=.74)
        self.assertEqual(replay(self.images[1],.1),[plain])
        self.assertEqual(replay(self.images[1],.75),[])
        folder=self.root/'combined'
        meta=self.freeze(folder,key,ranking='combined')
        self.assertEqual(meta['ranking'],'J')
        replay=batch.load(folder,meta,'cpu')
        self.assertEqual(replay(self.images[1],.1),[dict(plain,combined=preview['picks'][0]['combined'])])

    def test_projection_replayed_from_frozen_batch(self):
        net = tiny()
        projection = torch.linspace(-1.,1.,65*449,dtype=torch.float32).reshape(65,449)
        net.register_buffer('rejection_projection',projection)
        key = self.lib.save('particle','Parent',net,source='A',input_kind='raw',diameter_A=52.)['id']
        def predict(model,*args,min_score=None,mixed=False):
            self.assertTrue(torch.equal(model.rejection_projection,projection))
            self.assertEqual(y.state_id(model),key)
            return []
        self.enterContext(patch.multiple(y,availability=lambda *a,**kw:(True,''),
            make_empty=lambda *a,**kw:tiny(),predict=predict))
        self.edit('start_model',model_id=key)
        self.preview()
        folder = self.root/'frozen'
        meta = self.freeze(folder,key)
        self.assertEqual(batch.load(folder,meta,'cpu')(self.images[1],0.),[])
        path = folder/'model.npz'
        with np.load(path,allow_pickle=False) as archive:
            weights = dict(archive)
        for bad in (projection[1:],projection[None,:],projection.double(),projection*float('inf')):
            np.savez(path,**{**weights,'rejection_projection':bad.numpy()})
            self.assertRaisesRegex(ValueError,'weight array rejection_projection',batch.load,folder,meta,'cpu')

    def test_switch_supersedes_worker_and_separates_identical_target_labels(self):
        original = tiny()
        second = tiny()
        ids = [self.lib.save('particle',name,net,source='A',input_kind='raw',diameter_A=80.)['id']
               for name,net in [('one',original),('two',second)]]
        starts=[]
        def fit(*args,initial=None,**kwargs):
            starts.append(y.state_id(initial))
            initial[1].num_batches_tracked.add_(1)
            return initial,.1
        self.enterContext(patch.multiple(y,availability=lambda *a,**kw:(True,''),
            make_empty=lambda *a,**kw:tiny(),predict=lambda *a:[],_train=fit))
        self.mark()
        self.edit('start_model',model_id=ids[0])
        task = self.s.prepare_score(self.s.select_engine(self.req(engine='C',field=1)))
        completed = task.run()
        self.edit('start_model',model_id=ids[1])
        # Both a queued fit and a finished result waiting for publication
        # must become invalid when the selected starting weights change.
        self.assertRaisesRegex(ValueError,'superseded',task.run)
        self.assertRaisesRegex(ValueError,'superseded',self.s.finish_yolo,task,completed)
        second_fit = self.preview()['info']['model_id']
        self.assertIsNotNone(self.s.review_snapshot)
        self.edit('undo')
        self.assertIsNone(self.s.review_snapshot)
        self.assertIsNone(self.s.preview_yolo)
        first_fit = self.preview()['info']['model_id']
        self.assertNotEqual(first_fit,second_fit)
        self.assertEqual(starts,ids)
        self.assertRaises(ValueError,self.save,'Wrong model',second_fit)
        self.assertEqual(self.edit('redo')['start_model'],ids[1])
        self.assertEqual(self.preview()['info']['model_id'],second_fit)
        self.mark(False)
        self.assertRaises(ValueError,self.save,'Stale',second_fit)
        self.assertEqual(self.edit('start_model',model_id=None)['start_model'],None)
        self.assertEqual(len(self.s.marks),2)
        self.assertRaises(ValueError,self.edit,'start_model',model_id='../bad')
        self.assertIsNone(self.s.start_model)

    @unittest.skipUnless(y.availability('cpu')[0],'requires installed verified particle weights')
    def test_real_detector_zero_label_replay_and_target_gradients(self):
        self.enterContext(patch.dict(os.environ,YOLO_CONFIG_DIR=str(self.root)))
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(2)
        self.open('origin',30.,'denoised')
        self.mark()
        parent_id = self.preview()['info']['model_id']
        parent = self.s.engines['C'].get_model(parent_id)
        revision = self.s.version
        self.assertEqual(self.save('Parent',parent_id)['version'],revision)
        self.open('variant')
        self.enterContext(patch.object(y,'weight_path',return_value=self.root/'absent.pt'))
        state = self.edit('start_model',model_id=parent_id)
        self.assertEqual((state['marks'],state['diameter_A'],state['input']),([],52.,'raw'))
        self.assertTrue(state['yolo_available'])
        first = self.preview()
        self.assertEqual(first['picks'],y.predict(parent,self.images[1],26.))
        info = first['info']
        self.assertEqual((info['model_id'],info['steps'],info['positives'],info['fields']),
                         (parent_id,0,0,0))
        self.assertTrue(first['picks'])
        self.assertTrue(info['preview_only'])
        self.assertRaises(ValueError,self.save,'Copy',parent_id)
        untouched = self.freeze(self.root/'unchanged',parent_id)
        for bad in (dict(start_model='0'*64),dict(preview_only=False),dict(positives=1)):
            self.assertRaises(ValueError,batch._metadata,{**untouched,**bad},y.RECIPE)
        self.mark(False)
        queued = self.preview()['info']
        self.assertTrue(queued['cache_hit'])
        self.assertEqual((queued['new_steps'],queued['negatives']),(0,1))
        self.edit('rename_model',model_id=parent_id,name='Original protein')
        self.open('variant')
        self.assertEqual(self.s.start_model,parent_id)
        self.assertEqual(self.s.state()['model_library'][0]['name'],'Original protein')
        self.mark()
        starts = []
        real_train=y._train
        def fit(*args,initial=None,**kwargs):
            starts.append(y.state_id(initial))
            self.assertTrue(initial.model[0].conv.weight.requires_grad)
            self.assertFalse(initial.model[-1].dfl.conv.weight.requires_grad)
            return real_train(*args,initial=initial,**kwargs)
        with patch.object(y,'_train',side_effect=fit):
            result = self.preview()
        self.assertEqual(starts,[parent_id])
        child_id = result['info']['model_id']
        self.assertNotEqual(child_id,parent_id)
        child = self.s.engines['C'].get_model(child_id)
        self.assertFalse(torch.equal(parent.model[0].conv.weight,child.model[0].conv.weight))
        self.assertFalse(torch.equal(parent.model[-1].cv3[0][-1].weight,child.model[-1].cv3[0][-1].weight))
        self.assertTrue(torch.equal(parent.model[-1].dfl.conv.weight,child.model[-1].dfl.conv.weight))
        self.assertEqual(y.state_id(self.lib.load('particle',parent_id,y.make_empty('cpu'))),parent_id)
        self.assertEqual(len(self.save('Variant',child_id)['model_library']),2)
        trained = self.freeze(self.root/'adapted',child_id)
        self.assertEqual((trained['positives'],trained['negatives'],trained['start_model']),(1,1,parent_id))
        combined = self.s.score(self.req(engine='C',field=1,ranking='combined'))
        self.assertEqual(combined['info']['new_steps'],0)
        ranked = self.freeze(self.root/'ranked',child_id,ranking='combined')
        self.assertTrue(ranked['ranking'])
        self.lib.root.rename(self.root/'detached')
        for name,meta,preview in [('unchanged',untouched,first),('adapted',trained,result),
                                  ('ranked',ranked,combined)]:
            run = batch.load(self.root/name,meta,'cpu')
            actual=run(self.images[1],0.)
            self.assertEqual(run(self.images[1],.10),[p for p in actual if p['score']>=.10])
            self.assertEqual([dict(x=p['x'],y=p['y'],score=p['score']) for p in actual],
                             [dict(x=p['x']-.5,y=p['y']-.5,score=p['score']) for p in preview['picks']])
            for point,original in zip(actual,preview['picks'],strict=True):
                if 'ranking' in meta:
                    self.assertLessEqual(point['combined'],point['score'])
                else:
                    self.assertNotIn('combined',point)
                if point['score']>=y.RANK_FLOOR:
                    self.assertEqual(point.get('combined'),original.get('combined'))
