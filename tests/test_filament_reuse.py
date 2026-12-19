# SPDX-License-Identifier: AGPL-3.0-only
"""Transfer a real CPU fit between synthetic specimens without fetching weights."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import filament_production as production
from filament_session import FilamentSession
import filament_yolo as yolo
from test_filament_model import example


class FilamentReuseTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(2)
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.writer = self.enterContext(ThreadPoolExecutor(1))
        self.worker = self.enterContext(ThreadPoolExecutor(1))
        self.enterContext(patch.object(yolo,'weight_path',return_value=self.root/'missing.npz'))
        self.starts = []
        train = yolo.train

        def brief_fit(frame,labels,*,device,initial=None):
            self.starts.append(yolo.state_id(initial) if initial else None)
            return train(frame,labels,steps=3,device=device,initial=initial,pretrained=initial is not None)

        self.enterContext(patch.object(yolo,'train',side_effect=brief_fit))
        self.open('original',16.,8.,'denoised',18)
        self.edit('label',field=0,kind='keep',points=self.points)
        self.fit = self.edit('refit')
        self.assertTrue(self.fit['can_save_model'])

    def open(self, name, diameter, spacing, kind, seed):
        sample = SimpleNamespace(real=self.root/name,rows=[],psize=2.,identity=['sample',name])
        sample.data = sample.real/'data'
        sample.data.mkdir(parents=True)
        for index in range(2):
            image,line = example(seed+index)
            self.points = line['points']
            path = sample.data/f'{index}.npy'
            np.save(path,image)
            sample.rows.append(dict(uid=str(seed+index),shape=list(image.shape),psize_A=sample.psize,
                                    **{kind:path.name}))
        self.s = production.setup(sample,sample.real/'filaments',input_kind=kind,diameter=diameter,
                                  spacing=spacing)
        return self.s.state()

    def edit(self, action, *, failure=False, **kwargs):
        event = dict(version=self.s.version,action=action,**kwargs)
        state = self.writer.submit(self.s.edit,event,self.worker,self.writer).result()
        if state['busy']:
            self.worker.submit(lambda:None).result()
            state = self.writer.submit(self.s.state).result()
        self.assertFalse(state['busy'])
        if not failure:
            self.assertIsNone(state['error'])
        return state

    def save(self, name='Parent'):
        return self.edit('save_model',model_id=self.s.model['key'],name=name)['model_library']

    def freeze(self):
        return production.snapshot(self.s,self.root,version=self.s.version,model_id=self.s.model['key'])

    def test_preview_transfer_refit_and_frozen_replay(self):
        row, = self.save()
        key = row['id']
        source = yolo.restore(io.BytesIO(self.s.fitted_weights()))
        self.assertEqual(yolo.state_id(source),key)
        self.assertEqual((row['source'],row['diameter_A'],row['input']),('original',16.,'denoised'))
        target = self.open('variant',20.,10.,'raw',30)
        self.assertEqual(target['model_library'],[row])
        self.assertTrue(target['yolo_fit_issue'])
        preview = self.edit('start_model',model_id=key)
        self.assertEqual(preview['start_model'],key)
        self.assertEqual((preview['diameter'],preview['spacing'],preview['input']),(20.,10.,'raw'))
        self.assertFalse(preview['trained_count'] or preview['can_save_model'] or preview['pending'])
        self.assertIsNone(preview['yolo_fit_issue'])
        self.assertTrue(all(not f['labels'] for f in preview['fields']))
        self.assertEqual(self.starts,[None])
        self.assertEqual(yolo.state_id(yolo.restore(io.BytesIO(self.s.fitted_weights()))),key)
        self.assertRaises(ValueError,self.freeze)
        self.assertRaises(ValueError,self.save)
        self.assertRaisesRegex(ValueError,'Accept',self.edit,'refit')
        self.edit('label',field=0,kind='keep',points=[[15,22],[49,24],[110,28]])
        self.edit('label',field=1,kind='junk',points=self.points)
        self.edit('threshold',threshold=0.)
        labels = deepcopy(self.s.current['labels'])
        before = self.edit('rename_model',model_id=key,name='Original target')
        self.assertEqual(before['key'],preview['key'])
        self.assertEqual(before['model_library'][0]['name'],'Original target')
        self.assertTrue(before['pending'])
        trained = self.edit('refit')
        self.assertEqual(self.starts,[None,key])
        self.assertTrue(trained['can_save_model'])
        self.assertFalse(trained['pending'])
        self.assertEqual(trained['trained_count'],1)
        self.assertEqual(self.s.current['trained'],labels[0])
        self.assertNotEqual(trained['key'],preview['key'])
        self.assertNotEqual(trained['key'],self.s.fit.key(labels[0],method='yolo'))
        self.assertNotEqual(trained['key'],self.s.fit.key(labels[0],method='yolo',start_model='a'*64))
        child = yolo.restore(io.BytesIO(self.s.fitted_weights()))
        for name in ('encoder.0.conv.weight','axis.weight','centre.weight'):
            self.assertFalse(torch.equal(source.state_dict()[name],child.state_dict()[name]))
        self.assertEqual({r['id'] for r in self.save('Child')},{key,yolo.state_id(child)})
        original = self.s.library.load('filament',key,yolo.create('cpu'))
        self.assertEqual(yolo.state_id(original),key)
        meta = self.freeze()
        self.assertEqual(meta['start_model'],key)
        predict = production.load(self.root,meta)
        for i,field in enumerate(trained['fields']):
            self.assertEqual(predict(np.load(self.s.folder/f'{i}.npy')),field['predicted'])
        reset = self.edit('start_model',model_id=None)
        self.assertIsNone(reset['start_model'])
        self.assertTrue(reset['pending'])
        self.assertFalse(reset['can_save_model'])
        self.assertEqual(self.s.current['labels'],labels)
        self.assertRaises(ValueError,self.freeze)
        self.assertEqual(self.edit('undo')['key'],trained['key'])
        self.s = FilamentSession(self.s.folder)
        self.assertEqual(self.s.state()['fields'],trained['fields'])
        self.assertEqual(self.s.export()['start_model'],key)
        self.assertIsNone(self.edit('redo')['start_model'])
        self.assertTrue(self.edit('start_model',model_id=key)['pending'])
        self.assertEqual(self.s.current['labels'],labels)
        self.assertEqual(self.edit('refit')['key'],trained['key'])
        self.assertEqual(self.starts,[None,key])  # Same target and immutable parent use the cache.
        self.assertIsNone(self.edit('clear_training')['start_model'])

    def test_stale_invalid_and_damaged_weights(self):
        self.assertRaises(ValueError,self.edit,'save_model',name='Wrong',model_id='stale')
        dirty = self.edit('label',field=0,kind='junk',points=[[11,10],[88,10]])
        self.assertFalse(dirty['can_save_model'])
        self.assertRaises(ValueError,self.save)
        self.edit('undo')
        row, = self.save()
        for invalid in ('../other',False,'a'*64):
            self.assertRaises(ValueError,self.edit,'start_model',model_id=invalid)
        journal = self.s.journal.read_bytes()
        path = self.root/'.models'/'filament'/row['id']/'weights.npz'
        yolo.save(path,yolo.create('cpu'))
        failed = self.edit('start_model',model_id=row['id'],failure=True)
        self.assertTrue(failed['error'])
        self.assertEqual(failed['key'],self.fit['key'])
        self.assertEqual(self.s.journal.read_bytes(),journal)
        (self.s.fit.cache/self.fit['key']/'weights.npz').write_bytes(b'damaged')
        self.assertRaisesRegex(ValueError,'changed',self.save,'Damaged')
        self.assertRaisesRegex(ValueError,'changed',self.freeze)

    def test_reopen_lost_prediction_cache_restores_review_without_training(self):
        before = self.s.export()
        cache = self.s.fit.cache/self.fit['key']
        result = cache/'result.json'
        data = result.read_bytes()
        weights = self.s.fitted_weights()
        journal = json.loads(self.s.journal.read_text())
        saved = journal['history'][journal['cursor']]
        self.assertEqual(saved['weights_sha256'],self.s.model['weights_sha256'])
        self.assertTrue(saved['result_sha256'])
        torch.set_num_threads(1)
        with patch.object(yolo,'train',side_effect=AssertionError('Unexpected retraining')):
            for replacement in (None,b'{',b'{}'):
                if replacement is None:
                    result.unlink()
                else:
                    result.write_bytes(replacement)
                self.s = FilamentSession(self.s.folder)
                self.assertEqual(result.read_bytes(),data)
                self.assertEqual(self.s.fitted_weights(),weights)
                self.assertEqual(self.s.export(),before)
                self.assertEqual(self.s.state(),self.fit)
            self.edit('undo')
            result.unlink()
            self.assertEqual(self.edit('redo')['fields'],self.fit['fields'])
            self.freeze()

    def test_missing_or_swapped_checkpoint_requires_explicit_refit(self):
        old = self.s.model
        cache = self.s.fit.cache/old['key']
        data = self.s.journal.read_bytes()
        weights = cache/'weights.npz'
        weights.unlink()
        for damaged in (False,True):
            if damaged:
                weights.write_bytes(b'other model')
                (cache/'result.json').write_bytes(b'truncated')
            self.s = FilamentSession(self.s.folder)
            state = self.s.state()
            self.assertIn('preserved',state['error'])
            self.assertTrue(state['pending'])
            self.assertFalse(state['can_save_model'])
            self.assertEqual(state['fields'][0]['labels'],self.fit['fields'][0]['labels'])
            self.assertEqual(self.starts,[None])
            self.assertEqual(self.s.journal.read_bytes(),data)
            self.assertRaises(ValueError,self.freeze)
        with patch.object(yolo,'availability',return_value=(True,'')):
            result = self.edit('refit')
        self.assertEqual(self.starts,[None,None])
        self.assertNotEqual(self.fit['version'],result['version'])
        self.assertTrue(result['can_save_model'])
        preserved, = cache.parent.glob('damaged-*/*/weights.npz')
        self.assertEqual(preserved.read_bytes(),b'other model')
        self.assertEqual(FilamentSession(self.s.folder).state(),result)

    def test_legacy_review_only_migrates_intact_fit(self):
        journal = json.loads(self.s.journal.read_text())
        saved = journal['history'][journal['cursor']]
        del saved['weights_sha256'],saved['result_sha256']
        self.s.journal.write_text(json.dumps(journal))
        cache = self.s.fit.cache/self.fit['key']
        (cache/'reviewed.json.gz').unlink()
        self.s = FilamentSession(self.s.folder)
        self.assertEqual(self.s.state(),self.fit)
        self.assertTrue(self.s.current['weights_sha256'])
        self.assertEqual(self.starts,[None])
        (cache/'result.json').unlink()
        self.s = FilamentSession(self.s.folder)
        self.assertEqual(self.s.state(),self.fit)
        self.s.journal.write_text(json.dumps(journal))
        (cache/'result.json').unlink()
        self.s = FilamentSession(self.s.folder)
        self.assertFalse(self.s.can_save_model)
        self.assertEqual(self.starts,[None])
