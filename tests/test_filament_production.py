# SPDX-License-Identifier: AGPL-3.0-only
"""Offline fresh-sample, replay and stale-launch tests for filament models."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import filament_yolo
import filament_fit
from cs_bridge import UnusableImage
from filament_native import event_columns
from filament_production import setup, snapshot, load, training_picks
from filament_geometry import arc_length_A
from filament_model import Ridge
from test_filament_model import example


def save_legacy_fit(session,method):
    """Create a historical fit on disk without reopening retired edit routes."""
    cur = session.current
    labels = cur['labels'][0]
    result = session.fit.fit(labels,method=method)
    session.commit(dict(cur,trained=labels.copy(),method=method,round=1,key=result['key']),model=result)


class FilamentProductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        sample = self.sample = SimpleNamespace(real=self.root/'stage'/'specimen', rows=[],
                                               psize=2., identity=['sample-v1','fixture'])
        sample.data = sample.real/'data'
        sample.data.mkdir(parents=True)
        for i in range(2):
            a, line = example(18+i)
            self.line = line['points']
            row = dict(uid=str(2**64-i-1), psize_A=2., shape=list(a.shape), refs=[[.1,.2]])
            for kind, img in [('raw',a), ('denoised',example(25+i)[0])]:
                row[kind] = f'{i}-{kind}.npy'
                np.save(sample.data/row[kind], img)
            sample.rows.append(row)
        self.coordinator, self.trainer = ThreadPoolExecutor(1), ThreadPoolExecutor(1)
        self.addCleanup(self.coordinator.shutdown)
        self.addCleanup(self.trainer.shutdown)

    def open(self, kind='raw', **kw):
        settings = dict(input_kind=kind, diameter=16., spacing=8.)
        self.s = setup(self.sample, self.sample.real/'filaments', **{**settings, **kw})
        return self.s.state()

    def send(self, action, **kw):
        event = dict(action=action, version=self.s.version, **kw)
        result = self.coordinator.submit(self.s.edit,event,self.trainer,self.coordinator).result()
        if result['busy']:
            self.trainer.submit(lambda:None).result()
            result = self.coordinator.submit(self.s.state).result()
            self.assertFalse(result['busy'])
            self.assertIsNone(result['error'])
        return result

    def freeze(self, folder, **kw):
        opts = dict(version=self.s.version, model_id=self.s.model['key'])
        return snapshot(self.s, folder, **{**opts, **kw})

    def test_compact_edits_preserve_all_other_review_state(self):
        state = self.open()
        def apply(action, **kw):
            packet = self.send(action,field=1,compact=True,**kw)
            self.assertNotIn('fields',packet)
            self.assertEqual(packet.pop('base_version'),state['version'])
            [(i,change)] = packet.pop('field_updates')
            self.assertEqual(i,1)
            self.assertEqual(set(change),{'labels'})
            state['fields'][i].update(change)
            state.update(packet)
            self.assertEqual(state,self.s.state())
        apply('label',kind='keep',points=self.line)
        uid = state['fields'][1]['labels'][0]['id']
        apply('label',kind='junk',id=uid,points=[[12,11],[80,13]])
        stale = dict(action='remove',field=1,id=uid,compact=True,version=state['version']-1)
        self.assertRaisesRegex(ValueError,'changed',self.s.edit,stale,self.trainer,self.coordinator)
        self.assertEqual(state,self.s.state())
        apply('remove',id=uid)

    def check_replay(self, kind, method):
        state = self.open(kind)
        self.assertTrue(state['production'])
        self.assertFalse(state['has_references'] or state['benchmarks'] or state['trained_count'])
        self.assertEqual(state['refit_method'], 'yolo')
        self.assertEqual(state['methods'], ['yolo'])
        self.assertEqual([f['training'] for f in state['fields']], [True,False])
        self.assertIsNone(state['summary']['support'])
        self.assertTrue((self.s.folder/'0.jpg').is_file())
        self.assertFalse((self.s.folder/'0.npy').readlink().is_absolute())
        self.assertRaises(ValueError,self.freeze,self.root)
        self.send('label',field=0,kind='keep',points=self.line)
        self.send('label',field=0,kind='junk',points=[[22,20],[123,18]])
        if method=='yolo':
            self.send('refit',method=method)
        else:
            with self.assertRaisesRegex(ValueError,'YOLO'):
                self.send('refit',method=method)
            save_legacy_fit(self.s,method)
        state = self.send('threshold',threshold=0.)
        self.assertTrue(state['fields'][1]['predicted'])
        self.assertEqual(state['trained_count'],1)
        # Manual hold-out changes are local review decisions, never training.
        state = self.send('label',field=1,kind='junk',points=self.line)
        self.assertFalse(state['pending'])
        with patch('filament_cnn.train',side_effect=AssertionError('Unexpected retraining')):
            meta = self.freeze(self.root)
            self.assertEqual((meta['input'],meta['method'],meta['model_id']), (kind,method,state['key']))
            predict = load(self.root,json.loads(json.dumps(meta)))
            for i, field in enumerate(state['fields']):
                a = np.load(self.sample.data/self.sample.rows[i][kind])
                paths = field['predicted']
                self.assertEqual(predict(a), paths)
                if paths:
                    cutoff = paths[0]['score']
                    self.assertEqual(predict(a,cutoff), [t for t in paths if t['score']>=cutoff])
            self.assertRaises(ValueError, predict, a[:-1])
            self.assertRaises(ValueError, predict, np.full_like(a,np.nan))
            almost = np.full_like(a, .1)
            almost[0,0] = np.nextafter(almost[0,0], np.float32(1))
            with self.assertRaises(UnusableImage) as caught:
                predict(almost)
            self.assertEqual(caught.exception.reason, 'near_constant')
            self.assertRaises(ValueError, predict, a,float('nan'))
            self.assertRaises(ValueError, load, self.root, dict(meta,spacing=3.))
            (self.root/'model.npz').write_bytes(b'changed')
            self.assertRaisesRegex(ValueError, 'checksum',load,self.root,meta)
            # Whole-sample moves during installation preserve image links, fits and undo.
            sample = self.sample
            sample.real = sample.real.rename(self.root/'specimen')
            sample.data = sample.real/'data'
            self.assertEqual(self.open(kind), state)
            self.assertFalse(self.send('undo')['fields'][1]['labels'])
            self.assertEqual(self.send('redo')['fields'],state['fields'])

    def test_raw_filter_replay(self):
        self.check_replay('raw','filter')

    def test_denoised_cnn_replay(self):
        self.check_replay('denoised','cnn')

    def test_yolo_replay_and_missing_backbone(self):
        # Gradients, dense predictions, NPZ serialization and frozen predictions
        # all run on CPU without requiring a pretrained checkpoint or download.
        train = filament_yolo.train
        with patch.object(filament_yolo,'availability',return_value=(False,'missing backbone')):
            self.assertEqual(self.open()['yolo_fit_issue'],'missing backbone')
            def quick_fit(frame,labels,*,device):
                self.assertEqual(device,'cpu')
                self.assertEqual([t['kind'] for t in labels],['keep','junk'])
                return train(frame,labels,device=device,steps=10,pretrained=False)
            with patch.object(filament_yolo,'train',side_effect=quick_fit) as fit:
                self.check_replay('raw','yolo')
            fit.assert_called_once()
            self.assertIsNone(self.s.state()['yolo_fit_issue'])
            self.assertEqual(self.s.export()['method'],'yolo')
            key = self.s.model['key']
            self.assertNotEqual(key,self.s.fit.key(self.s.current['trained'],method='cnn'))
            checkpoint = self.s.fit.cache/key/'weights.npz'
            checkpoint.write_bytes(b'corrupt')
            self.assertRaisesRegex(ValueError,'checksum',self.s.fit.load,key)

    def test_preview_is_ephemeral_and_full_fit_matches_reference(self):
        self.open()
        train,trace = filament_yolo.train,filament_fit.trace
        started,finish_training,tracing,finish_tracing = (Event() for _ in range(4))
        def quick_fit(frame,labels,**kwargs):
            if len(labels)==2 and not kwargs.get('previous'):
                started.set()
                self.assertTrue(finish_training.wait(15))
            return train(frame,labels,steps=3,pretrained=False,**kwargs)
        def wait_for_last(*args):
            if delayed_trace.call_count==3:  # provisional, full visible, then full training field
                tracing.set()
                self.assertTrue(finish_tracing.wait(15))
            return trace(*args)
        with (patch.dict(os.environ,LIVE_PICKER_INCREMENTAL='0',LIVE_PICKER_TWO_STAGE='1'),
              patch.object(filament_yolo,'train',side_effect=quick_fit)):
            self.send('label',field=0,kind='keep',points=self.line)
            self.send('refit')
            self.send('threshold',threshold=0.)
            before = self.send('label',field=0,kind='junk',points=[[14,12],[100,12]])
            journal = self.s.journal.read_bytes()
            previous = self.s.model
            parent = dict(key=previous['key'],sha256=previous['weights_sha256'],count=1)
            legacy_key = self.s.fit.key(self.s.current['labels'][0],'yolo',update=parent)
            legacy = self.s.fit.cache/legacy_key
            legacy.mkdir()
            # A short fit from an earlier release may already be present.
            # Interactive updates must neither load it nor overwrite it.
            (legacy/'result.json').write_bytes(b'untouched')
            event = dict(version=self.s.version,action='refit',field=1)
            with patch.object(filament_fit,'trace',side_effect=wait_for_last) as delayed_trace:
                try:
                    busy = self.coordinator.submit(self.s.edit,event,self.trainer,self.coordinator).result()
                    self.assertEqual(busy['progress']['stage'],'training')
                    self.assertTrue(started.wait(15))
                    provisional = self.coordinator.submit(self.s.state).result()
                    def poll(view):
                        return self.coordinator.submit(self.s.state,view['poll_cursor']).result()
                    delta = poll(busy)
                    self.assertNotIn('fields',delta)
                    self.assertEqual(delta['base_cursor'],busy['poll_cursor'])
                    self.assertEqual(delta['poll_cursor'],provisional['poll_cursor'])
                    [(i,change)] = delta['field_updates']
                    self.assertEqual(i,1)
                    self.assertEqual(dict(busy['fields'][i],**change),provisional['fields'][i])
                    self.assertEqual(poll(provisional)['field_updates'],[])
                    self.assertEqual(self.coordinator.submit(self.s.state,'stale').result(),provisional)
                    self.assertEqual(provisional['progress']['stage'],'provisional')
                    self.assertEqual(provisional['fields'][1]['preview_kind'],'provisional')
                    self.assertTrue(provisional['fields'][1]['predicted'])
                    self.assertTrue(provisional['busy'] and provisional['pending'])
                    self.assertFalse(provisional['can_save_model'])
                    self.assertEqual(provisional['key'],before['key'])
                    self.assertRaisesRegex(ValueError,'finish',self.freeze,self.root)
                    self.assertRaisesRegex(ValueError,'finish',self.s.export)
                    self.assertRaisesRegex(ValueError,'finish',self.send,'undo')
                    finish_training.set()
                    self.assertTrue(tracing.wait(15))
                    partial = self.coordinator.submit(self.s.state).result()
                    # Clients can miss a poll without losing a full replacement
                    # or showing the superseded provisional paths.
                    for base in (busy,provisional):
                        [(i,change)] = poll(base)['field_updates']
                        self.assertEqual(dict(base['fields'][i],**change),partial['fields'][i])
                    self.assertEqual(partial['progress'],dict(stage='scoring',field=1,ready=1,total=2))
                    self.assertEqual([f['preview_kind'] for f in partial['fields']],[None,'full'])
                    self.assertEqual(provisional['fields'][1]['preview_kind'],'provisional')
                    self.assertEqual(journal,self.s.journal.read_bytes())
                finally:
                    finish_training.set()
                    finish_tracing.set()
                self.trainer.submit(lambda:None).result()
                final = self.coordinator.submit(self.s.state).result()
                self.assertEqual(poll(partial),final)
            self.assertIsNone(final['error'])
            self.assertFalse(final['pending'] or final['busy'])
            self.assertNotIn('progress',final)
            self.assertNotIn('update',self.s.current)
            self.assertEqual(final['version'],before['version']+1)
            self.assertEqual(partial['fields'][1]['predicted'],final['fields'][1]['predicted'])
            self.assertEqual([p.name for p in legacy.iterdir()],['result.json'])
            self.assertEqual((legacy/'result.json').read_bytes(),b'untouched')
            self.assertEqual(self.s.fit.load(previous['key']),previous)
            self.assertRaisesRegex(ValueError,'changed',self.freeze,self.root,version=before['version'])
            expected = self.s.fit.fit(self.s.current['trained'],method='yolo',force=True)
            for key in ('key','weights_sha256','levels','predictions'):
                self.assertEqual(expected[key],self.s.model[key])

    def test_append_history_validates_prefix_and_snapshot_precision(self):
        self.open()
        train = filament_yolo.train
        def quick_fit(frame,labels,**kwargs):
            return train(frame,labels,steps=3,pretrained=False,**kwargs)
        with (patch.dict(os.environ,LIVE_PICKER_INCREMENTAL='1',LIVE_PICKER_TWO_STAGE='0'),
              patch.object(filament_yolo,'availability',return_value=(True,'')),
              patch.object(self.s.fit,'_preview',wraps=self.s.fit._preview) as preview,
              patch.object(filament_yolo,'train',side_effect=quick_fit)):
            self.send('label',field=0,kind='keep',points=self.line)
            first = self.send('refit')
            self.assertFalse(self.s.model['training']['incremental'])
            for index,kind in enumerate(('junk','keep')):
                state = self.send('label',field=0,kind=kind,points=[[15,12+50*index],[102,16+50*index]])
                self.assertIsNone(state['yolo_fit_issue'])
                state = self.send('refit')
                self.assertFalse(self.s.model['training']['incremental'])
                preview.assert_not_called()
                self.assertNotIn('update',self.s.current)
                self.assertFalse(state['pending'])
                self.assertRaisesRegex(ValueError,'pending',self.send,'refit')
            update = dict(key=first['key'],count=1,sha256=self.s.fit.load(first['key'])['weights_sha256'])
            labels = self.s.current['trained']
            self.assertEqual(self.s.fit.key(labels,'yolo'),state['key'])
            self.assertNotEqual(self.s.fit.key(labels,'yolo',update=update,mixed=True),state['key'])
            self.assertNotEqual(self.s.fit.key(labels,'yolo',update=update,fused=True),state['key'])
            for wrong, parent in ((labels[::-1],update),(labels,dict(update,sha256='0'*64))):
                with self.assertRaisesRegex(ValueError,'continue'):
                    self.s.fit.fit(wrong,method='yolo',update=parent,force=True)
            # Editing a previously taught trace must drop the old gradient history.
            self.send('label',field=0,id=labels[0]['id'],kind='keep',points=[[18,40],[80,41]])
            self.send('refit')
            self.assertNotIn('update',self.s.current)
            self.assertFalse(self.s.model['training']['incremental'])
            self.send('undo')
            self.assertEqual(self.send('undo')['key'],state['key'])
        with patch.dict(os.environ,LIVE_PICKER_INCREMENTAL='0',LIVE_PICKER_MIXED_INFERENCE='1'):
            reopened = self.open()
            self.assertNotEqual(first['key'],reopened['key'])
            self.assertEqual(reopened['fields'],state['fields'])
            self.assertFalse(reopened['pending'])
            meta = self.freeze(self.root)
            self.assertFalse(meta['mixed'])
            self.assertRaisesRegex(ValueError,'settings',load,self.root,dict(meta,mixed=True))
            predict = load(self.root,meta)
            with patch.object(filament_yolo,'outputs',wraps=filament_yolo.outputs) as outputs:
                self.assertEqual(predict(np.load(self.s.folder/'1.npy')),state['fields'][1]['predicted'])
                self.assertFalse(outputs.call_args.kwargs['mixed'])

    def test_frozen_join_replays_and_keys_rejections_by_uid_and_pixels(self):
        self.open()
        self.send('label',field=0,kind='keep',points=self.line)
        self.send('label',field=1,kind='junk',points=[[70,27],[70,55]])
        raw = [dict(id=f'path-{j}',score=.9,points=[[x,40.] for x in range(start,start+49,4)])
               for j,start in enumerate((8,84))]
        ridge = Ridge(np.full((96,144),3.),np.zeros((96,144)),1,8.)
        train = filament_yolo.train
        with (patch.object(filament_yolo,'train',side_effect=lambda f,l,**kw:
                    train(f,l,steps=3,pretrained=False,**kw)),
              patch.object(filament_yolo,'ridge',return_value=ridge),
              patch('filament_fit.trace',return_value=raw),
              patch('filament_production.trace',return_value=raw)):
            self.send('refit')
            self.send('min_length',min_length_A=160.)
            state = self.send('join',join=dict(enabled=True,max_gap=6.,stiffness=1.5))
            expected, rejected = [f['predicted'] for f in state['fields']]
            self.assertEqual(len(expected),1)
            self.assertTrue(expected[0]['bridges'])
            self.assertFalse(rejected)
            packet = self.send('remove',field=1,id=state['fields'][1]['labels'][0]['id'],compact=True)
            [(i,change)] = packet['field_updates']
            self.assertEqual(i,1)
            self.assertEqual(change['predicted'],expected)
            self.assertEqual(change['metrics']['pred_traces'],1)
            self.assertEqual(dict(state['fields'][i],**change),self.s.state()['fields'][i])
            self.assertEqual(self.send('undo')['fields'],state['fields'])
            meta = self.freeze(self.root)
            self.assertEqual(meta['join'],state['join'])
            self.assertRaisesRegex(ValueError,'settings',load,self.root,dict(meta,join={'enabled':False}))
            self.assertRaisesRegex(ValueError,'rejected paths',self.send,'join',join=dict(ignore_rejections='true'))
            clean = self.send('join',join=dict(state['join'],ignore_rejections=True))
            self.assertEqual(clean['key'],state['key'])
            self.assertEqual(clean['fields'][1]['predicted'],expected)
            self.assertEqual((state['summary']['pred_traces'],clean['summary']['pred_traces']),(0,1))
            self.assertEqual(clean['fields'][1]['labels'],state['fields'][1]['labels'])
            folder = self.root/'clean'
            folder.mkdir()
            clean_meta = self.freeze(folder)
            with np.load(folder/'model.npz') as archive:
                self.assertEqual(json.loads(archive['blocked'].item()),{})
            self.assertEqual(self.send('undo')['fields'][1]['predicted'],rejected)
            self.send('join',join=dict(enabled=False))
            predict = load(self.root,meta)
            a,b = [np.load(self.sample.data/row['raw']) for row in self.sample.rows]
            one,two = [row['uid'] for row in self.sample.rows]
            self.assertEqual(load(folder,clean_meta)(b,exposure_uid=two),expected)
            self.assertEqual(predict(b,exposure_uid=two),rejected)
            self.assertEqual(predict(a,exposure_uid=one),expected)
            self.assertEqual(predict(a,exposure_uid=two),expected)
            self.assertEqual(predict(b,exposure_uid=one),expected)
            # RELION needs the fitted bridge tangent at each centre.
            linked, = load(self.root,meta,keep_curve=True)(a,exposure_uid=one)
            self.assertEqual(linked['points'],expected[0]['points'])
            self.assertTrue(np.allclose(linked['curve'][:,1],40))

    def test_never_launch_pending_stale_or_untrained(self):
        self.open()
        self.send('label',field=1,kind='keep',points=self.line)
        self.assertRaises(ValueError, self.send, 'refit', method='cnn')
        self.send('label',field=0,kind='keep',points=self.line)
        save_legacy_fit(self.s,'filter')
        fit = self.s.state()
        self.assertRaises(ValueError,self.freeze,self.root,version=fit['version']-1)
        self.assertRaises(ValueError,self.freeze,self.root,model_id='stale')
        self.send('label',field=0,kind='junk',points=[[12,14],[44,14]])
        self.assertRaises(ValueError,self.freeze,self.root)
        self.assertFalse((self.root/'model.npz').exists())
        self.send('undo')
        self.freeze(self.root)
        self.assertRaises(FileExistsError,self.freeze,self.root)

    def test_training_picks_freeze_only_fitted_centres_on_original_detector(self):
        self.open('denoised')
        native = [2*n+1 for n in self.s.shape]  # Incomplete edge bins.
        images = [dict(r,native_shape=native,native_psize_A=1.) for r in self.sample.rows]
        manifest = dict(images=images[::-1],bin=2)
        blank = dict(identity=self.s.identity,version=self.s.version,model_id=self.s.model['key'])
        self.assertIsNone(training_picks(self.s,blank,manifest))
        self.send('label',field=0,kind='keep',points=self.line)
        self.send('label',field=0,kind='junk',points=[[12,14],[44,14]])
        self.send('label',field=0,kind='keep',points=[[20,22],[24,22]])
        save_legacy_fit(self.s,'filter')
        self.send('label',field=1,kind='keep',points=self.line)
        self.send('threshold',threshold=1.)
        self.send('min_length',min_length_A=10000.)
        model = self.freeze(self.root)
        result = training_picks(self.s, model, manifest)
        stored = json.dumps(result, allow_nan=False)
        self.assertEqual(result['manifest'],manifest)
        event, = json.loads(stored)['events']
        self.assertEqual(event['uid'],images[0]['uid'])
        traces = [t for t in self.s.current['trained'] if t['kind']=='keep']
        points = np.concatenate([t['points'] for t in traces])
        expected = ((points+.5)*2-.5)/np.array(native[::-1])
        np.testing.assert_array_equal(event['xy'],expected.astype(np.float32))
        self.assertEqual(event['scores'],[1.]*len(points))
        tracks = set()
        columns = event_columns(event,tracks)
        self.assertEqual(len(tracks),2)
        np.testing.assert_array_equal(columns['filament/inter_box_dist_A'],8.)
        np.testing.assert_array_equal(columns['filament/position_A'][-2:],[8.,16.])
        for rows in ([images[1]], [images[0]]*2):
            self.assertRaises(ValueError,training_picks,self.s,model,dict(manifest,images=rows))
        self.assertRaises(ValueError,training_picks,self.s,dict(model,model_id='stale'),manifest)
        self.send('label',field=0,kind='keep',points=[[30,27],[65,27]])
        self.assertRaisesRegex(ValueError,'changed',training_picks,self.s,model,manifest)
        self.assertRaisesRegex(ValueError,'Fit the latest',training_picks,self.s,
                               dict(model,version=self.s.version),manifest)
        manifest['images'].clear()
        self.assertEqual(json.dumps(result, allow_nan=False), stored)

    def test_length_filter_uses_smoothed_centres_and_replays_frozen_floor(self):
        self.open()
        self.send('label',field=0,kind='keep',points=self.line)
        save_legacy_fit(self.s,'filter')
        all_paths = self.send('threshold',threshold=0.)['fields'][1]['predicted']
        self.assertTrue(all_paths)
        lengths = [arc_length_A(p['points'],2.,8.) for p in all_paths]
        self.assertEqual(lengths,[p['length_A'] for p in all_paths])
        image = np.load(self.sample.data/'1-raw.npy')
        floor = max(lengths)
        with patch('filament_session.smooth_prediction',side_effect=AssertionError('Repeated smoothing')):
            at = self.send('min_length',min_length_A=floor)
            self.assertEqual(at['fields'][1]['predicted'],[t for t in all_paths if t['length_A']>=floor])
            self.assertEqual(at['summary']['pred_traces'],len(at['fields'][1]['predicted']))
            hidden = self.send('min_length',min_length_A=floor+.0001)
        self.assertFalse(hidden['fields'][1]['predicted'])
        self.assertEqual(hidden['summary']['pred_segments'],0)
        meta = self.freeze(self.root)
        self.assertEqual(meta['min_length_A'],floor+.0001)
        self.send('undo')
        self.assertEqual(load(self.root,meta)(image),[])
        self.assertRaises(ValueError,load,self.root,dict(meta,min_length_A=0.))

        # Legacy snapshots carry no minimum length in the archive or run metadata.
        path = self.root/'model.npz'
        with np.load(path,allow_pickle=False) as f:
            payload = dict(f)
        legacy = json.loads(payload.pop('metadata').item())
        legacy.pop('min_length_A')
        np.savez(path,metadata=json.dumps(legacy),**payload)
        legacy['sha256'] = sha256(path.read_bytes()).hexdigest()
        self.assertEqual(load(self.root,legacy)(image),all_paths)

    def test_reopen_never_silently_changes_input_or_scale(self):
        self.open()
        state = self.send('label',field=0,kind='keep',points=self.line)
        journal = self.s.journal.read_bytes()
        self.assertRaises(ValueError,self.open,'denoised')
        self.assertRaises(ValueError,self.open,spacing=7.)
        self.assertRaises(ValueError,self.open,diameter=float('nan'))
        self.assertEqual(self.open(),state)
        np.save(self.sample.data/'0-raw.npy', example(51)[0])
        self.assertRaises(ValueError,self.open)
        self.assertEqual(self.s.journal.read_bytes(),journal)


if __name__ == '__main__':
    unittest.main()
