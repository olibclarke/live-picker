# SPDX-License-Identifier: AGPL-3.0-only
"""YOLO session contracts with a blocking stand-in and no optional dependencies."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from http.client import HTTPConnection
import json
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from sample_app import SampleHandler
from teach_app import Handler
from teach_session import Source, TeachingRoom


class SessionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        rng = np.random.default_rng(3)
        self.raw = [rng.standard_normal((80,96),dtype=np.float32) for _ in range(4)]
        self.mask = Mock(return_value=None)
        self.source = Source('demo','Test',4.,12.,
            {i:dict(id=i,training=i<2,width=96,height=80) for i in range(4)},[],
            'identity',self.root/'journal.json',self.raw.__getitem__,None,
            self.mask,default_input='raw',alternate=lambda i:-self.raw[i])
        self.entered,self.release = Event(),Event()
        self.release.set()
        self.calls = []
        self.nets = {}
        self.module = SimpleNamespace(availability=Mock(return_value=(True,'')),DEFAULT_THRESHOLD=.43,
            YoloEngine=Mock(side_effect=lambda device, *, managed:SimpleNamespace(
                get_model=self.nets.get,score=self.predict)))
        stub=patch.dict(sys.modules,{'teach_yolo':self.module})
        stub.start()
        self.addCleanup(stub.stop)
        self.room = TeachingRoom(studies=False)
        self.room.register(self.source)
        self.session = self.room.get('demo')
        self.edit('add',kind='positive',field=0,x=40.,y=50.)
        self.pool=ThreadPoolExecutor(1)
        self.http=ThreadPoolExecutor(3)
        self.trainer=ThreadPoolExecutor(1)
        self.addCleanup(self.trainer.shutdown)
        self.addCleanup(self.pool.shutdown)
        self.addCleanup(self.http.shutdown)
        self.addCleanup(self.release.set)

    def predict(self,images,marks,field,diameter,*,strokes):
        self.calls.append((images,marks,field,diameter,strokes))
        self.entered.set()
        self.assertTrue(self.release.wait(timeout=8))
        mid=f'model{len(self.calls)}'
        self.nets[mid]=object()
        positives=sum(m['kind']=='positive' for m in marks)
        info=dict(model_id=mid,positives=positives,negatives=len(marks)-positives,
                  strokes=len(strokes),fields=len({m['field'] for m in marks+strokes}),
                  fit_seconds=.01,score_seconds=.02,steps=160,new_steps=160)
        return [dict(x=3.75,y=2.125,score=.63)],info

    def request(self,**kwargs):
        result=dict(sample='demo',version=self.session.version,field=2,engine='C')
        result.update(kwargs)
        return result

    def edit(self,op,**kwargs):
        return self.session.edit(self.request(op=op,**kwargs))

    def test_training_output_roundtrips_imports_and_guards_frozen_revision(self):
        import sample_hub
        import teach_import
        import yolo_production
        # The source order differs from the editable gallery. UID precision
        # matters because neighbouring 64-bit IDs alias as floating point.
        ids = [str(2**63+i) for i in range(3)]
        for i, uid in enumerate(ids):
            self.source.fields[i]['uid'] = uid
        items = [dict(uid=ids[i],file=f'{i}.mrc',idx=i,shape=[80,96],native_shape=[161,193],
                      psize_A=4.,native_psize_A=2.,refs=[[.1,.2]]) for i in (2,1,0)]
        manifest = dict(version=1,project='P1',job='J2',group='exposures',bin=2,images=items)
        x, y = teach_import._centre(items[1],2,.123,.456)
        self.edit('add',field=1,x=x,y=y,kind='positive')
        self.edit('add',field=1,x=0,y=0,kind='positive')
        self.edit('add',field=1,x=69,y=28,kind='negative')
        def fitted(n):
            return dict(identity=self.source.identity,version=self.session.version,
                        labels_sha256=self.session.label_digest('C'),positives=n)
        model = fitted(3)
        labels = yolo_production.training_picks(self.session,model,manifest)
        cfg, record = dict(project='P1'), {}
        sample_hub.freeze_training(self.root,cfg,record,labels)
        self.assertEqual(record['training_picks'],3)
        self.edit('reset')
        with self.assertRaisesRegex(ValueError,'changed'):
            yolo_production.training_picks(self.session,model,manifest)
        self.assertIsNone(yolo_production.training_picks(self.session,fitted(0),manifest))
        saved = sample_hub.frozen_training(self.root,cfg)
        self.assertEqual(saved['rows'],[1,0,0])
        self.assertEqual([row['uid'] for row in saved['manifest']['images']],[ids[1],ids[0]])
        self.assertNotIn('refs',saved['manifest']['images'][0])
        np.testing.assert_allclose(saved['xy'],[[79.5/193,99.5/161],[.123,.456],[0,0]])
        (self.root/'training.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'changed'):
            sample_hub.frozen_training(self.root,cfg)
        self.assertIsNone(sample_hub.frozen_training(self.root,{}))

    def test_state_and_selection(self):
        state=self.session.state()
        self.assertTrue(state['yolo_available'])
        self.assertEqual(state['thresholds']['C'],.43)
        for options in (dict(highpass=True),dict(pu_count=50),dict(input='bogus'),dict(field=6),
                        dict(ranking='invalid')):
            with self.assertRaises(ValueError):
                self.session.score(self.request(**options))
        self.module.availability.return_value=(False,'Set up YOLO first')
        self.assertEqual(self.session.state()['yolo_reason'],'Set up YOLO first')
        with self.assertRaisesRegex(ValueError,'Set up YOLO'):
            self.session.score(self.request(input='denoised'))
        self.assertEqual(self.session.model_input,'raw')
        self.module.YoloEngine.assert_not_called()
        self.edit('reset')
        with self.assertRaisesRegex(ValueError,'centre'):
            self.session.score(self.request())

    def test_switch_order_only_changes_returned_scores_and_active_preview(self):
        def combined(*args,ranking,**kwargs):
            self.assertEqual(ranking,'combined')
            picks,info=self.predict(*args,**kwargs)
            return [dict(picks[0],combined=.34)],dict(info,ranking='J',ranking_id='abc')
        self.session.engines['C']=SimpleNamespace(score=combined,get_model=self.nets.get,
                                                  get_ranker=lambda *_:object())
        before=self.session.score(self.request(ranking='combined'))
        plain=self.session.score(self.request())
        self.assertNotIn('combined',plain['picks'][0])
        self.assertIsNone(self.session.preview_yolo['ranking_id'])
        again=self.session.score(self.request(ranking='combined'))
        self.assertEqual(before['picks'],again['picks'])
        self.assertEqual(self.session.preview_yolo['ranking_id'],'abc')
        self.assertEqual(len(self.calls),1)

    def test_fields_annotations_cache_and_input(self):
        self.session.inputs(3,'A')
        self.mask.assert_not_called()
        self.edit('region',field=1,x0=4,y0=3,x1=56,y1=50)
        self.edit('finish',index=0)
        first=self.session.score(self.request())
        self.assertEqual(set(self.calls[-1][0]),{0,2})
        self.assertEqual(self.session.active_regions('C'),[])
        self.assertEqual(first['picks'],[dict(x=3.75,y=2.125,score=.63)])
        self.assertEqual(self.session.preview_yolo['model_id'],'model1')
        self.assertEqual(self.session.preview_yolo['diameter'],48.)
        self.assertEqual(self.session.preview_yolo['default_threshold'],.43)
        self.mask.assert_called_once_with(0)
        self.assertEqual(self.session.preview_yolo['junk_fields'],0)
        self.edit('stroke',field=1,radius=3.,points=[[2.,3.],[50.,48.]])
        self.assertIsNone(self.session.preview_yolo)
        self.edit('add',field=0,kind='negative',x=10.,y=12.)
        second=self.session.score(self.request())
        images,marks,field,diameter,strokes=self.calls[-1]
        self.assertEqual((field,diameter),(2,12.))
        self.assertEqual(set(images),{0,1,2})
        self.assertEqual(len(strokes),1)
        self.assertEqual(len(marks),2)
        self.assertEqual(second['info']['negatives'],1)
        self.assertEqual(second['info']['fields'],2)
        self.assertIsNot(marks[0],self.session.marks[0])
        self.assertIsNot(strokes[0]['points'],self.session.strokes[0]['points'])
        self.assertEqual(self.mask.call_args_list,[call(0),call(1)])
        self.edit('undo')
        self.edit('undo')
        restored=self.session.score(self.request())
        self.assertTrue(restored['info']['cached'])
        self.assertEqual(restored['info']['new_steps'],0)
        self.assertEqual(self.session.preview_yolo['version'],self.session.version)
        self.assertEqual(self.session.preview_yolo['model_id'],'model1')
        del self.nets['model1']
        self.assertFalse(self.session.score(self.request())['info']['cached'])
        self.assertEqual(self.session.preview_yolo['model_id'],'model3')
        self.session.score(self.request(input='denoised'))
        self.assertEqual(self.module.YoloEngine.call_count,2)
        np.testing.assert_array_equal(self.calls[-1][0][2],-self.raw[2])
        self.edit('diameter',field=0,diameter_A=56.)
        self.session.score(self.request(input='denoised'))
        self.assertEqual(self.calls[-1][3],14.)

    def test_provisional_review_cannot_be_saved_or_exported(self):
        drafts=[dict(x=75.,y=21.,score=.8),dict(x=18.,y=20.,score=.7)]
        def run(images,marks,field,diameter,*,cancel,provisional,**kw):
            if not provisional:
                return self.predict(images,marks,field,diameter,**kw)
            return drafts,dict(provisional=True,trained=False,model_id='draft',positives=2)
        self.session.engines['C']=SimpleNamespace(score=run,get_model=self.nets.get,two_stage=True)
        self.session.score(self.request())
        self.edit('add',field=1,x=60.,y=60.,kind='positive')
        req=self.request(field=0,provisional=True)
        response=self.room.http_score(req,self.pool,self.trainer)
        self.assertTrue(response['info']['provisional'])
        self.assertIsNone(self.session.preview_yolo)
        self.assertFalse(self.session.state()['can_save_model'])
        with self.assertRaisesRegex(ValueError,'preview the current'):
            self.edit('save_model',model_id='draft',input='raw')
        from yolo_production import reviewed_model
        with self.assertRaisesRegex(ValueError,'Review the current'):
            reviewed_model(self.session,version=self.session.version,input_kind='raw',model_id='draft')
        self.room.http_score(dict(req,provisional=False),self.pool,self.trainer)
        self.assertEqual(self.session.preview_yolo['model_id'],'model2')
        args=dict(field=0,model_id='draft',input='raw',indices=[0,1])
        with self.assertRaisesRegex(ValueError,'expired'):
            self.edit('accept',**args)
        self.edit('accept',provisional=True,**args)
        self.assertEqual([m['x'] for m in self.session.marks[-2:]],[75.,18.])

    def test_new_edit_cancels_inflight_fit(self):
        seen=[]
        def run(images,marks,field,diameter,*,cancel,provisional,**kw):
            seen.append(cancel)
            return self.predict(images,marks,field,diameter,**kw)
        self.session.engines['C']=SimpleNamespace(score=run,get_model=self.nets.get,two_stage=True)
        self.release.clear()
        job=self.http.submit(self.room.http_score,self.request(),self.pool,self.trainer)
        self.assertTrue(self.entered.wait(5))
        self.assertFalse(seen[0].is_set())
        self.pool.submit(self.edit,'add',field=1,x=60.,y=60.,kind='positive').result(5)
        self.assertTrue(seen[0].is_set())
        self.release.set()
        with self.assertRaisesRegex(ValueError,'superseded'):
            job.result(5)
        self.assertIsNone(self.session.preview_yolo)

    def test_progress_drafts_are_reviewable_but_never_published(self):
        def run(images,marks,field,diameter,*,progress,**kw):
            interested,send=progress
            self.entered.set()
            for step in (80,120):
                self.assertTrue(interested.wait(4))
                interested.clear()
                send(([dict(x=float(step)/2,y=23.,score=.8),dict(x=15.,y=34.,score=.7)],dict(
                    provisional=True,trained=False,model_id=f'draft-{step}',steps=step,total_steps=160)))
            return self.predict(images,marks,field,diameter,**kw)
        self.session.engines['C']=SimpleNamespace(score=run,get_model=self.nets.get,live_previews=True)
        self.release.clear()
        req=self.request(field=0,progress_id='active')
        poll=dict(engine='progress',progress_id='active')
        job=self.http.submit(self.room.http_score,req,self.pool,self.trainer)
        self.assertTrue(self.entered.wait(4))
        self.assertEqual(self.room.http_score(dict(poll,progress_id='stale'),self.pool),{})
        for step in (80,120):
            draft=self.room.http_score(poll,self.pool)
            self.assertEqual(draft['field'],0)
            self.assertEqual(draft['info']['steps'],step)
            self.assertIsNone(self.session.preview_yolo)
            self.assertFalse(self.session.scores)
        self.release.set()
        final=job.result(5)
        self.assertEqual(final['info']['model_id'],'model1')
        self.assertEqual(self.session.preview_yolo['model_id'],'model1')
        self.assertEqual(self.room.http_score(poll,self.pool),{})
        args=dict(field=0,input='raw',indices=[0,1],provisional=True)
        with self.assertRaisesRegex(ValueError,'expired'):
            self.edit('accept',model_id='draft-forged',**args)
        self.edit('accept',model_id='draft-80',**args)
        self.assertEqual(self.session.marks[-2]['x'],40.)
        self.assertEqual(self.session.marks[-2]['y'],23.)

    def test_progress_discards_stale_results_without_locking_the_edit_queue(self):
        def run(images,marks,field,diameter,*,progress,**kw):
            interested,send=progress
            self.entered.set()
            self.assertTrue(interested.wait(4))
            self.assertTrue(proceed.wait(4))
            send(([],dict(provisional=True,trained=False,model_id='draft')))
            return self.predict(images,marks,field,diameter,**kw)
        proceed=Event()
        self.addCleanup(proceed.set)
        self.session.engines['C']=SimpleNamespace(score=run,get_model=self.nets.get,live_previews=True)
        self.release.clear()
        req=self.request(progress_id='active')
        job=self.http.submit(self.room.http_score,req,self.pool,self.trainer)
        self.assertTrue(self.entered.wait(4))
        poll=self.http.submit(self.room.http_score,dict(engine='progress',progress_id='active'),self.pool)
        self.pool.submit(self.edit,'add',field=0,x=15.,y=23.,kind='positive').result(4)
        proceed.set()
        with self.assertRaisesRegex(ValueError,'superseded'):
            poll.result(4)
        self.release.set()
        with self.assertRaisesRegex(ValueError,'superseded'):
            job.result(4)
        self.assertFalse(self.session.proposals)
        self.assertIsNone(self.session.preview_yolo)

    def test_no_mask_source(self):
        self.session.source.mask=None
        self.session.score(self.request())
        self.mask.assert_not_called()
        self.assertEqual(self.session.masks,{})
        self.assertEqual(self.session.preview_yolo['junk_pixels'],0)

    def test_training_mask_snapshot_excludes_test_and_region_only_fields(self):
        masks={i:plane>1.3 for i,plane in enumerate(self.raw)}
        self.mask.side_effect=masks.__getitem__
        seen=[]
        def predict(*args,strokes,masks):
            seen.append(masks)
            result,info=self.predict(*args,strokes=strokes)
            return result,dict(info,junk_fields=len(masks),
                               junk_pixels=sum(int(a.sum()) for a in masks.values()))
        self.module.YoloEngine.side_effect=lambda device, *, managed:SimpleNamespace(
            get_model=self.nets.get,score=predict)
        self.edit('region',field=1,x0=4,y0=3,x1=56,y1=50)
        self.edit('finish',index=0)
        # Populate the U-Net mask cache. Its complete rectangle doesn't
        # constitute a YOLO label, so that mask must stay out of this fit.
        self.session.inputs(2,'B')
        self.room.http_score(self.request(field=3),self.pool,self.trainer)
        self.assertEqual(set(seen[0]),{0})
        self.assertIsNot(seen[0],self.session.masks)
        np.testing.assert_array_equal(seen[0][0],masks[0])
        self.assertEqual(self.session.preview_yolo['junk_fields'],1)
        self.edit('stroke',field=1,radius=3.,points=[[2.,3.],[50.,48.]])
        result=self.session.score(self.request(field=2))
        self.assertEqual(set(seen[0]),{0})
        self.assertEqual(set(seen[1]),{0,1})
        self.assertEqual(self.mask.call_args_list,[call(0),call(1)])
        self.assertEqual(result['info']['negatives'],0)
        self.assertEqual(self.session.preview_yolo['junk_fields'],2)
        self.assertEqual(self.session.preview_yolo['junk_pixels'],int(masks[0].sum()+masks[1].sum()))
        self.edit('undo')
        self.assertTrue(self.session.score(self.request(field=3))['info']['cached'])
        self.assertEqual(self.session.preview_yolo['junk_fields'],1)

    def test_predictions_reuse_one_worker_across_http_calls(self):
        from threading import get_ident
        expected=self.trainer.submit(get_ident).result()
        threads=[]
        def record(*args,**kwargs):
            threads.append(get_ident())
            return self.predict(*args,**kwargs)
        self.module.YoloEngine.side_effect=lambda device, *, managed:SimpleNamespace(
            get_model=self.nets.get,score=record)
        for i in (2,3):
            self.room.http_score(self.request(field=i),self.pool,self.trainer)
        self.assertEqual(threads,[expected,expected])
        self.assertNotEqual(expected,get_ident())

    def test_duplicate_concurrent_request_shares_completed_fit(self):
        self.release.clear()
        requests=[self.http.submit(self.room.http_score,self.request(),self.pool) for _ in range(2)]
        self.assertTrue(self.entered.wait(3))
        self.release.set()
        results=[f.result(timeout=3) for f in requests]
        self.assertEqual(sorted(r['info']['cached'] for r in results),[False,True])
        self.assertEqual(len(self.calls),1)

    def test_switch_input_during_training(self):
        self.release.clear()
        old=self.http.submit(self.room.http_score,self.request(),self.pool)
        self.assertTrue(self.entered.wait(3))
        switched=Event()
        original=self.session.select_engine
        def signal(req):
            result=original(req)
            switched.set()
            return result
        with patch.object(self.session,'select_engine',signal):
            new=self.http.submit(self.room.http_score,self.request(input='denoised'),self.pool)
            self.assertTrue(switched.wait(3))
            self.release.set()
            with self.assertRaisesRegex(ValueError,'superseded'):
                old.result(timeout=3)
            self.assertEqual(new.result(timeout=3)['input'],'denoised')
        self.assertEqual(self.session.preview_yolo['input'],'denoised')
        self.assertEqual([k[0] for k in self.session.scores],['denoised'])

    def test_switch_sample_during_training(self):
        self.room.register(replace(self.source,name='next',path=self.root/'next.json'))
        self.release.clear()
        pending=self.http.submit(self.room.http_score,self.request(),self.pool)
        self.assertTrue(self.entered.wait(3))
        other=self.pool.submit(self.room.get,'next').result(timeout=3)
        self.release.set()
        with self.assertRaisesRegex(ValueError,'superseded'):
            pending.result(timeout=3)
        self.assertIsNone(self.session.preview_yolo)
        self.assertIsNone(other.preview_yolo)
        self.assertIs(self.room.current,other)

    def http_post(self,handler,path,request):
        # Private socket pair exercises real HTTP handlers with no bound port.
        server=SimpleNamespace(teaching=self.room,pool=self.pool,trainer=self.trainer,server_port=17777,
                               hub=self.room.hub)
        left,right=socket.socketpair()
        with left,right:
            left.settimeout(6)
            right.settimeout(6)
            client=HTTPConnection('127.0.0.1',server.server_port)
            client.sock=left
            try:
                client.request('POST',path,json.dumps(request).encode(),{
                    'Origin':'http://127.0.0.1:17777','Content-Type':'application/json'})
                handler(right,('127.0.0.1',0),server)
                with client.getresponse() as response:
                    return response.status,json.loads(response.read())
            finally:
                client.close()

    def async_http(self,handler):
        self.release.clear()
        pending=self.http.submit(self.http_post,handler,'/api/teach/score',self.request())
        self.assertTrue(self.entered.wait(3))
        req=self.request(op='add',field=1,kind='positive',x=22.,y=42.)
        status,data=self.http.submit(self.http_post,handler,'/api/teach/edit',req).result(timeout=3)
        self.assertEqual(status,200)
        self.assertEqual(len(data['marks']),2)
        self.assertEqual(len(self.calls[0][1]),1)
        self.release.set()
        status,error=pending.result(timeout=3)
        self.assertEqual(status,400)
        self.assertIn('superseded',error['error'])
        self.assertIsNone(self.session.preview_yolo)
        self.assertFalse(self.session.scores)
        status,data=self.http_post(handler,'/api/teach/score',self.request())
        self.assertEqual(status,200)
        self.assertEqual(data['info']['positives'],2)
        self.assertEqual(data['version'],self.session.version)

    def test_standalone_http_edit_during_training(self):
        self.async_http(Handler)

    def test_hub_http_edit_during_training(self):
        sample=SimpleNamespace(real=self.root/'demo',encoder='cnn')
        self.room.hub=SimpleNamespace(sample=sample,busy=False,filaments=None,training=lambda:False)
        self.room.owner=sample
        self.async_http(SampleHandler)
        self.room.hub.busy=True
        status,error=self.http_post(SampleHandler,'/api/teach/score',self.request())
        self.assertEqual(status,400)
        self.assertIn('Wait',error['error'])

    def similarity_preview(self,handler,field):
        if handler is SampleHandler:
            sample=SimpleNamespace(real=self.root/'demo',encoder='cnn')
            self.room.hub=SimpleNamespace(sample=sample,busy=False,filaments=None,training=lambda:False)
            self.room.owner=sample
        status,preview=self.http_post(handler,'/api/teach/score',self.request(field=field))
        self.assertEqual(status,200,preview)
        return self.request(field=field,input=preview['input'],model_id=preview['info']['model_id'],
                            source='raw',cutoff=.63,example=dict(field=0,x=40.,y=50.))

    def test_similarity_uses_requested_pixels_and_preserves_detector_order(self):
        # Only the raw planes contain the same object at the exemplar position.
        self.raw[1]=self.raw[0].copy()
        self.session.source.alternate=lambda i:self.raw[i] if i==0 else -self.raw[i]
        predict=self.predict
        def proposals(*args,**kwargs):
            _,info=predict(*args,**kwargs)
            return [dict(x=75.,y=19.,score=.9),dict(x=40.,y=50.,score=.63),
                    dict(x=11.,y=7.,score=.62)],info
        self.predict=proposals
        req=self.similarity_preview(Handler,1)
        before=self.session.state()
        journal=self.source.path.read_bytes()
        images=list(self.session.images.items())
        snapshot=self.session.review_snapshot
        scores=json.dumps(list(self.session.scores.values()))
        status,data=self.http_post(Handler,'/api/teach/similar',req)
        self.assertEqual(status,200,data)
        self.assertEqual({k:data[k] for k in ('field','version','model_id','cutoff','source')},
                         {k:req[k] for k in ('field','version','model_id','cutoff','source')})
        self.assertEqual(len(data['cc']),2)
        self.assertLess(data['cc'][0],.95)
        self.assertAlmostEqual(data['cc'][1],1.,places=5)
        status,other=self.http_post(Handler,'/api/teach/similar',dict(req,source='denoised'))
        self.assertEqual(status,200,other)
        self.assertEqual(other['source'],'denoised')
        self.assertLess(other['cc'][1],.95)
        status,empty=self.http_post(Handler,'/api/teach/similar',dict(req,cutoff=1.))
        self.assertEqual(status,200,empty)
        self.assertEqual(empty['cc'],[])
        self.assertEqual(self.session.state(),before)
        self.assertEqual(self.source.path.read_bytes(),journal)
        self.assertIs(self.session.review_snapshot,snapshot)
        self.assertEqual(self.session.model_input,'raw')
        self.assertEqual(list(self.session.images),[i for i,_ in images])
        for i,a in images:
            self.assertIs(self.session.images[i],a)
        self.assertEqual(json.dumps(list(self.session.scores.values())),scores)
        self.assertEqual(len(self.calls),1)

    def test_hub_similarity_respects_read_only_fields(self):
        req=self.similarity_preview(SampleHandler,2)
        test_example=dict(field=2,x=3.75,y=2.125)
        # A test image allows local inspection and a training example.
        for example in (test_example,req['example']):
            status,data=self.http_post(SampleHandler,'/api/teach/similar',dict(req,example=example))
            self.assertEqual(status,200,data)
            self.assertEqual(len(data['cc']),1)
            if example==test_example:
                self.assertAlmostEqual(data['cc'][0],1.,places=5)
        for field,example in ((2,dict(test_example,field=3)),(1,test_example)):
            other=self.similarity_preview(SampleHandler,field)
            status,error=self.http_post(SampleHandler,'/api/teach/similar',dict(other,example=example))
            self.assertEqual(status,400,error)
            self.assertIn('Test micrographs',error['error'])
        self.room.hub.busy=True
        status,error=self.http_post(SampleHandler,'/api/teach/similar',other)
        self.assertEqual(status,400,error)
        self.assertIn('Wait',error['error'])
        self.assertEqual(len(self.session.marks),1)

    def test_similarity_validates_frozen_preview_and_inputs(self):
        req=self.similarity_preview(Handler,1)
        for changes in (dict(field=0),dict(model_id='expired'),dict(input='denoised'),
                        dict(sample='other'),dict(version=req['version']-1),
                        dict(frozen_version=req['version']),dict(source='missing'),
                        dict(cutoff=True),dict(cutoff=-.01),dict(cutoff=1.1),
                        dict(example=None),dict(example=dict(field=0,x=96.,y=2.))):
            with self.subTest(changes=changes):
                status,error=self.http_post(Handler,'/api/teach/similar',dict(req,**changes))
                self.assertEqual(status,400,error)
        self.edit('add',kind='negative',field=1,x=22.,y=42.)
        updated=dict(req,version=self.session.version)
        frozen=dict(updated,frozen_version=req['version'])
        for stale in (req,updated,dict(frozen,frozen_version=req['version']-1)):
            self.assertEqual(self.http_post(Handler,'/api/teach/similar',stale)[0],400)
        status,data=self.http_post(Handler,'/api/teach/similar',frozen)
        self.assertEqual(status,200,data)
        self.assertEqual(data['version'],self.session.version)
        self.assertEqual(len(data['cc']),1)
        self.assertIsNone(self.session.preview_yolo)
        self.assertEqual(len(self.calls),1)
        self.similarity_preview(Handler,1)
        self.assertEqual(self.http_post(Handler,'/api/teach/similar',frozen)[0],400)

    def test_similarity_discards_late_result_after_edit(self):
        req=self.similarity_preview(Handler,1)
        self.entered.clear()
        self.release.clear()
        def slow_score(*args):
            self.entered.set()
            self.assertTrue(self.release.wait(8))
            return [.9]
        with patch('teach_similarity.GallerySimilarity.score',side_effect=slow_score):
            pending=self.http.submit(self.http_post,Handler,'/api/teach/similar',req)
            try:
                self.assertTrue(self.entered.wait(3))
                # Correlation must leave the serialized edit worker available.
                edit=self.request(op='add',field=1,kind='negative',x=22.,y=42.)
                status,state=self.http.submit(self.http_post,Handler,'/api/teach/edit',edit).result(timeout=3)
                self.assertEqual(status,200,state)
                self.assertEqual(len(state['marks']),2)
            finally:
                self.release.set()
            status,error=pending.result(timeout=3)
            self.assertEqual(status,400,error)
            self.assertNotIn('cc',error)
            self.assertIn('changed',error['error'])


if __name__=='__main__':
    unittest.main()
