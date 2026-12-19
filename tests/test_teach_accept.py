# SPDX-License-Identifier: AGPL-3.0-only
"""Grouped YOLO suggestion acceptance and rejection with a local detector stand-in."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from teach_session import Source, TeachingRoom, TeachingSession


class AcceptTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/'labels.json'
        frame = np.arange(160*192,dtype=np.float32).reshape(160,192)
        self.source = Source('demo','Images',2.,20.,
            {i:dict(id=i,width=192,height=160,training=i<2) for i in range(3)},
            [],'sample-id',self.path,lambda i:frame,None,None,
            default_input='raw',alternate=lambda i:-frame)
        self.model = 'current'
        self.picks = [dict(x=x,y=y,score=.99-.1*i) for i,(x,y) in enumerate([
            (15.,10.), (40.25,45.), (65.,45.), (88.,90.5), (120.,25.), (152.,125.)])]
        for mock in (patch('teach_yolo.availability',return_value=(True,'')),
                     patch('teach_yolo.YoloEngine',return_value=SimpleNamespace(
                         get_model=lambda key: self.model if key==self.model else None,
                         score=self.predict))):
            mock.start()
            self.addCleanup(mock.stop)
        self.room = TeachingRoom(studies=False)
        self.room.register(self.source)
        self.s = self.room.get('demo')
        self.edit('add',field=0,x=10.,y=10.,kind='positive')

    def predict(self,images,marks,field,diameter,*,strokes):
        positives=sum(m['kind']=='positive' for m in marks)
        return self.picks,dict(model_id=self.model,fields=len(images),
            positives=positives,negatives=len(marks)-positives,strokes=len(strokes))

    def edit(self,op,**params):
        request = dict(sample='demo',version=self.s.version,op=op)
        request.update(params)
        return self.room.post('/api/teach/edit',request)

    def score(self,field=0,kind='raw'):
        result = self.s.score(dict(sample='demo',version=self.s.version,
                                   engine='C',input=kind,field=field))
        return dict(version=result['version'],input=result['input'],field=field,
                    model_id=result['info']['model_id'],indices=[3,1])

    def test_compact_replies_track_journal_without_resending_the_sample(self):
        group=self.score()
        actions=[('accept',group),('add',dict(field=0,x=11,y=10,kind='positive')),
                 ('add',dict(field=1,x=60,y=40,kind='negative')),
                 ('stroke',dict(field=0,points=[[20,75],[88,99]],radius=6)),
                 ('remove',dict(index=1))]
        before=self.s.version
        with patch.object(self.s.library,'list',side_effect=AssertionError('library rescan')):
            for op,params in actions:
                reply=self.edit(op,delta=True,**params)
                self.assertEqual(reply['delta'],self.s.events[-1])
                self.assertEqual(reply['sample'],'demo')
                self.assertEqual(reply['version'],before+1)
                self.assertTrue(reply['canUndo'])
                self.assertFalse(reply['canRedo'] or reply['can_save_model'])
                self.assertFalse({'marks','strokes','fields','model_library'} & reply.keys())
                with self.assertRaisesRegex(ValueError,'sample changed'):
                    self.edit('remove',version=before,index=0,delta=True)
                before+=1
        self.assertEqual(self.s.marks[0]['x'],11)
        self.assertEqual(len(self.s.marks),3)
        back=TeachingSession(self.source)
        self.assertEqual((back.marks,back.strokes),(self.s.marks,self.s.strokes))
        self.assertIn('marks',self.edit('undo',delta=True))

    def test_failed_compact_write_does_not_advance_revision(self):
        before=self.s.version
        original=self.s.marks.copy()
        with patch.object(Path,'replace',side_effect=OSError('disk full')):
            with self.assertRaisesRegex(OSError,'disk full'):
                self.edit('remove',index=0,delta=True)
        self.assertEqual(self.s.version,before)
        self.assertEqual(self.s.marks,original)
        self.assertEqual(TeachingSession(self.source).marks,original)
        self.assertEqual(self.edit('remove',index=0,delta=True)['version'],before+1)

    def test_original_indices_and_single_undo_persist_across_restarts(self):
        # A filtered, reordered view shows original detector indices 3 and 1.
        request = self.score()
        before = self.s.state()
        state = self.edit('accept',**request)
        expected = before['marks']+[dict(field=0,kind='positive',x=40.25,y=45.),
                                    dict(field=0,kind='positive',x=88.,y=90.5)]
        self.assertEqual(state['marks'],expected)
        self.assertEqual(state['version'],before['version']+1)
        self.assertEqual(self.s.cursor,2)
        self.assertIsNone(self.s.preview_yolo)
        self.assertNotIn('model_id',self.path.read_text())
        back = TeachingSession(self.source)
        self.assertEqual(back.marks,expected)
        back.edit(dict(sample='demo',version=back.version,op='undo'))
        self.assertEqual(back.marks,before['marks'])
        again = TeachingSession(self.source)
        again.edit(dict(sample='demo',version=again.version,op='redo'))
        self.assertEqual(again.marks,expected)

    def test_connected_room_replays_labels_without_an_external_import(self):
        sample = SimpleNamespace(real=self.path.parent/'demo',encoder='cnn',manifest={'project':'P1'})
        self.room.hub = SimpleNamespace(sample=sample,connected=True)
        self.room.owner = sample
        # The same coordinates are independent on different training images.
        state = self.edit('accept',**dict(self.score(field=1),indices=[0,1]))
        self.assertTrue(state['pick_import']['connected'])
        self.assertEqual([m['field'] for m in state['marks']],[0,1,1])
        self.assertEqual(TeachingSession(self.source).marks,state['marks'])
        self.assertEqual(len(self.edit('undo')['marks']),1)
        self.assertEqual(self.edit('redo')['marks'],state['marks'])
        self.score()
        self.assertEqual(self.s.preview_yolo['positives'],3)

    def test_reject_group_matches_individual_training_negatives_and_replays(self):
        from teach_yolo import _prepare
        before = self.s.state()
        request = self.score(field=1)
        state = self.edit('reject',**request)
        rejected = [dict(field=1,x=40.25,y=45.,kind='negative'),
                    dict(field=1,x=88.,y=90.5,kind='negative')]
        self.assertEqual(state['marks'],before['marks']+rejected)
        self.assertEqual(state['version'],before['version']+1)
        self.assertIsNone(self.s.preview_yolo)
        self.score(field=1)
        self.assertEqual(self.s.preview_yolo['negatives'],2)
        self.assertEqual(self.s.preview_yolo['positives'],1)
        def training_labels():
            return _prepare(self.s.images,self.s.marks,self.s.strokes,self.s.source.diameter)[1]
        grouped = training_labels()
        self.assertEqual([row[2] for row in grouped[1]],[0,0])
        restored = TeachingSession(self.source)
        self.assertEqual(restored.marks,state['marks'])
        restored.edit(dict(sample='demo',version=restored.version,op='undo'))
        self.assertEqual(restored.marks,before['marks'])
        self.s = self.room.current = TeachingSession(self.source)
        self.assertEqual(self.edit('redo')['marks'],state['marks'])
        self.edit('undo')
        for mark in rejected:
            self.edit('add',**mark)
        self.score(field=1)
        self.assertEqual(training_labels(),grouped)

    def test_reject_is_atomic_and_requires_current_training_predictions(self):
        request = self.score()
        before = self.path.read_bytes()
        for change in (dict(indices=[1,0]),dict(indices=[1,1]),dict(indices=[1,10]),
                       dict(model_id='stale'),dict(version=self.s.version-1),dict(input='denoised')):
            with self.subTest(change=change),self.assertRaises(ValueError):
                self.edit('reject',**dict(request,**change))
        with self.assertRaisesRegex(ValueError,'Test micrographs'):
            self.edit('reject',**self.score(field=2))
        with patch.object(Path,'replace',side_effect=OSError('full')),self.assertRaises(OSError):
            self.edit('reject',**request)
        self.assertEqual(self.path.read_bytes(),before)
        self.assertEqual(len(self.s.marks),1)
        self.edit('accept',**request)
        with self.assertRaises(ValueError):
            self.edit('reject',**request)
        self.assertEqual([m['kind'] for m in self.s.marks],['positive']*3)

    def test_accept_requires_current_revision_input_model_and_scored_training_field(self):
        good = self.score()
        before = self.path.read_bytes()
        for bad in [dict(version=self.s.version-1),dict(version=float(self.s.version)),
                    dict(model_id='stale'),dict(model_id=None),dict(input='denoised'),
                    dict(field=1),dict(field=False)]:
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                self.edit('accept',**dict(good,**bad))
        with self.assertRaisesRegex(ValueError,'Test micrographs'):
            self.edit('accept',**self.score(field=2))
        with patch.object(self.s,'active_engine','B'),self.assertRaises(ValueError):
            self.edit('accept',**good)
        with patch.object(self.s.source,'diameter',22.),self.assertRaises(ValueError):
            self.edit('accept',**good)
        with patch.object(self.s,'label_digest',return_value='other'),self.assertRaises(ValueError):
            self.edit('accept',**good)
        self.score(kind='denoised')
        with self.assertRaises(ValueError):
            self.edit('accept',**good)
        cached = self.score()
        self.model = 'evicted'
        with self.assertRaises(ValueError):
            self.edit('accept',**cached)
        self.assertEqual(self.path.read_bytes(),before)

    def test_undo_restores_cached_scores_only_after_refresh_for_this_field(self):
        old = self.score()
        self.edit('accept',**old)
        self.edit('undo')
        self.score(field=1)
        with self.assertRaises(ValueError):
            self.edit('accept',**old)
        with self.assertRaises(ValueError):
            self.edit('accept',**dict(old,version=self.s.version))
        fresh = self.score()
        self.assertEqual(len(self.edit('accept',**fresh)['marks']),3)

    def test_frozen_review_rechecks_intervening_edits_without_updating_preview(self):
        initial = self.score()
        self.score(field=1)
        self.edit('accept',**initial)
        frozen = dict(initial,version=self.s.version,frozen_version=initial['version'])
        # The first group's original indices cannot be reviewed twice.
        with self.assertRaisesRegex(ValueError,'overlaps'):
            self.edit('reject',**frozen)
        # Unselected indices still refer to the original detector order.
        self.edit('reject',**dict(frozen,indices=[5,2]))
        self.assertEqual([(m['x'],m['kind']) for m in self.s.marks[-2:]],
                         [(65.,'negative'),(152.,'negative')])
        self.assertIsNone(self.s.preview_yolo)
        self.edit('stroke',field=1,radius=4.,points=[[16.,45.],[55.,45.]])
        frozen.update(version=self.s.version,field=1)
        with self.assertRaisesRegex(ValueError,'painted'):
            self.edit('accept',**frozen)
        self.edit('accept',**dict(frozen,indices=[3,5]))
        self.assertIsNone(self.s.preview_yolo)
        self.score()
        self.assertEqual(self.s.preview_yolo['positives'],5)
        self.assertEqual(self.s.preview_yolo['negatives'],2)

    def test_frozen_review_requires_last_scored_revision_and_live_label_version(self):
        initial = self.score()
        self.edit('add',kind='negative',field=1,x=36.,y=19.)
        frozen = dict(initial,version=self.s.version,frozen_version=initial['version'])
        before = self.path.read_bytes()
        for change in (dict(version=initial['version']),dict(frozen_version=None),
                       dict(frozen_version=self.s.version),dict(frozen_version=initial['version']-1),
                       dict(frozen_version=True),dict(model_id='other'),dict(input='denoised'),
                       dict(field=1),dict(field=2)):
            with self.subTest(change=change),self.assertRaises(ValueError):
                self.edit('reject',**dict(frozen,**change))
        with self.assertRaises(ValueError):
            self.edit('reject',**dict(initial,version=self.s.version))
        self.score(field=1)  # Even if the new model has an identical ID.
        with self.assertRaises(ValueError):
            self.edit('reject',**frozen)
        self.assertEqual(self.path.read_bytes(),before)

    def test_frozen_review_cleared_when_diameter_or_sample_labels_reset(self):
        for op,args in [('diameter',dict(field=0,diameter_A=42.)),('reset',{})]:
            initial = self.score()
            self.edit(op,**args)
            self.edit('undo')
            with self.assertRaises(ValueError):
                self.edit('accept',**dict(initial,version=self.s.version,frozen_version=initial['version']))

    def test_invalid_indices_collisions_and_bad_centres_are_atomic(self):
        self.edit('add',kind='negative',field=0,x=70.,y=45.)
        request = self.score()
        self.picks += [dict(x=192.,y=8.),dict(x=12.,y=float('nan')),dict(x=43.,y=45.)]
        before = self.path.read_bytes()
        for indices in (None,[],[1],[1,1],[1,True],[1,2.5],[1,-1],[1,9],
                        [0,1],[1,2],[1,6],[1,7],[1,8]):
            with self.subTest(indices=indices),self.assertRaises(ValueError):
                self.edit('accept',**dict(request,indices=indices))
            self.assertEqual(self.path.read_bytes(),before)
            self.assertEqual(len(self.s.marks),2)
        with patch.object(Path,'replace',side_effect=OSError('full')),self.assertRaises(OSError):
            self.edit('accept',**request)
        self.assertEqual(self.path.read_bytes(),before)
        self.assertEqual(len(self.edit('accept',**request)['marks']),4)

    def test_maximum_group_size(self):
        self.picks = [dict(x=2.+6*(i%30),y=20.+6*(i//30),score=.8) for i in range(501)]
        request = self.score()
        with self.assertRaises(ValueError):
            self.edit('accept',**dict(request,indices=list(range(501))))
        state = self.edit('accept',**dict(request,indices=list(range(500))))
        self.assertEqual(len(state['marks']),501)
        self.assertEqual(len(self.edit('undo')['marks']),1)

    def test_brush_matches_full_path_and_existing_positive_guard(self):
        self.edit('stroke',field=0,radius=3.,points=[[5.,48.],[140.,48.]])
        # Indices 1 and 2 lie on the swept boundary between the two nodes.
        with self.assertRaisesRegex(ValueError,'painted'):
            self.edit('accept',**self.score())
        self.edit('add',field=0,x=30.25,y=45.,kind='positive')
        request = self.score()
        with self.assertRaisesRegex(ValueError,'painted'):
            self.edit('accept',**dict(request,indices=[1,2]))
        self.assertEqual(len(self.edit('accept',**request)['marks']),4)


if __name__=='__main__':
    unittest.main()
