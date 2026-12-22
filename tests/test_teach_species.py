# SPDX-License-Identifier: AGPL-3.0-only
"""Journal migration, per-species review and model identity checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from teach_pick_review import preview
from teach_session import Source, TeachingSession
from teach_species import validate_species


LABELS = [dict(name='Small', diameter_A=40.), dict(name='Large', diameter_A=80.)]


class SpeciesSessionTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.enterContext(patch('teach_yolo.availability', return_value=(True, '')))
        self.frame = np.ones((160,192), np.float32)
        self.source = Source('demo','Images',2.,20.,
            {i:dict(id=i,width=192,height=160,title=str(i),training=i<2) for i in range(3)},
            [],'sample-id',Path(folder.name)/'teach.json',lambda i:self.frame,None,None)
        self.s = TeachingSession(self.source)
        self.edit('add',field=0,kind='positive',x=20.,y=20.)
        self.before = self.s.label_digest('C')
        self.edit('species',species=LABELS)

    def edit(self,op,**params):
        return self.s.edit(dict(sample='demo',version=self.s.version,op=op,**params))

    def test_measure_test_field_changes_only_active_species(self):
        marks = self.s.marks.copy()
        state = self.edit('diameter',field=2,species=1,diameter_A=85.)
        self.assertEqual([s['diameter_A'] for s in state['species']],[40.,85.])
        self.assertEqual(state['undoDiameterSpecies'],1)
        self.assertEqual(self.s.marks,marks)
        self.assertFalse(state['fields'][2]['training'])
        self.assertRaisesRegex(ValueError,'Unknown image',self.edit,'diameter',field=3,species=1,diameter_A=90.)
        self.assertRaisesRegex(ValueError,'training annotations',self.edit,'add',field=2,
                               species=1,kind='negative',x=30.,y=30.)
        state = self.edit('undo')
        self.assertEqual(state['species'],LABELS)
        self.assertIsNone(state['undoDiameterSpecies'])
        self.assertEqual(state['redoDiameterSpecies'],1)
        self.edit('redo')
        reply = self.edit('add',field=1,species=1,kind='positive',x=30.,y=30.,delta=True)
        self.assertIsNone(reply['undoDiameterSpecies'])
        self.assertIsNone(reply['redoDiameterSpecies'])

    def test_migrate_relabel_and_return(self):
        self.assertNotEqual(self.before,self.s.label_digest('C'))
        self.assertEqual(self.s.state()['species'],LABELS)
        self.edit('relabel',index=0,species=0,target=1)
        self.assertEqual(self.s.marks[0]['species'],1)
        self.assertEqual(len(self.s.marks),1)
        self.edit('diameter',field=1,species=1,diameter_A=90.)
        self.assertEqual(self.s.source.diameter,20.)
        self.assertEqual(self.s.species[1]['diameter_A'],90.)
        self.assertEqual(TeachingSession(self.source).species,self.s.species)
        self.assertRaises(ValueError,self.edit,'species',species=[])
        self.assertRaises(ValueError,self.edit,'remove',index=0,species=0)
        self.edit('undo')
        self.edit('undo')
        self.edit('species',species=[])
        self.assertEqual(self.before,self.s.label_digest('C'))
        self.edit('undo')
        self.assertEqual(TeachingSession(self.source).species,LABELS)

    def test_invalid_edits_leave_the_original_file_unchanged(self):
        original=self.source.path.read_bytes()
        for bad in (None, True, [LABELS[0]], LABELS[::-1], LABELS*5,
                    [LABELS[0],dict(LABELS[1],name='  small ')],
                    [LABELS[0],dict(LABELS[1],name='bad\nname')],
                    [LABELS[0],dict(LABELS[1],diameter_A=float('nan'))],
                    [LABELS[0],dict(LABELS[1],diameter_A=2)]):
            self.assertRaises(ValueError,self.edit,'species',species=bad)
        for extra in ({},{'species':False},{'species':1.0},{'species':-1},{'species':2}):
            self.assertRaises(ValueError,self.edit,'add',field=0,x=80,y=20,kind='positive',**extra)
        self.assertRaises(ValueError,self.edit,'add',field=2,x=80,y=20,kind='positive',species=1)
        self.assertRaises(ValueError,self.edit,'start_model',model_id=None)
        self.assertRaises(ValueError,self.edit,'save_model',name='joint')
        self.assertEqual(original,self.source.path.read_bytes())
        self.assertEqual(validate_species([dict(x,name=' '+x['name']) for x in LABELS]),LABELS)

    def test_import_paint_and_rejection_scopes(self):
        self.edit('stroke',field=0,species=1,points=[[90,20],[130,20]],radius=10)
        self.edit('add',field=0,species=1,kind='negative',x=70,y=20)
        self.assertRaises(ValueError,self.edit,'add',field=0,species=1,kind='positive',x=21,y=21)
        data=dict(project='P1',endpoint='J3:particles',alignment='3D',
                  picks=[dict(field=0,x=x,y=20,uid=str(x)) for x in (22,70,90,125,155)])
        self.assertEqual(len(preview(self.s,data,1)['picks']),1)
        p=preview(self.s,data,0)
        self.assertEqual([m['x'] for m in p['picks']],[70,90,125,155])
        req=dict(indices=[0,1],token=p['token'])
        self.assertRaises(ValueError,self.edit,'import',species=1,**req)
        self.edit('import',species=0,**req)
        self.assertEqual([m['species'] for m in self.s.marks[-2:]],[0,0])
        self.edit('reset',species=1)
        self.assertEqual([m['kind'] for m in self.s.marks],['positive']*3)
        self.assertFalse(self.s.strokes)
        self.edit('undo')
        self.assertEqual(TeachingSession(self.source).strokes[0]['species'],1)
        self.assertEqual(len(self.s.marks),4)

    def test_per_species_suggestions_and_frozen_review(self):
        self.edit('add',field=1,x=65.,y=65.,species=1,kind='positive')
        picks=[dict(x=x,y=130.,species=j%2,score=.8,score_gap=[-.1,0,.3,.1][j])
               for j,x in enumerate((20.,55.,90.,125.))]
        info=dict(model_id='net',positives=2,negatives=0,strokes=0,fields=2)
        worker=SimpleNamespace(get_model=lambda model:model,score=lambda *a,**k:(picks,info))
        request=dict(version=self.s.version,sample='demo',input='denoised',field=0)
        with patch('teach_joint.JointEngine',return_value=worker):
            self.s.score(dict(request,engine='C'))
        self.assertEqual(self.s.preview_yolo['species_counts'],[1,1])
        request.update(model_id='net',species=1)
        self.s.similarity=SimpleNamespace(score=lambda i,a,p,*args: [r['x'] for r in p])
        _,run=self.s.prepare_similarity(dict(request,example=dict(x=20,y=20,field=0),
                                            source='denoised',cutoff=.1))
        self.assertEqual(run()['cc'],[55.,125.])
        for gap, expected in ((0,[125.]),(.1,[125.]),(.11,[])):
            _,search=self.s.prepare_similarity(dict(request,example=dict(x=20,y=20,field=0),
                                                   source='denoised',cutoff=.1,min_score_gap=gap))
            self.assertEqual(search()['cc'],expected)
        self.assertRaises(ValueError,self.s.prepare_similarity,dict(request,example=dict(x=20,y=20,field=0),
                          source='denoised',cutoff=.1,min_score_gap=True))
        self.assertRaises(ValueError,self.s.edit,dict(request,op='accept',indices=[0,1]))
        self.s.edit(dict(request,op='accept',indices=[1,3]))
        self.assertEqual([m['species'] for m in self.s.marks[-2:]],[1,1])
        self.assertIsNone(self.s.preview_yolo)
        self.s.edit(dict(request,op='reject',indices=[0,2],species=0,
                         version=self.s.version,frozen_version=request['version']))
        self.assertEqual([m['species'] for m in self.s.marks[-2:]],[0,0])
        self.assertEqual(TeachingSession(self.source).marks,self.s.marks)
        self.edit('diameter',field=0,species=1,diameter_A=75.)
        self.assertIsNone(self.s.review_snapshot)
        self.assertNotIn('C',self.s.engines)


if __name__=='__main__':
    unittest.main()
