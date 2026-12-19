# SPDX-License-Identifier: AGPL-3.0-only
"""Joint previews, per-class snapshots and publications to an in-memory CS controller."""
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import cs_bridge as cs
import species_joint
import teach_yolo
import test_connected_picker
import yolo_production


class Detector(torch.nn.Module):
    """Three channels on the same grid, including a deliberately unlabelled species."""
    def __init__(self, device, names):
        super().__init__()
        self.names = dict(enumerate(names))
        self.scores = torch.nn.Parameter(torch.zeros(3, 4, device=device))

    def forward(self, images):
        assert not self.training and not self.scores.requires_grad
        boxes = images.new_tensor([[30., 120., 65., 170.], [70., 110., 148., 80.],
                                   [64.] * 4, [64.] * 4])
        return (torch.cat([boxes, self.scores]).expand(len(images), -1, -1),)


def fake_fit(*args, names, device, **kwargs):
    net = Detector(device, names).eval().requires_grad_(False)
    net.scores.copy_(torch.tensor([[.35, .88, .12, .72], [.35, .01, .58, .01], [.98] * 4]))
    return net


class JointProductionTests(unittest.TestCase):
    def setUp(self):
        self.cs = test_connected_picker.ConnectedTests()
        self.addCleanup(self.cs.doCleanups)
        self.cs.setUp()
        self.hub = self.cs.hub
        self.hub.install(self.cs.options)
        self.s = self.cs.room.get('new')
        self.definitions = [dict(name='αβ dimer', diameter_A=77.),
                            dict(name='Tetramer', diameter_A=90.),
                            dict(name='Unlabelled', diameter_A=81.)]
        self.edit('species', species=self.definitions)
        for k in range(2):
            self.edit('add', kind='positive', species=k, x=50.+80*k, y=45.)

    def edit(self, op, **kw):
        self.s.edit(dict(op=op, field=0, sample='new', version=self.s.version, **kw))

    def preview(self, real=False):
        if not real:
            for fixture in (patch.object(teach_yolo, 'availability', return_value=(True, '')),
                            patch.object(species_joint, 'fit', side_effect=fake_fit),
                            patch.object(species_joint, 'make_empty', side_effect=Detector)):
                fixture.start()
                self.addCleanup(fixture.stop)
        request = dict(sample='new', input='denoised', version=self.s.version)
        result = self.s.score(dict(request, field=1, engine='C'))
        self.picks = result['picks']
        self.assertEqual({p['species'] for p in self.picks}, {0, 1})
        self.assertEqual(self.hub.status()['sample']['yolo']['species_counts'], [1, 1, 0])
        self.request = dict(request, action='launch', encoder='yolo', name='joint',
                            model_id=result['info']['model_id'])

    def test_parallel_run_and_revoked_gpu_on_resume(self):
        from contextlib import nullcontext
        from production_devices import Card
        self.preview()
        req = dict(self.request, species=0, score_gap_power=True, gpu_ids=[1,0])
        self.assertRaises(ValueError, self.hub.handle, req)  # CPU picker
        self.hub.device = 'cuda'
        cards = [Card(0,'Compute',(0,1,0,0),2),Card(1,'Compute',(0,3,0,0),4)]
        load = yolo_production.load
        def restore(folder,meta,device,**kwargs):
            return load(folder,meta,'cpu',**kwargs)
        with (patch('production_devices.inventory',return_value=cards),
              patch('teach_yolo._cuda_free',return_value=8*2**30),
              patch.object(torch.cuda,'device',side_effect=lambda d:nullcontext()),
              patch.object(yolo_production,'load',side_effect=restore) as restore_mock):
            self.hub.handle(req)
            run = self.cs.wait()
            self.assertEqual(run['status'],'completed')
            self.assertEqual(run['gpu_labels'],[cards[1].label,cards[0].label])
            self.assertEqual(run['gpu_keys'],[cards[1].key,cards[0].key])
            self.assertEqual([c.args[2] for c in restore_mock.call_args_list],['cuda:1','cuda:0'])
            folder = self.cs.root/'new/runs/joint'
            rows = list(map(json.loads,(folder/'picks.jsonl').read_text().splitlines()))
            self.assertEqual(len(rows),2)
            self.assertTrue(all(r['score_gaps'] for r in rows))
            # Simulate a recovered checkpoint after the worker's slots changed.
            cards.pop()
            self.hub.update(folder,status='paused')
            self.hub.handle(dict(action='resume',sample='new',name='joint'))
            self.hub.jobs.submit(lambda:None).result(timeout=10)
            self.assertIn('no longer permitted',self.hub.status()['error'])
            self.assertEqual(restore_mock.call_count,2)
            self.cs.project.create_external_job.assert_not_called()
        self.hub.device = 'cpu'
        self.hub.handle(dict(action='resume',sample='new',name='joint',resume_cpu=True))
        recovered = self.cs.wait()
        self.assertEqual(recovered['status'],'completed')
        self.assertEqual(recovered['gpu_keys'],[])

    def test_immediate_and_deferred_publication(self):
        self.edit('add', kind='negative', species=0, x=25., y=97.)
        self.preview()
        # The second run must keep its original centre and diameter after edits.
        for k, threshold in enumerate((.8, .2)):
            name = f'run{k}'
            row = self.definitions[k]
            req = dict(self.request, name=name, species=k, threshold=threshold)
            self.hub.handle(dict(req, action='probe_run', job='J3', denoised='J3'))
            output = self.cs.output()
            if k:
                self.hub.handle(req)
                self.assertIsNone(self.cs.wait()['published'])
                self.edit('add', kind='positive', species=1, index=1, x=90., y=90.)
                self.edit('diameter', species=1, diameter_A=60.)
                req['action'] = 'publish'
            self.hub.handle(dict(req, workspace='W4', confirm=True))
            run = self.cs.wait()
            self.assertEqual((run['species_id'], run['species_name'], run['diameter']),
                             (k, row['name'], row['diameter_A']))
            self.assertTrue(run['can_inspect'])
            self.assertIn(row['name'], self.cs.project.create_external_job.call_args.kwargs['title'])
            self.assertIn(row['name'], str(output.log.call_args_list))
            expected = [p for p in self.picks if p['species']==k and p['score']>=threshold] * 2
            self.assertEqual(len(expected), 2*(k+1))
            self.assertEqual(run['picks'],len(expected))
            self.assertEqual(run['training_picks'],1)
            self.cs.check_training_pick(output,(50.+80*k-.5)/192,(45.-.5)/160,row['diameter_A'])
            data = self.cs.saved['particles']
            self.assertTrue(np.all(data['location/diameter_A']==row['diameter_A']))
            np.testing.assert_array_equal(data['pick_stats/ncc_score'], [p['score'] for p in expected])
            np.testing.assert_allclose(data['location/center_x_frac'], [(p['x']-.5)/192 for p in expected])
            np.testing.assert_allclose(data['location/center_y_frac'], [(p['y']-.5)/160 for p in expected])
            np.testing.assert_array_equal(data['pick_stats/power'],
                cs.density_power(data, row['diameter_A'], data['pick_stats/ncc_score']))

    def test_refuse_missing_wrong_or_unlabelled_species(self):
        self.preview()
        for kw in ({}, dict(species=True), dict(species=2), dict(species=3), dict(species=-1),
                   dict(species='0'), dict(species=0, ranking='combined'), dict(species=0, threshold=0)):
            self.assertRaises(ValueError, self.hub.handle, dict(self.request, **kw))
        self.edit('add', species=0, x=25., y=97., kind='negative')
        self.assertRaises(ValueError, self.hub.handle, dict(self.request, species=0))
        self.cs.project.create_external_job.assert_not_called()

    def test_exclusive_freeze_export_and_crowding(self):
        self.preview()
        # Tied hypotheses must vanish even at gap zero. The untrained
        # third channel has the highest scores and must never compete.
        for k, gap in ((0, 0.), (1, .4), (0, .75)):
            req = dict(self.request, species=k, min_score_gap=gap, threshold=.1,
                       name=f'exclusive{k}_{int(gap*100)}')
            self.hub.handle(dict(req, action='probe_run', job='J3', denoised='J3'))
            output = self.cs.output()
            self.hub.handle(dict(req, workspace='W4', confirm=True))
            self.cs.wait()
            run = self.hub.runs[req['name']]
            cfg = json.loads((self.cs.root/'new'/'runs'/req['name']/'config.json').read_bytes())
            self.assertEqual(cfg['min_score_gap'],gap)
            self.assertEqual(run['min_score_gap'],gap)
            self.assertIn(f'minimum score gap {gap:g}', str(output.log.call_args_list))
            expected = [p for p in self.picks if p['species']==k and p['score']>=.1
                        and p['score_gap']>0 and p['score_gap']>=gap] * 2
            self.assertEqual(len(expected), 4 if gap==0 else 2)
            data = self.cs.saved['particles']
            np.testing.assert_array_equal(data['pick_stats/ncc_score'], [p['score'] for p in expected])
            np.testing.assert_allclose(data['location/center_x_frac'], [(p['x']-.5)/192 for p in expected])
            np.testing.assert_array_equal(data['pick_stats/power'],
                cs.density_power(data, self.definitions[k]['diameter_A'], data['pick_stats/ncc_score']))

    def test_gap_requires_joint_and_finite_cutoff(self):
        self.preview()
        for gap in (True, '0.2', -.01, 1.1, float('nan'), float('inf')):
            req = dict(self.request, species=0, min_score_gap=gap)
            self.assertRaises(ValueError, self.hub.handle, req)
            self.assertRaises(ValueError, self.hub.handle, dict(req, action='probe_run', job='J3', denoised='J3'))
        self.assertRaises(ValueError, self.hub.handle, dict(self.request, min_score_gap=.2))
        self.assertFalse(self.hub.runs)
        self.cs.project.create_external_job.assert_not_called()

    def test_power_mapping_keeps_losers_and_ties_for_inspect(self):
        self.preview()
        for k in (0,1):
            req = dict(self.request,species=k,score_gap_power=True,threshold=.1,name=f'power{k}')
            self.hub.handle(dict(req,action='probe_run',job='J3',denoised='J3'))
            output = self.cs.output()
            if k:
                self.hub.handle(req)
                self.assertIsNone(self.cs.wait()['published'])
                self.edit('diameter',species=1,diameter_A=65.)
                req = dict(action='publish',sample='new',name=req['name'])
            self.hub.handle(dict(req,workspace='W4',confirm=True))
            run = self.cs.wait()
            self.assertTrue(run['score_gap_power'])
            self.assertFalse(run['density'] or run['weighted'])
            self.assertNotIn('min_score_gap',run)
            folder = self.cs.root/'new'/'runs'/req['name']
            self.assertTrue(json.loads((folder/'config.json').read_text())['score_gap_power'])
            self.assertIn('signed score gap',str(output.log.call_args_list))
            self.assertNotIn('candidate density',str(output.log.call_args_list))
            self.cs.check_training_pick(output,(50.+80*k-.5)/192,(45.-.5)/160,self.definitions[k]['diameter_A'])
            expected = [p for p in self.picks if p['species']==k and p['score']>=.1]*2
            data = self.cs.saved['particles']
            powers = data['pick_stats/power']
            gaps = np.asarray([p['score_gap'] for p in expected])
            self.assertTrue((gaps==0).any())
            if k==0:
                self.assertTrue((gaps<0).any())
            np.testing.assert_array_equal(data['pick_stats/ncc_score'],[p['score'] for p in expected])
            np.testing.assert_allclose(data['location/center_x_frac'],[(p['x']-.5)/192 for p in expected])
            np.testing.assert_allclose(powers,100+100*gaps,atol=2e-5,rtol=0.)
            for tick in range(100):
                np.testing.assert_array_equal(powers>100+tick,(gaps>0)&(gaps>=tick/100))
            records = list(map(json.loads,(folder/'picks.jsonl').read_text().splitlines()))
            np.testing.assert_array_equal(np.concatenate([r['score_gaps'] for r in records]),gaps)
            self.assertTrue(run['can_inspect'])
            inspector = Mock(uid='J101',status='waiting')
            inspector.inputs = {key:SimpleNamespace(connections=[SimpleNamespace(job_uid='J100',output=key)])
                                for key in ('particles','micrographs')}
            inspector.load_input.return_value = data
            inspector.interact.return_value = dict(ncc_range_min=-.1,ncc_score_thresh=0.,
                lpower_range_min=0.,lpower_thresh_min=0.,lpower_range_max=200.,lpower_thresh_max=200.,
                num_particles_total=len(gaps))
            self.cs.jobs['J101'] = inspector
            self.cs.project.create_job.return_value = inspector
            self.hub.handle(dict(action='inspect',sample='new',name=req['name'],confirm=True))
            self.assertNotIn('inspect_warning',self.cs.wait())
            self.assertEqual(self.cs.project.create_job.call_args.kwargs['connections'],
                             {key:('J100',key) for key in ('particles','micrographs')})
            inspector.interact.assert_called_once_with('get_interactive_info',timeout=60)
            desc = self.cs.project.create_job.call_args.kwargs['desc']
            self.assertIn('105',desc)
            self.assertNotIn('density',desc)

    def test_invalid_power_mapping_request_never_launches(self):
        self.preview()
        for changes in (dict(score_gap_power=1),dict(score_gap_power='false'),dict(score_gap_power=None),
                        dict(score_gap_power=True,min_score_gap=0.),dict(score_gap_power=True,min_score_gap=.05)):
            req = dict(self.request,species=0,**changes)
            self.assertRaises(ValueError,self.hub.handle,req)
            self.assertRaises(ValueError,self.hub.handle,dict(req,action='probe_run',job='J3',denoised='J3'))
        self.assertFalse(self.hub.runs)
        self.cs.project.create_external_job.assert_not_called()

    def test_power_mapping_frozen_on_resume(self):
        self.preview()
        req = dict(self.request,species=0,score_gap_power=True)
        start,release = Event(),Event()
        update = self.hub.update
        def stop(folder,**kw):
            update(folder,**kw)
            if kw.get('done')==1:
                start.set()
                release.wait(10)
        with patch.object(self.hub,'update',side_effect=stop):
            try:
                self.hub.handle(req)
                self.assertTrue(start.wait(10))
                self.hub.handle(dict(req,action='pause'))
            finally:
                release.set()
            self.assertEqual(self.cs.wait()['status'],'paused')
        self.assertRaises(ValueError,self.hub.handle,dict(req,score_gap_power=False))
        self.hub.open('new')
        self.hub.handle(dict(action='resume',sample='new',name=req['name']))
        resumed = self.cs.wait()
        self.assertTrue(resumed['score_gap_power'])
        records = (self.cs.root/'new/runs/joint/picks.jsonl').read_text().splitlines()
        self.assertEqual(len(records),2)
        for row in map(json.loads,records):
            self.assertEqual(row['score_gaps'],[p['score_gap'] for p in self.picks
                                                if p['species']==0 and p['score']>=.1])

    def test_frozen_class_survives_restart(self):
        self.preview()
        start, release = Event(), Event()
        update = self.hub.update
        def stop(folder, **kw):
            update(folder, **kw)
            if kw.get('done')==1:
                start.set()
                release.wait(10)
        req = dict(self.request, species=1, min_score_gap=0.)
        with patch.object(self.hub, 'update', side_effect=stop):
            try:
                self.hub.handle(req)
                self.assertTrue(start.wait(10))
                self.hub.handle(dict(req, action='pause'))
            finally:
                release.set()
            self.assertEqual(self.cs.wait()['status'], 'paused')
        self.assertRaises(ValueError, self.hub.handle, dict(req, species=0))
        self.assertRaises(ValueError, self.hub.handle, dict(req, min_score_gap=None))
        self.assertRaises(ValueError, self.hub.handle, dict(req, min_score_gap=.1))
        self.edit('remove',species=1,index=1)
        self.hub.open('new')
        self.hub.handle(dict(action='resume', sample='new', name='joint'))
        run = self.cs.wait()
        self.assertEqual((run['species_id'], run['picks'], run['threshold'],run['min_score_gap']), (1, 2, .1, 0.))
        folder = self.cs.root/'new/runs/joint'
        meta = json.loads((folder/'config.json').read_text())['teach']
        for changes in (dict(species_id=False), dict(species_id=0, diameter=77., diameter_px=77./1.25),
                        dict(species_counts=[0,1,1]), dict(species=self.definitions[::-1])):
            self.assertRaises(ValueError, yolo_production.load, folder, dict(meta, **changes), 'cpu')
        output = self.cs.output()
        self.hub.handle(dict(action='publish',sample='new',name='joint',workspace='W4',confirm=True))
        self.assertEqual(self.cs.wait()['published'],'J100')
        self.cs.check_training_pick(output,129.5/192,44.5/160,90.)

    @unittest.skipUnless(teach_yolo.availability('cpu')[0], 'Requires verified YOLO11n weights')
    def test_real_network_reloads_without_original_weights(self):
        # One real optimization step suffices to exercise the training and checkpoint path.
        with patch.object(teach_yolo, 'STEPS', 1):
            self.preview(real=True)
        for k in (0, 1):
            folder = self.cs.root/f'frozen{k}'
            folder.mkdir()
            meta = yolo_production.snapshot(self.s, folder, version=self.s.version,
                input_kind='denoised', model_id=self.request['model_id'], species=k)
            with patch.object(teach_yolo, 'weight_path', return_value=Path(folder/'absent.pt')):
                replay = yolo_production.load(folder, json.loads(json.dumps(meta)), 'cpu')
                picks = replay(self.s.source.plane(1, 'denoised'), .01)
            expected = [dict(x=p['x']-.5, y=p['y']-.5, score=p['score']) for p in self.picks if p['species']==k]
            self.assertEqual(picks, expected)


if __name__ == '__main__':
    unittest.main()
