# SPDX-License-Identifier: AGPL-3.0-only
"""Check loading and full STAR runs through the same coordinator used by both launchers."""
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mrcfile

from sample_hub import Hub
import test_relion_bridge
from relion_star import star_table


class RelionHubTests(unittest.TestCase):
    def setUp(self):
        source = self.data = test_relion_bridge.RelionBridgeTests()
        source.setUp()
        self.addCleanup(source.doCleanups)
        self.hub = Hub(source.base/'samples',relion_root=source.root)
        self.addCleanup(self.hub.jobs.shutdown)
        self.settings = dict(bridge='relion',project=source.project.name,job=source.job,
                             fields=3,training=1,diameter_A=62,offset=0,name='trial')

    def wait(self):
        self.hub.jobs.submit(lambda: None).result(timeout=20)
        self.assertIsNone(self.hub.error, self.hub.error)
        return self.hub.status()

    def test_unconfigured_and_combined_sources(self):
        hub=self.hub
        self.assertFalse(hub.status()['connected'])
        self.assertRaises(ValueError,hub.handle,dict(action='projects'))
        self.assertRaises(ValueError,hub.handle,dict(self.settings,action='probe',references='J23'))
        self.assertEqual(hub.handle(dict(action='relion_jobs'))['directories'],['Project 1'])
        hub.relion_root=None
        self.assertRaises(ValueError,hub.handle,dict(action='relion_jobs'))
        self.assertRaises(ValueError,hub.handle,dict(self.settings,action='probe'))
        hub.connected=True
        self.assertRaises(ValueError,hub.handle,dict(self.settings,action='probe'))
        with patch('cs_bridge.list_projects',return_value=[{'project':'P5','title':'Demo'}]) as access:
            self.assertEqual(hub.handle(dict(action='projects'))['projects'][0]['project'],'P5')
            access.assert_called_once_with(instance_info=hub.info)

    def test_filament_sampling_and_reopen(self):
        hub=self.hub
        with patch.object(hub,'load_progress',wraps=hub.load_progress) as update:
            hub.handle(dict(self.settings,action='prepare',mode='filament',spacing_A=31))
            state=self.wait()
        self.assertIsNone(state['loading'])
        self.assertEqual([c.args for c in update.call_args_list],
                         [(stage,i,3) for stage in ('loaded','previews') for i in range(4)])
        view=state['sample']
        self.assertEqual(view['mode'],'filament')
        self.assertEqual(view['spacing_A'],31)
        self.assertEqual(view['job'],self.data.job)
        hub.open('trial')
        self.assertTrue(hub.status()['sample']['source_available'])
        hub.relion_root=self.data.project
        self.assertFalse(hub.status()['sample']['source_available'])
        self.assertRaises(ValueError,hub.relion_source,hub.sample,self.data.job,62,None)

    def test_insufficient_memory_stops_before_loading_review_images(self):
        with (patch('teach_yolo._host_free',return_value=64*2**20),
              patch('sample_hub.open_sample') as load):
            self.hub.handle(dict(self.settings,action='prepare'))
            self.hub.jobs.submit(lambda: None).result(timeout=20)
            self.assertIn('host memory',self.hub.error)
            load.assert_not_called()
        self.assertFalse((self.hub.root/'trial').exists())

    def detector_request(self):
        hub = self.hub
        preview = dict(version=1, input='raw', model_id='a'*64, diameter=62)
        session = SimpleNamespace(preview_yolo=preview, preview_unet=None, preview_template=None, start_model=None)
        hub.teaching = SimpleNamespace(owner=hub.sample, current=session)
        def snapshot(_, directory, **kwargs):
            (directory/'model.npz').write_bytes(b'fixture')
            return dict(preview, identity=hub.sample.identity[1], psize_A=hub.sample.psize,
                        diameter_px=preview['diameter']/hub.sample.psize, fields=1, positives=1, negatives=0, strokes=0)
        self.enterContext(patch('yolo_production.snapshot', side_effect=snapshot))
        self.enterContext(patch('yolo_production.load', return_value=lambda plane,t:[dict(x=54.,y=51.,score=.8)]))
        return dict(sample='trial', job=self.data.job, encoder='yolo', name='run', threshold=.1, **preview)

    def paused_run(self):
        hub = self.hub
        with mrcfile.open(self.data.project/self.data.files[1], 'r+') as image:
            image.data[:] = 0
        hub.handle(dict(self.settings, action='prepare', offset=2))
        self.wait()
        hub.batch_size = 2
        update = hub.update
        def pause(folder, **changes):
            update(folder, **changes)
            if changes.get('done') == 2:
                hub.paused.set()
        with patch.object(hub, 'update', pause):
            hub.handle(dict(self.detector_request(), action='launch'))
            run = self.wait()['runs'][0]
        self.assertEqual((run['status'], run['done'], run['skipped']), ('paused', 2, 1))
        return hub.sample.real/'runs/run'

    def test_resume_accepts_unchanged_inputs_and_rejects_unverifiable_legacy_run(self):
        folder = self.paused_run()
        path = folder/'manifest.json'
        original = path.read_bytes()
        legacy = json.loads(original)
        for item in legacy['images']:
            item.pop('image_revision')
        path.write_text(json.dumps(legacy))
        resume = dict(action='resume', sample='trial', name='run')
        self.hub.handle(resume)
        self.hub.jobs.submit(lambda: None).result(timeout=20)
        self.assertRegex(self.hub.error, 'older RELION run.*Start a new run')
        path.write_bytes(original)
        self.hub.handle(resume)
        run = self.wait()['runs'][0]
        self.assertEqual((run['done'], run['skipped'], run['picks']), (5, 1, 4))
        self.assertTrue((folder/'relion/coordinates.star').is_file())

    def test_resume_rejects_repaired_image_in_committed_prefix(self):
        folder = self.paused_run()
        original = (folder/'picks.jsonl').read_bytes()
        with mrcfile.open(self.data.project/self.data.files[1], 'r+') as image:
            image.data[:] = self.data.arrays[1]
        self.hub.handle(dict(action='resume', sample='trial', name='run'))
        self.hub.jobs.submit(lambda: None).result(timeout=20)
        self.assertRegex(self.hub.error, 'mic 1.mrc changed.*start a new run')
        self.assertEqual((folder/'picks.jsonl').read_bytes(), original)
        self.assertFalse((folder/'relion').exists())

    def test_previously_read_image_rechecked_before_star_export(self):
        folder = self.paused_run()
        update = self.hub.update
        def change(folder, **changes):
            update(folder, **changes)
            if changes.get('status') == 'verifying':
                with mrcfile.open(self.data.project/self.data.files[0], 'r+') as image:
                    image.data[:] = 0
        with patch.object(self.hub, 'update', change):
            self.hub.handle(dict(action='resume', sample='trial', name='run'))
            self.hub.jobs.submit(lambda: None).result(timeout=20)
        self.assertRegex(self.hub.error, 'mic 0.mrc changed')
        self.assertFalse((folder/'relion').exists())

    @patch('cs_bridge.client',side_effect=AssertionError('RELION must not contact CryoSPARC'))
    def test_gallery_to_full_star(self,client):
        hub=self.hub
        hub.connected=True
        first=hub.handle(dict(self.settings,action='gallery'))['gallery']
        changed=hub.handle(dict(action='gallery',token=first['token'],replace=[1]))['gallery']
        self.assertNotEqual(first['rows'][1]['uid'],changed['rows'][1]['uid'])
        hub.handle(dict(self.settings,action='prepare',gallery=dict(token=changed['token'],slots=[0,1]),fields=2))
        view=self.wait()['sample']
        self.assertEqual((view['fields'],view['count'],view['bridge']),(2,5,'relion'))
        self.assertEqual([r['uid'] for r in hub.sample.rows],[r['uid'] for r in changed['rows'][:2]])
        self.assertRaises(ValueError,hub.handle,dict(action='publish',sample='trial',workspace='W1',confirm=True))
        launch=self.detector_request()
        self.assertEqual(hub.handle(dict(launch,action='probe_run'))['count'],5)
        hub.handle(dict(launch,action='launch'))
        run=self.wait()['runs'][0]
        self.assertEqual((run['status'],run['done'],run['picks']),('completed',5,5))
        self.assertIsNone(run['cs_job'])
        output=hub.sample.real/'runs/run/relion'/run['relion_output']['coordinates']
        self.assertEqual([r['rlnMicrographName'] for r in star_table(output,'coordinate_files')],self.data.files)
        action=dict(action='publish_relion',name='run',sample='trial')
        self.assertRaises(ValueError,hub.handle,action)
        action['confirm']=True
        with patch.dict(os.environ,LIVE_PICKER_SERVER_WORKER='1'):
            self.assertRaisesRegex(ValueError,'read-only',hub.handle,action)
            self.assertRaisesRegex(ValueError,'read-only',hub.handle,
                                   dict(launch,action='launch',name='new',create_relion=True))
        with patch('relion_job.unavailable',return_value=None), patch('relion_job.publish') as write:
            write.side_effect=ValueError('Busy project')
            hub.handle(action)
            failed=self.wait()['runs'][0]
            self.assertEqual(failed['status'],'completed')
            self.assertIn('Busy project',failed['relion_error'])
            self.assertTrue(output.is_file())
            write.side_effect=None
            write.return_value=dict(job='External/job018',coordinates='External/job018/autopick.star')
            hub.handle(action)
            published=self.wait()['runs'][0]
            self.assertEqual(published['relion_job'],write.return_value)
            self.assertEqual(write.call_args.args[1],self.data.project)
            self.assertIsNone(published['relion_error'])
            self.assertRaises(ValueError,hub.handle,action)
        self.data.star.write_text(self.data.star.read_text()+'\n')
        with self.assertRaisesRegex(ValueError,'STAR changed'):
            hub.handle(dict(launch,action='probe_run'))
        client.assert_not_called()


if __name__=='__main__':
    unittest.main()
