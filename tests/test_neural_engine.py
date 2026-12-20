# SPDX-License-Identifier: AGPL-3.0-only
"""Background preparation, device selection and the frozen production path."""
import json
import os
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch

import neural_engine as ne


class EngineTests(unittest.TestCase):
    def setUp(self):
        from unittest.mock import Mock
        self.client = Mock(model_id=None)
        self.client.child.poll.return_value = None
        self.client.prepare.side_effect = lambda mid, net: setattr(self.client, 'model_id', mid)
        self.start = self.enterContext(patch.object(ne, '_Client', return_value=self.client))
        self.engine = ne.Engine('private', delay=.01)
        self.addCleanup(self.engine.close)

    def wait(self, mid):
        end = time.monotonic() + 3
        while self.engine.status(mid)['state'] == 'preparing' and time.monotonic() < end:
            time.sleep(.01)
        return self.engine.status(mid)['state']

    def test_local_only(self):
        self.enterContext(patch.dict(os.environ, LIVE_PICKER_NEURAL_ENGINE='1', LIVE_PICKER_SERVER_WORKER='0'))
        with (patch.object(ne.sys, 'platform', 'darwin'), patch.object(ne.platform, 'machine', return_value='arm64'),
              patch.object(ne.platform, 'mac_ver', return_value=('14.0',)), patch.object(ne, 'version') as version):
            for device in ('cuda', 'cpu'):
                self.assertIsNone(ne.local_engine('.', device, False))
            self.assertIsNone(ne.local_engine('.', 'mps', True))
            for key, value in [('LIVE_PICKER_NEURAL_ENGINE', '0'), ('LIVE_PICKER_SERVER_WORKER', '1')]:
                with patch.dict(os.environ, {key:value}):
                    self.assertIsNone(ne.local_engine('.', 'mps', False))
            version.assert_not_called()
            version.side_effect = ne.PackageNotFoundError
            engine = ne.local_engine('.', 'mps', False)
            engine.prime()
            engine.review('id', object())
            self.assertEqual(engine.status('id')['state'], 'unavailable')
            self.start.assert_not_called()

    def test_invalidated_fit_is_never_offered(self):
        from threading import Event
        entered, release = Event(), Event()
        def slow(mid, net):
            entered.set()
            release.wait(3)
            self.client.model_id = mid

        self.client.prepare.side_effect = slow
        self.engine.prime()
        self.engine.review('old', object())
        self.assertTrue(entered.wait(3))
        try:
            self.engine.invalidate()
            self.assertEqual(self.engine.status('old')['state'], 'unavailable')
            self.engine.review('new', object())
            self.assertEqual(self.engine.status('new')['state'], 'preparing')
        finally:
            release.set()
        self.assertEqual(self.wait('new'), 'ready')
        self.assertEqual(self.engine.status('old')['state'], 'unavailable')
        self.assertEqual(self.client.prepare.call_count, 2)
        self.start.assert_called_once()

    def test_pending_edits_and_pinned_run(self):
        self.engine.delay = 30
        self.engine.review('draft', object())
        self.engine.invalidate()
        self.engine.delay = 0
        with self.engine.production('frozen', object()) as predict:
            self.engine.review('next', object())
            self.engine.review('next', object())
            self.assertEqual(self.engine.status('next')['state'], 'preparing')
            predict('tiles')
            self.client.predict.assert_called_once_with('frozen', 'tiles')
            self.assertEqual(self.client.model_id, 'frozen')
        self.assertEqual(self.wait('next'), 'ready')
        self.assertEqual([call.args[0] for call in self.client.prepare.call_args_list], ['frozen','next'])
        self.client.child.poll.return_value = 3
        self.assertEqual(self.engine.status('next')['state'], 'unavailable')

    def test_rejection_and_helper_failure(self):
        from types import SimpleNamespace
        self.engine.review('rejection', SimpleNamespace(rejection_projection=True))
        self.assertEqual(self.engine.status('rejection')['state'], 'unavailable')
        self.start.assert_not_called()
        self.client.prepare.side_effect = OSError('test failure')
        with patch('sys.stderr'):
            self.engine.review('model', object())
            self.assertEqual(self.wait('model'), 'unavailable')
        self.client.close.assert_called_once()
        self.client.prepare.side_effect = None
        self.client.predict.side_effect = BrokenPipeError()
        with self.assertRaisesRegex(RuntimeError, 'Resume'):
            with self.engine.production('model', object()) as predict:
                predict('tiles')


class TileTests(unittest.TestCase):
    def test_tile_batches_do_not_alias_or_reuse_padding(self):
        client = ne._Client.__new__(ne._Client)
        client.tiles, client.result = ne._arrays(bytearray(ne._SIZE))
        def answer(action, mid):
            self.assertEqual((action, mid), ('predict', 'model'))
            client.result[:] = client.tiles[:, :1, :1, 0]
            return True
        client._request = answer
        tiles = torch.arange(1, 12, dtype=torch.float32)[:, None, None, None].expand(11, 3, 320, 320)
        result = client.predict('model', tiles)
        self.assertEqual(tuple(result.shape), (11, 5, 2100))
        client.result.fill(-1)
        self.assertEqual(result[:, 4, 0].tolist(), list(range(1, 12)))
        self.assertFalse(client.tiles[3:].any())


@unittest.skipUnless(os.environ.get('LIVE_PICKER_TEST_ANE') == '1',
                     'opt in on a Mac with Core ML and verified YOLO11n weights')
class AppleProductionTests(unittest.TestCase):
    def test_relion_restart(self):
        from relion_star import star_table
        from teach_session import TeachingRoom
        import teach_yolo as y
        import test_relion_hub

        fixture = test_relion_hub.RelionHubTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        hub = fixture.hub
        hub.device = 'mps'
        hub.neural_engine = ne.local_engine(hub.root, hub.device, False)
        self.assertFalse(hub.neural_engine.issue)
        self.addCleanup(hub.neural_engine.close)
        room = TeachingRoom(device=hub.device, hub=hub)
        hub.handle(dict(fixture.settings, action='prepare'))
        fixture.wait()
        s = room.get('trial')
        s.edit(dict(op='add', field=0, sample='trial', version=s.version,
                    kind='positive', x=125., y=122.))
        with patch.object(y, 'STEPS', 4):
            result = s.score(dict(sample='trial', version=s.version, field=1, engine='C', input='raw'))
        self.assertEqual(result['info']['device'], 'mps')
        mid = result['info']['model_id']
        req = dict(sample='trial', job=fixture.data.job, encoder='yolo', threshold=.1,
                   version=s.version, input='raw', model_id=mid, diameter=62., gpu_ids=[0])
        runs = hub.sample.real/'runs'

        def run(name, coreml, **options):
            hub.handle(dict(req, action='launch', name=name, **options))
            fixture.wait()
            cfg = json.loads((runs/name/'config.json').read_text())
            self.assertIs(cfg['neural_engine'], coreml)
            return hub.runs[name]

        with patch.object(hub.neural_engine, 'status', return_value=dict(state='preparing')):
            fallback = run('early', False)
        self.assertEqual(fallback['status'], 'completed')
        self.assertIn('preparing', fallback['inference_note'])
        end = time.monotonic() + 90
        while (hub.status()['sample']['neural_engine']['state'] == 'preparing'
               and time.monotonic() < end):
            time.sleep(.1)
        self.assertEqual(hub.status()['sample']['neural_engine']['state'], 'ready')
        self.assertEqual(run('metal', False, neural_engine=False)['status'], 'completed')
        self.assertEqual((runs/'early'/'picks.jsonl').read_bytes(),
                         (runs/'metal'/'picks.jsonl').read_bytes())
        record = run('apple', True)
        self.assertEqual((record['status'], record['done']), ('completed', 5))
        self.assertGreater(record['picks'], 0)
        out = runs/'apple'/'relion'/record['relion_output']['coordinates']
        self.assertEqual([r['rlnMicrographName'] for r in star_table(out, 'coordinate_files')],
                         fixture.data.files)

        hub.batch_size = 1
        update = hub.update
        def pause(folder, **changes):
            update(folder, **changes)
            if changes.get('done', 0):
                hub.paused.set()
        with patch.object(hub, 'update', side_effect=pause):
            partial = run('resume', True)
        self.assertEqual(partial['status'], 'paused')
        self.assertTrue(0 < partial['done'] < 5)
        hub.neural_engine.close()
        hub.neural_engine = ne.local_engine(hub.root, hub.device, False)
        s.neural_engine = hub.neural_engine
        self.addCleanup(hub.neural_engine.close)
        with patch('yolo_production._arrays', side_effect=AssertionError('expected compiled cache hit')):
            hub.handle(dict(action='resume', sample='trial', name='resume'))
            fixture.wait()
        self.assertEqual(hub.runs['resume']['status'], 'completed')
        self.assertEqual((runs/'apple'/'picks.jsonl').read_bytes(),
                         (runs/'resume'/'picks.jsonl').read_bytes())

        # A saved model used on a new sample must reuse the same compiled detector.
        s.edit(dict(op='save_model', name='Detector', sample='trial', version=s.version,
                    model_id=mid, input='raw'))
        hub.handle(dict(fixture.settings, name='another', action='prepare'))
        fixture.wait()
        other = room.get('another')
        other.edit(dict(op='start_model', sample='another', version=other.version, model_id=mid))
        hub.neural_engine.close()
        hub.neural_engine = ne.local_engine(hub.root, hub.device, False)
        other.neural_engine = hub.neural_engine
        self.addCleanup(hub.neural_engine.close)
        with patch('yolo_production._arrays', side_effect=AssertionError('expected saved model cache hit')):
            info = other.score(dict(sample='another', version=other.version,
                                    field=1, engine='C', input='raw'))['info']
            self.assertEqual((info['model_id'], info['steps']), (mid, 0))
            end = time.monotonic() + 60
            while (hub.neural_engine.status(mid)['state'] == 'preparing'
                   and time.monotonic() < end):
                time.sleep(.1)
            self.assertEqual(hub.neural_engine.status(mid)['state'], 'ready')
