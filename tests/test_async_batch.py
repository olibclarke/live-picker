# SPDX-License-Identifier: AGPL-3.0-only
"""CPU checks for the default production pipeline without downloading weights."""
from contextlib import contextmanager, nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, current_thread, local
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import batch_runner
import filament_production
import filament_yolo
import teach_yolo
import yolo_production
from cs_bridge import UnusableImage


class Detector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    def forward(self, batch):
        # Equal scores, a duplicate, a weak pick and one in padding on the small grid.
        rows = batch.new_tensor([[12,13,86,60,120], [18,18,22,48,90],
                                 [1]*5, [1]*5, [.8,.8,.8,.1,.9]])
        return rows[None].expand(len(batch),-1,-1), None


class AsyncBatchTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, LIVE_PICKER_GPU_QUEUE=''))
        os.environ.pop('LIVE_PICKER_ASYNC_BATCH', None)
        self.images = np.random.default_rng(332).standard_normal((5, 96, 144), dtype=np.float32)
        self.images[:, 0, 0] = np.arange(len(self.images))
        self.items = [dict(uid=str(100+i), shape=[96,144], native_shape=[192,288],
                           psize_A=2., native_psize_A=1.) for i in range(len(self.images))]
        self.paused = Event()
        self.reads = []

    def run_batch(self, predictors, folder='async', bridge='cryosparc', **options):
        def read(i):
            self.reads.append(i)
            return self.images[i]

        dest = self.root/folder
        dest.mkdir(exist_ok=True)
        manifest = dict(bin=2, images=self.items, bridge=bridge)
        args = dict(read=read, net=None, diameter=178., threshold=.5, paused=self.paused, batch_size=2,
                    progress=lambda *_: None, predict_planes=predictors)
        return batch_runner.run(dest, manifest, **{**args, **options})

    def rows(self, folder='async'):
        return (self.root/folder/'picks.jsonl').read_bytes()

    def test_unusable_images_bypass_both_stages_and_keep_multi_device_order(self):
        bad = {0:'constant', 1:'nonfinite', 2:'constant'}
        prepared, predicted = [], []
        def read(i):
            if i in bad:
                raise UnusableImage(bad[i])
            return self.images[i]
        def replica(device):
            def predict(a, threshold):
                predicted.append(int(a[0,0]))
                return [dict(x=float(a[0,0]), y=8, score=.75, score_gap=.32)]
            def prepare(a):
                i = int(a[0,0])
                prepared.append(i)
                return i
            def deferred(a, threshold, i, *, exposure_uid):
                self.assertEqual(exposure_uid, self.items[i]['uid'])
                return lambda: predict(a, threshold)
            predict.device = device
            predict.score_gap_power = True
            predict.prepare_image = prepare
            predict.predict_deferred = deferred
            return predict
        replicas = [replica('cpu:0'), replica('cpu:1')]
        with patch.dict(os.environ, LIVE_PICKER_ASYNC_BATCH='0'):
            self.assertTrue(self.run_batch(replicas, 'sync', read=read))
        self.assertEqual(prepared, [])
        self.assertEqual(sorted(predicted), [3,4])
        predicted.clear()
        skipped = {}
        self.assertTrue(self.run_batch(replicas, read=read, read_workers=2, skipped=skipped))
        self.assertEqual(skipped, bad)
        self.assertEqual(sorted(prepared), [3,4])
        self.assertEqual(sorted(predicted), [3,4])
        self.assertEqual(self.rows(), self.rows('sync'))
        for i, row in enumerate(map(json.loads, self.rows().splitlines())):
            self.assertEqual(row['uid'], self.items[i]['uid'])
            self.assertEqual(row['score_gaps'], [] if i in bad else [.32])

    def test_single_replica_overlaps_both_cpu_stages_with_exclusive_forwards(self):
        started, prepared, decoding, following = (Event() for _ in range(4))
        worker = local()
        calls = []

        @contextmanager
        def slot(kind, *, cancel, device):
            self.assertEqual((kind, cancel, device), ('production', self.paused, 'cpu:0'))
            self.assertFalse(getattr(worker, 'active', False))
            worker.active = True
            try:
                yield True
            finally:
                worker.active = False

        def prepare(a):
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertTrue(current_thread().name.startswith('micrograph'))
            i = int(a[0,0])
            if i == 1:
                self.assertTrue(started.wait(5))
                prepared.set()
            return i

        def deferred(a, threshold, i, *, exposure_uid):
            self.assertTrue(worker.active and torch.is_inference_mode_enabled())
            self.assertEqual((a[0,0], threshold, exposure_uid), (i, .5, self.items[i]['uid']))
            calls.append(i)
            if i == 0:
                started.set()
                self.assertTrue(prepared.wait(5))
            if i == 1:
                self.assertTrue(decoding.wait(5))
                following.set()

            def decode():
                self.assertTrue(torch.is_inference_mode_enabled())
                self.assertFalse(getattr(worker, 'active', False))
                if i == 0:
                    decoding.set()
                    self.assertTrue(following.wait(5))
                return [dict(x=i, y=7, score=.9)]
            return decode

        def predict(*_):
            self.fail('Unexpected serial prediction')
        predict.device = 'cpu:0'
        predict.prepare_image = prepare
        predict.predict_deferred = deferred
        with patch.object(batch_runner.gpu_scheduler, 'slot', slot):
            self.assertTrue(self.run_batch([predict], batch_size=1))
        self.assertEqual(calls, list(range(len(self.items))))

    def test_decoder_failure_and_pause_commit_only_ordered_batches(self):
        later = Event()

        def replica(device):
            def predict(a, threshold):
                return [dict(x=float(a[0,0]), y=8, score=.75)]
            def deferred(a, threshold, i, *, exposure_uid):
                # Force the other device to reach the second batch before
                # the first one finishes. Only the complete prefix may land.
                if i == 0:
                    self.assertTrue(later.wait(5))
                def decode():
                    if i == 2:
                        later.set()
                    if i == 3 and fail:
                        raise RuntimeError('decoding failed')
                    return predict(a, threshold)
                return decode
            predict.device = device
            predict.prepare_image = lambda a: int(a[0,0])
            predict.predict_deferred = deferred
            return predict

        replicas = [replica('cpu:0'), replica('cpu:1')]
        fail = True
        with patch.dict(os.environ, LIVE_PICKER_ASYNC_BATCH='0'):
            self.assertTrue(self.run_batch(replicas, 'sync'))
        with self.assertRaisesRegex(RuntimeError, 'decoding failed'):
            self.run_batch(replicas)
        self.assertTrue(later.is_set())
        self.assertEqual(len(self.rows().splitlines()), 2)
        fail = False
        self.reads.clear()
        def pause(done, *_):
            if done == 4:
                self.paused.set()
        self.assertFalse(self.run_batch(replicas, progress=pause))
        self.assertTrue(set(self.reads).isdisjoint({0,1}))
        self.assertEqual(len(self.rows().splitlines()), 4)
        self.paused.clear()
        self.reads.clear()
        # Resume on a single device with overlap disabled.
        with patch.dict(os.environ, LIVE_PICKER_ASYNC_BATCH='0'):
            self.assertTrue(self.run_batch(replicas[:1]))
        self.assertEqual(self.reads, [4])
        self.assertEqual(self.rows(), self.rows('sync'))

    def test_all_replicas_must_support_both_stages(self):
        def replica(device):
            def predict(a, threshold):
                return [dict(x=float(a[0,0]), y=8, score=.75)]
            predict.device = device
            return predict

        def unexpected(*args, **kwargs):
            self.fail('Partially supported stages must not be called')

        staged, legacy = replica('cpu:0'), replica('cpu:1')
        staged.prepare_image = staged.predict_deferred = unexpected
        self.assertTrue(self.run_batch([legacy], 'legacy'))
        for hook in ('prepare_image', 'predict_deferred'):
            with self.subTest(hook=hook), patch.object(legacy, hook, unexpected, create=True):
                self.assertTrue(self.run_batch([staged, legacy], hook))
                self.assertEqual(self.rows(hook), self.rows('legacy'))

    def test_queued_pause_bounds_reads_and_never_starts_the_model(self):
        @contextmanager
        def paused_slot(kind, *, cancel, device):
            cancel.set()
            yield False

        def predict(*_, **kwargs):
            self.fail('A cancelled slot must not run either prediction path')
        predict.device = 'cpu:0'
        predict.prepare_image = lambda a: a
        predict.predict_deferred = predict
        with patch.object(batch_runner.gpu_scheduler, 'slot', paused_slot):
            self.assertFalse(self.run_batch([predict], batch_size=1))
        self.assertLessEqual(len(self.reads), 2)
        self.assertEqual(self.rows(), b'')

    def test_particle_replay_identical_after_resize_and_suppression(self):
        model = Detector()
        meta = dict(version=1, identity='test', labels_sha256='labels', model_id=teach_yolo.state_id(model),
                    recipe=teach_yolo.RECIPE, input='raw', diameter=178., diameter_px=89., psize_A=2.,
                    positives=3, negatives=0, strokes=0, fields=1)
        np.savez(self.root/'model.npz', metadata=yolo_production._metadata(meta), **yolo_production._arrays(model))
        with patch.object(teach_yolo, 'make_empty', return_value=Detector()):
            predict = yolo_production.load(self.root, meta, 'cpu')
        predict.device = 'cpu:0'
        with (patch.dict(os.environ, LIVE_PICKER_ASYNC_BATCH='0'),
              patch.object(predict, 'prepare_image', side_effect=AssertionError('opted out')),
              patch.object(predict, 'predict_deferred', side_effect=AssertionError('opted out'))):
            self.assertTrue(self.run_batch([predict], 'sync'))
        for folder, env in [('async', {}), ('explicit', {'LIVE_PICKER_ASYNC_BATCH':'1'})]:
            with (self.subTest(folder=folder), patch.dict(os.environ, env),
                  patch.object(predict, 'predict_deferred', wraps=predict.predict_deferred) as stage):
                self.assertTrue(self.run_batch([predict], folder, read_workers=2))
                self.assertEqual(stage.call_count, len(self.items))
                self.assertEqual(self.rows(folder), self.rows('sync'))
        self.assertTrue(all(len(json.loads(row)['xy']) == 2 for row in self.rows().splitlines()))
        self.assertTrue(self.run_batch([predict], 'bounded', batch_size=1,read_workers=1,prefetch=False))
        self.assertEqual(self.rows('bounded'), self.rows('sync'))

    def test_memory_budget_limits_parallel_reads_before_first_plane(self):
        fields = [dict(shape=[2048,2048],native_shape=[8192,8192])]*8
        def plan(available, device='cuda:2'):
            with (patch.object(teach_yolo,'_host_free',return_value=available*2**20),
                  patch.object(teach_yolo,'_cuda_free',return_value=8*2**30)):
                return yolo_production.memory_plan(dict(diameter_px=72), fields,[device],4,4)
        self.assertEqual(plan(8192),(4,4,True))
        self.assertEqual(plan(900),(1,1,True))
        self.assertEqual(plan(630),(1,1,False))
        with self.assertRaisesRegex(ValueError,'host memory'):
            plan(350)
        # Metal staging and the network workspace compete for unified memory.
        self.assertEqual(plan(8192,'mps'),(4,4,True))
        with self.assertRaisesRegex(ValueError,'host memory'):
            plan(1250,'mps')

    def test_hub_launch_stages_frozen_detector_on_real_mrc_input(self):
        # Exercise the browser launch handler, full-source read, actual model
        # loader and STAR export with a CPU stand-in for the selected card.
        from test_relion_hub import RelionHubTests
        fixture = RelionHubTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        hub = fixture.hub
        hub.handle(dict(fixture.settings, action='prepare'))
        fixture.wait()
        model = Detector()
        preview = dict(version=1, input='raw', model_id=teach_yolo.state_id(model), diameter=62.)
        session = SimpleNamespace(preview_yolo=preview, preview_unet=None, preview_template=None,
                                  start_model=None)
        hub.teaching = SimpleNamespace(owner=hub.sample, current=session)

        def snapshot(_, folder, **kwargs):
            pixel = hub.sample.psize
            meta = dict(preview, identity=hub.sample.identity[1], psize_A=pixel, diameter_px=62./pixel,
                        recipe=teach_yolo.RECIPE, labels_sha256='labels', fields=1, positives=1,
                        negatives=0, strokes=0)
            np.savez(folder/'model.npz', metadata=yolo_production._metadata(meta),
                     **yolo_production._arrays(model))
            return meta

        card = SimpleNamespace(device='cpu:0', label='Test card', id=0, key='test-key')
        with (patch('production_devices.select', return_value=[card]),
              patch.object(torch.cuda, 'device', side_effect=lambda _: nullcontext()),
              patch.object(yolo_production, 'snapshot', snapshot),
              patch.object(teach_yolo, 'make_empty', return_value=Detector()),
              patch.object(teach_yolo, 'predict', wraps=teach_yolo.predict) as predict):
            hub.handle(dict(action='launch', sample='trial', job=fixture.data.job,
                            encoder='yolo', name='run', threshold=.5, **preview))
            run = fixture.wait()['runs'][0]
        self.assertEqual((run['status'], run['done']), ('completed', len(fixture.data.files)))
        self.assertGreater(run['picks'], 0)
        self.assertEqual(predict.call_count, run['done'])
        self.assertTrue(all(c.kwargs.get('defer_nms') for c in predict.call_args_list))

    def test_filament_ridge_tracing_and_segment_metadata_match_both_bridges(self):
        meta = dict(method='yolo', diameter=16., psize_A=2., spacing=8., shape=[96,144],
                    threshold=.5, recipe=filament_production._recipe('yolo'))
        path = self.root/'model.npz'
        np.savez(path, metadata=json.dumps(meta), levels=np.arange(5.))
        meta['sha256'] = sha256(path.read_bytes()).hexdigest()

        def outputs(net, frame, **kwargs):
            out = np.zeros((3, *frame.pixels.shape), dtype=np.float32)
            out[0, 45:48, 10:-10] = 4.
            return out

        self.enterContext(patch.object(filament_yolo, 'create', return_value=torch.nn.Identity()))
        self.enterContext(patch.object(filament_yolo, 'outputs', outputs))
        for bridge in ('cryosparc', 'relion'):
            predict = filament_production.load(self.root, meta, keep_curve=bridge == 'relion')
            predict.device = 'cpu:0'
            opts = dict(bridge=bridge, diameter=16., spacing=8.)
            with patch.dict(os.environ, LIVE_PICKER_ASYNC_BATCH='0'):
                self.assertTrue(self.run_batch([predict], 'sync'+bridge, **opts))
            with patch.object(predict, 'predict_deferred', wraps=predict.predict_deferred) as stage:
                self.assertTrue(self.run_batch([predict], bridge, **opts))
                self.assertEqual([c.kwargs['exposure_uid'] for c in stage.call_args_list],
                                 [item['uid'] for item in self.items])
            self.assertEqual(self.rows(bridge), self.rows('sync'+bridge))
            self.assertTrue(any(json.loads(row)['xy'] for row in self.rows(bridge).splitlines()))
            def read(i):
                if i == 0:
                    raise UnusableImage('constant')
                return self.images[i]
            self.assertTrue(self.run_batch([predict], 'skip'+bridge, read=read, **opts))
            rows = self.rows('skip'+bridge).splitlines()
            self.assertEqual(json.loads(rows[0])['skip_reason'], 'constant')
            self.assertEqual(rows[1:], self.rows(bridge).splitlines()[1:])
