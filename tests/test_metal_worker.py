# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the compiled detector cache without Apple hardware or Core ML."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import metal_worker as worker


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.cache, self.weights = self.root/'cache', self.root/'weights.npz'
        self.net = torch.nn.BatchNorm1d(2)
        self.enterContext(patch.object(worker.yolo, 'make_empty', return_value=self.net))
        self.enterContext(patch.object(worker, '_platform_key', return_value='host'))
        self.ct = Mock()
        self.ct.utils.compile_model.side_effect = self.compile
        self.loader = self.ct.models.CompiledMLModel
        self.predict = self.loader.return_value.predict
        self.predict.return_value = {'out':np.zeros(worker._OUTPUT, np.float32)}
        self.exporter = Mock()
        self.enterContext(patch.dict(sys.modules, {'coremltools':self.ct,
                                                   'metal_export':SimpleNamespace(Exporter=self.exporter)}))
        self.client = worker.Worker(self.cache)
        self.key = self.snapshot(1)

    def snapshot(self, revision):
        self.net.num_batches_tracked.fill_(revision)
        np.savez(self.weights, **{k:v.numpy() for k,v in self.net.state_dict().items()})
        return worker.yolo.state_id(self.net)

    def compile(self, package, destination_path):
        folder = Path(destination_path)
        folder.mkdir()
        (folder/'data').write_bytes(b'model')

    def test_warm_at_final_path_and_reopen_same_url_without_weights(self):
        self.assertFalse(self.client.prepare(self.key))
        self.assertTrue(self.client.prepare(self.key, self.weights))
        path = Path(self.loader.call_args.args[0])
        self.assertTrue(path.is_dir())
        self.assertEqual(self.loader.call_args.kwargs['compute_units'], self.ct.ComputeUnit.CPU_AND_NE)
        self.assertEqual(self.predict.call_args.args[0]['tiles'].shape, worker._INPUT)
        self.assertTrue(self.client.prepare(self.key))
        self.loader.assert_called_once()
        self.weights.unlink()
        self.assertTrue(worker.Worker(self.cache).prepare(self.key))
        self.assertEqual(self.loader.call_args.args[0], str(path))
        self.assertEqual(self.loader.call_count, 2)
        self.exporter.return_value.save.assert_called_once()
        with patch.object(worker, '_platform_key', return_value='changed'):
            self.assertFalse(worker.Worker(self.cache).prepare(self.key))

    def test_no_stale_predictions_and_bounded_cache(self):
        self.assertTrue(self.client.prepare(self.key, self.weights))
        second = self.snapshot(2)
        with patch.object(worker, '_LIMIT', 1):
            self.assertTrue(self.client.prepare(second, self.weights))
        self.assertFalse(self.client.prepare(self.key))
        tiles = np.zeros(worker._INPUT, np.float32)
        self.assertRaises(ValueError, self.client.predict, self.key, tiles)
        self.assertRaises(ValueError, self.client.predict, second, tiles[:1])
        self.assertEqual(self.client.predict(second, tiles).shape, worker._OUTPUT)
        self.exporter.assert_called_once()
        self.assertEqual(self.exporter.return_value.save.call_count, 2)

    def test_snapshot_validation_before_export(self):
        self.assertRaises(ValueError, self.client.prepare, '../x', self.weights)
        self.assertRaisesRegex(ValueError, 'revision', self.client.prepare, '0'*64, self.weights)
        arrays = {k:v.numpy() for k,v in self.net.state_dict().items()}
        for delta in [dict(extra=1),dict(weight=np.eye(2)),dict(weight=np.array([None],object)),
                      dict(weight=np.ones(2,np.float64)),dict(weight=np.array([1.,np.nan],np.float32))]:
            np.savez(self.weights, **(arrays|delta))
            self.assertRaises(ValueError, self.client.prepare, self.key, self.weights)
        self.exporter.assert_not_called()

    def test_cached_data_corruption_and_symlink_recovery(self):
        self.assertTrue(self.client.prepare(self.key, self.weights))
        data = Path(self.loader.call_args.args[0])/'data'
        data.write_bytes(b'other')
        client = worker.Worker(self.cache)
        self.assertFalse(client.prepare(self.key))
        self.loader.assert_called_once()
        self.assertTrue(client.prepare(self.key, self.weights))
        outside = self.root/'outside'
        data.rename(outside)
        data.symlink_to(outside)
        self.assertTrue(worker.Worker(self.cache).prepare(self.key, self.weights))
        self.assertEqual(self.ct.utils.compile_model.call_count, 3)
        self.assertFalse(data.is_symlink())
        self.assertEqual(outside.read_bytes(), b'model')

    def test_invalid_warmup_never_marked_ready(self):
        self.predict.return_value['out'][0,0,0] = np.nan
        self.assertRaises(ValueError, self.client.prepare, self.key, self.weights)
        self.assertFalse(self.client.prepare(self.key))
        self.assertRaises(ValueError, self.client.predict, self.key, np.zeros(worker._INPUT, np.float32))
