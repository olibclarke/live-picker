# SPDX-License-Identifier: AGPL-3.0-only
"""Static YOLO export checks, including optional Core ML conversion on CPU."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import metal_export as export
import teach_yolo


class ExportTests(unittest.TestCase):
    def test_attention_keeps_heads_and_tiles_separate(self):
        x = torch.arange(export.BATCH*128*4, dtype=torch.float32).view(export.BATCH, 128, 2, 2)
        a, b = x.chunk(2, dim=1)
        zero = torch.zeros_like(a)
        qkv = torch.cat([zero, a, zero, b], dim=1)
        layer = SimpleNamespace(qkv=lambda _: qkv, scale=1., pe=lambda v: v, proj=lambda z: z)
        # With zero queries and keys, each attended channel is its spatial mean.
        torch.testing.assert_close(export._attention(layer, x), x + x.mean((2, 3), keepdim=True))

    def test_folding_uses_updated_batch_statistics(self):
        state = {'a.conv.weight': np.ones((2, 3, 1, 1), dtype=np.float32),
                 'a.bn.weight': np.array([2., -3.]), 'a.bn.bias': np.array([1., 2.]),
                 'a.bn.running_mean': np.array([3., 4.]), 'a.bn.running_var': np.array([.75, 2.])}
        folded = export._fold(state, 'a.conv', {'a.bn': .25})
        np.testing.assert_array_equal(folded['weight'][:, :, 0, 0], [[2.]*3, [-2.]*3])
        np.testing.assert_array_equal(folded['bias'], [-5., 10.])

    def test_incompatible_template_retries_with_a_clean_destination(self):
        net = torch.nn.Linear(3, 1)
        def broken(state, path):
            path.mkdir()
            (path/'incomplete').touch()
            raise RuntimeError('Unsupported storage format')
        def fresh(path):
            Path(path).mkdir()
            (Path(path)/'fresh').touch()
        model = SimpleNamespace(save=fresh)
        template = Mock()
        template.save.side_effect = broken
        with (TemporaryDirectory() as tmp, patch.object(teach_yolo, 'make_empty', return_value=net),
              patch.object(export, '_convert', return_value=(model, [])) as convert,
              patch.object(export, '_Template', side_effect=[template, ImportError()])):
            engine = export.Exporter()
            for i in range(2):
                path = Path(tmp)/f'{i}.mlpackage'
                engine.save(net.state_dict(), path)
                self.assertEqual(list(path.iterdir()), [path/'fresh'])
            self.assertEqual(convert.call_count, 2)
            self.assertIsNone(engine._template)
            with self.assertRaises(ValueError):
                engine.save(net.state_dict(), path)
            self.assertTrue((path/'fresh').is_file())

    def test_rejects_incompatible_state_before_conversion(self):
        net = torch.nn.Linear(3, 1)
        with (TemporaryDirectory() as tmp, patch.object(teach_yolo, 'make_empty', return_value=net),
              patch.object(export, '_convert') as convert):
            engine = export.Exporter()
            path = Path(tmp)/'model.mlpackage'
            for extra in (dict(rejection_projection=torch.zeros(1)), dict(weight=torch.zeros(2, 3)),
                          dict(bias=torch.zeros(1, dtype=torch.float64))):
                with self.assertRaisesRegex(ValueError, 'single-species'):
                    engine.save({**net.state_dict(), **extra}, path)
            convert.assert_not_called()
            self.assertFalse(path.exists())

    @unittest.skipUnless(find_spec('coremltools') and not teach_yolo._requirements('cpu'),
                         'requires optional Core ML and YOLO libraries')
    def test_template_matches_fresh_export(self):
        import coremltools as ct

        if ct.__version__ != '9.0':
            self.skipTest('The optimized weight layout requires coremltools 9.0.')
        with torch.random.fork_rng(devices=[]), TemporaryDirectory() as tmp:
            torch.random.default_generator.manual_seed(51)
            state = teach_yolo.make_empty('cpu').state_dict()
            def perturb():
                # Distinct weights avoid deduplication of untrained zero biases.
                for tensor in state.values():
                    if tensor.is_floating_point():
                        tensor.add_(torch.randn_like(tensor)*.001)
            engine = export.Exporter()
            perturb()
            engine.save(state, Path(tmp)/'original.mlpackage')
            self.assertIsNotNone(engine._template)
            perturb()
            fast, fresh = Path(tmp)/'fast.mlpackage', Path(tmp)/'fresh.mlpackage'
            with patch.object(export, '_convert', side_effect=AssertionError('Unexpected reconversion')):
                engine.save(state, fast)
            export.Exporter().save(state, fresh)
            self.assertTrue(ct.utils.load_spec(str(fast)) == ct.utils.load_spec(str(fresh)),
                            'Core ML graph differs from a fresh conversion')
            weights = 'Data/com.apple.CoreML/weights/weight.bin'
            self.assertTrue((fast/weights).read_bytes() == (fresh/weights).read_bytes(),
                            'External Core ML weights differ from a fresh conversion')
