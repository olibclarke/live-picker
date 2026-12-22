# SPDX-License-Identifier: AGPL-3.0-only
"""Disconnected tests of streaming inference, pixel geometry and crash recovery."""
from contextlib import contextmanager, nullcontext
import hashlib
import json
from pathlib import Path
import tempfile
from threading import Event, current_thread, local
import unittest
from unittest.mock import patch

import numpy as np
import torch

import batch_runner
from cs_bridge import UnusableImage, read_picks, skip_summary
from model import Picker
from real_picker import binned_input, peaks
from sample_model import local_plane


class FixedPeaks(torch.nn.Module):
    """One real centre and one maximum in the padded bottom-right cell."""
    def forward(self, images):
        assert torch.is_inference_mode_enabled() and not self.training
        n, _, h, w = images.shape
        logits = images.new_full((n, 2, h//2, w//2), -30)
        logits[:, 0, 5, 5] = 5.
        logits[:, 0, -1, -1] = 6.
        return logits


class BatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root/"picks.jsonl"
        self.items = [dict(uid=str(2**64-1-i), shape=[89,115], native_shape=[269,346],
                           psize_A=3.) for i in range(5)]
        self.manifest = dict(images=self.items, bin=3)
        self.arrays = np.random.default_rng(418).normal(size=(5,89,115)).astype(np.float32)
        self.paused = Event()
        self.reports, self.reads = [], []

    def read(self, i):
        self.assertTrue(current_thread().name.startswith("micrograph"))
        self.reads.append(i)
        return self.arrays[i]

    def invoke(self, **kwargs):
        options = dict(net=FixedPeaks(), read=self.read, diameter=110., threshold=.70,
                       paused=self.paused, progress=lambda *r: self.reports.append(r), batch_size=2)
        options.update(kwargs)
        return batch_runner.run(self.root, self.manifest, **options)

    def replicas(self, predict):
        def replica(device):
            def run(image, threshold, **kwargs):
                self.assertTrue(torch.is_inference_mode_enabled())
                return predict(image, threshold, **kwargs)
            run.device = device
            return run
        return [replica("cpu:0"), replica("cpu:1")]

    def test_parallel_devices_overlap_and_preserve_scores_and_source_order(self):
        self.arrays[:,0,0] = np.arange(5)
        following = Event()
        context = local()
        owners = {}
        calls = []

        @contextmanager
        def cuda_scope(device):
            context.device = str(device)
            try:
                yield
            finally:
                del context.device

        @contextmanager
        def slot(kind, *, cancel, device):
            self.assertEqual((kind, cancel, device), ('production', self.paused, context.device))
            self.assertIs(owners.setdefault(device, current_thread()), current_thread())
            yield True

        def predict(image, threshold):
            self.assertEqual(threshold, .70)
            i = int(image[0,0])
            if i == 0:
                self.assertTrue(following.wait(5))
            calls.append(i)
            if i == 2:
                following.set()
            return [dict(x=i, y=4, score=.9, score_gap=(i-2)/4)]

        predictors = self.replicas(predict)
        for n, replica in enumerate(predictors):
            replica.device = f'cuda:{n}'
            replica.score_gap_power = True
        with (patch.object(torch.cuda, 'device', cuda_scope),
              patch.object(batch_runner.gpu_scheduler, 'slot', slot)):
            self.assertTrue(self.invoke(net=None, predict_planes=predictors, batch_size=1))
        self.assertEqual(set(owners), {'cuda:0','cuda:1'})
        self.assertEqual(len(set(owners.values())),2)
        self.assertLess(calls.index(2),calls.index(0))
        self.assertEqual(sorted(calls),list(range(5)))
        self.assertEqual(self.reports,[(0,5,0),(2,5,2),(4,5,4),(5,5,5)])
        rows = [json.loads(line) for line in self.path.read_text().splitlines()]
        self.assertEqual([row['uid'] for row in rows], [item['uid'] for item in self.items])
        self.assertEqual([row['score_gaps'] for row in rows], [[(i-2)/4] for i in range(5)])

    def test_parallel_failure_pause_and_resume_match_serial_bytes(self):
        self.arrays[:,0,0] = np.arange(5)
        def predict(image, threshold):
            i = int(image[0,0])
            return [dict(x=i, y=12, score=.84, combined=.5+i/10)]
        predict.combined = True
        with tempfile.TemporaryDirectory() as tmp, patch.object(self,'root',Path(tmp)):
            self.assertTrue(self.invoke(net=None,predict_plane=predict))
            expected = (self.root/'picks.jsonl').read_bytes()

        def interrupted(image, threshold):
            if image[0,0]==3:
                raise RuntimeError('inference failed')
            return predict(image,threshold)
        broken, ready = self.replicas(interrupted), self.replicas(predict)
        for replica in broken+ready:
            replica.combined = True
        def pause(done, *_):
            if done==4:
                self.paused.set()
        with patch.object(batch_runner.gpu_scheduler,'slot',side_effect=lambda *a,**kw: nullcontext(True)):
            with self.assertRaisesRegex(RuntimeError,'inference failed'):
                self.invoke(net=None,predict_planes=broken)
            self.assertEqual(self.reports[-1], (2,5,2))
            self.assertEqual(len(self.path.read_bytes().splitlines()), 2)
            self.reads.clear()
            self.assertFalse(self.invoke(net=None,predict_planes=ready,progress=pause))
            self.assertEqual(len(self.path.read_bytes().splitlines()), 4)
            self.assertTrue(set(self.reads).isdisjoint({0,1}))
            self.reads.clear()
            self.paused.clear()
            self.assertTrue(self.invoke(net=None,predict_planes=ready[:1]))
            self.assertEqual(self.reads,[4])
            self.assertEqual(self.path.read_bytes(),expected)

    def test_parallel_pause_bounds_prefetch_and_drops_unfinished_batch(self):
        def predict(image,threshold):
            self.paused.set()
            return []
        with patch.object(batch_runner.gpu_scheduler,'slot',side_effect=lambda *a,**kw: nullcontext(True)):
            self.assertFalse(self.invoke(net=None,predict_planes=self.replicas(predict)))
        self.assertLessEqual(len(self.reads),4)
        self.assertEqual(self.reports,[(0,5,0)])
        self.assertEqual(self.path.read_bytes(),b'')

    def test_parallel_filaments_pass_exposure_uids_and_retain_segment_metadata(self):
        self.arrays[:,0,0] = np.arange(5)
        for item in self.items:
            item['native_psize_A'] = 1.
        def predict(image, threshold, *, exposure_uid):
            i = int(image[0,0])
            self.assertEqual(exposure_uid,self.items[i]['uid'])
            return [dict(id='track',score=.8,points=[[3,i],[5,i],[7,i]])]
        for bridge in ('cryosparc','relion'):
            with (self.subTest(bridge=bridge), tempfile.TemporaryDirectory() as tmp,
                  patch.object(self,'root',Path(tmp)), patch.dict(self.manifest,bridge=bridge),
                  patch.object(batch_runner.gpu_scheduler,'slot',side_effect=AssertionError('nested slot'))):
                opts = dict(net=None, predict_planes=self.replicas(predict), spacing=6., threshold=0.)
                self.assertTrue(self.invoke(**opts))
                self.assertTrue(self.invoke(**opts))  # recheck committed segments
                self.assertEqual(self.reports[-1],(5,5,15,5))
                records = (self.root/'picks.jsonl').read_text().splitlines()
                self.assertEqual([json.loads(r)['uid'] for r in records], [m['uid'] for m in self.items])

    def test_invalid_parallel_models_fail_before_opening_checkpoint(self):
        first, second = self.replicas(lambda *_: [])
        for invalid in ([], [first,first], [None], [lambda *_: []]):
            with self.assertRaises(ValueError):
                self.invoke(net=None,predict_planes=invalid)
        with self.assertRaises(ValueError):
            self.invoke(net=None,predict_planes=[first],predict_plane=second)
        with self.assertRaises(ValueError):
            self.invoke(predict_planes=[first])
        for key in ('score_gap_power', 'combined'):
            with patch.object(second,key,True,create=True), self.assertRaisesRegex(ValueError,'scoring'):
                self.invoke(net=None,predict_planes=[first,second])
        self.assertFalse(self.path.exists())
        self.assertFalse(self.reads)

    def test_resume_checksum_partial_tail_and_native_centres(self):
        def pause(*report):
            self.reports.append(report)
            if report[0] == 2:
                self.paused.set()
        self.assertFalse(self.invoke(progress=pause))
        self.assertEqual(self.reports, [(0,5,0),(2,5,2)])
        self.assertLessEqual(len(self.reads), 4)
        with self.path.open("ab") as f:
            f.write(b'{"uid":"unfinished')
        self.reads.clear()
        self.paused.clear()
        self.assertTrue(self.invoke())
        self.assertEqual(self.reads, [2,3,4])
        self.assertEqual(self.reports[-3:], [(2,5,2),(4,5,4),(5,5,5)])
        data = self.path.read_bytes()
        state = json.loads((self.root/"picks.commit.json").read_text())
        self.assertEqual(state, dict(size=len(data), sha256=hashlib.sha256(data).hexdigest(), done=5, picks=5))
        # The highest score (logit 6) belongs to a padded cell and must be dropped.
        for line in data.splitlines():
            self.assertEqual(json.loads(line)["scores"], [torch.tensor(5.).sigmoid().item()])
        rows, xy, _ = read_picks(self.path, self.items)
        np.testing.assert_array_equal(rows, np.arange(5))
        np.testing.assert_allclose((xy*[346,269]+.5)/3-.5, 44, atol=1e-5)
        self.reads.clear()
        self.assertTrue(self.invoke())
        self.assertEqual(self.reads, [])
        self.assertEqual(data, self.path.read_bytes())

    def test_parallel_preparation_keeps_manifest_order_and_commits_whole_batches(self):
        second=Event()
        seen=[]
        def out_of_order(i):
            if i==0:
                self.assertTrue(second.wait(5))
            if i==1:
                second.set()
            if i==3:
                raise ValueError('failed image')
            return self.read(i)
        def plane(a,threshold):
            seen.append(float(a[0,0]))
            return []
        opts=dict(net=None,predict_plane=plane,read_workers=2)
        with self.assertRaisesRegex(ValueError,'failed image'):
            self.invoke(read=out_of_order,**opts)
        self.assertEqual(self.reports[-1],(2,5,0))
        self.assertTrue(self.invoke(**opts))
        self.assertEqual(seen,self.arrays[:,0,0].tolist())
        rows=[json.loads(line) for line in self.path.read_text().splitlines()]
        self.assertEqual([r['uid'] for r in rows],[i['uid'] for i in self.items])

    def test_slow_first_file_does_not_hold_up_following_batch(self):
        following=Event()
        def read(i):
            if i==0:
                self.assertTrue(following.wait(5))
            if i==4:
                following.set()
            return self.read(i)
        seen=[]
        def plane(a,threshold):
            seen.append(float(a[0,0]))
            return []
        self.assertTrue(self.invoke(read=read, net=None, predict_plane=plane, batch_size=4, read_workers=4))
        self.assertEqual(seen,self.arrays[:,0,0].tolist())
        self.assertEqual(self.reports,[(0,5,0),(4,5,0),(5,5,0)])

    def test_paused_at_start_and_zero_picks(self):
        self.paused.set()
        self.assertFalse(self.invoke())
        self.assertFalse(self.reads)
        self.paused.clear()
        self.assertTrue(self.invoke(threshold=1.))
        self.assertEqual([json.loads(line) for line in self.path.read_text().splitlines()],
                         [dict(uid=item["uid"], xy=[], scores=[]) for item in self.items])
        self.assertEqual(self.reports[-1], (5,5,0))

    def test_skipped_inputs_survive_pause_and_export_in_manifest_order(self):
        bad = {0:'constant', 1:'nonfinite', 3:'constant'}
        skipped = {}
        def read(i):
            if i in bad:
                raise UnusableImage(bad[i])
            return self.read(i)
        def report(done, total, picks):
            self.assertEqual(skipped, {i:r for i,r in bad.items() if i < done})
            self.reports.append((done, total, picks))
            if done == 2 and len(self.reports) == 2:
                self.paused.set()
        def annotate(images, fields, pixel):
            self.assertEqual(len(images), 1)
            fields[0][0]['overlap'] = .3
        options = dict(read=read, progress=report, overlap_scorer=annotate)
        self.assertFalse(self.invoke(**options, skipped=skipped))
        self.assertEqual(skipped, {0:'constant', 1:'nonfinite'})
        self.paused.clear()
        skipped = {}
        self.assertTrue(self.invoke(**options, skipped=skipped, prefetch=False))
        self.assertEqual(self.reports, [(0,5,0), (2,5,0), (2,5,0), (4,5,1), (5,5,2)])
        self.assertEqual(skipped, bad)
        events = list(map(json.loads, self.path.read_text().splitlines()))
        for i, event in enumerate(events):
            if i in bad:
                self.assertEqual(event, dict(uid=self.items[i]['uid'], xy=[], scores=[],
                                             overlap=[], skip_reason=bad[i]))
            else:
                self.assertNotIn('skip_reason', event)
        exported = {}
        rows, _, _ = read_picks(self.path, self.items, complete=True, skipped=exported)
        np.testing.assert_array_equal(rows, [2, 4])
        self.assertEqual(exported, bad)

    def test_saved_planes_skip_unusable_pixels_and_preserve_masks(self):
        self.arrays[:2].fill(.1)
        self.arrays[1,0,0] = np.nextafter(self.arrays[1,0,0], np.float32(1))
        self.arrays[2,1,1] = np.nan
        self.arrays[3] *= 1.e-26  # genuine contrast even when float32 variance underflows
        for i, item in enumerate(self.items):
            item.update(raw=f'{i}.npy', source_index=30+i)
            np.save(self.root/item['raw'], self.arrays[i])
        def read(i):
            return local_plane(self.root, self.items[i], 'raw')
        seen = []
        def predict(a, threshold):
            seen.append(a)
            return [dict(x=12, y=9, score=.85)]
        skipped = {}
        self.assertTrue(self.invoke(net=None, read=read, predict_plane=predict, skipped=skipped))
        np.testing.assert_array_equal(seen, self.arrays[3:])
        self.assertEqual(skipped, {0:'constant', 1:'near_constant', 2:'nonfinite'})
        self.assertIn('Nearly constant pixels at source index 31', skip_summary(skipped, self.items))
        exported = {}
        rows, _, _ = read_picks(self.path, self.items, complete=True, skipped=exported)
        np.testing.assert_array_equal(rows, [3,4])
        self.assertEqual(exported, skipped)
        mask = np.ones(self.items[0]['shape'], bool)
        np.save(self.root/'mask.npy', mask)
        item = dict(self.items[0], mask='mask.npy')
        np.testing.assert_array_equal(local_plane(self.root, item, 'mask'), mask)
        # A corrupt archive is still an error, never a skippable plane.
        np.save(self.root/item['raw'], mask)
        with self.assertRaises(ValueError) as caught:
            read(0)
        self.assertNotIsInstance(caught.exception, UnusableImage)

    def test_skips_preserve_filament_schema_and_exposure_uids(self):
        self.arrays[:,0,0] = np.arange(5)
        for item in self.items:
            item['native_psize_A'] = 1.
        def read(i):
            if i in (0, 3):
                raise UnusableImage('nonfinite')
            return self.read(i)
        def predict(image, threshold, *, exposure_uid):
            i = int(image[0,0])
            self.assertEqual(exposure_uid, self.items[i]['uid'])
            return [dict(id='track', score=.8, points=[[3,i],[5,i],[7,i]])]
        for bridge in ('cryosparc', 'relion'):
            with (self.subTest(bridge=bridge), tempfile.TemporaryDirectory() as tmp,
                  patch.object(self, 'root', Path(tmp)), patch.dict(self.manifest, bridge=bridge)):
                opts = dict(net=None, read=read, predict_plane=predict, spacing=6.,
                            filament_axes=dict(filament_power='wiggle'))
                self.assertTrue(self.invoke(**opts))
                skipped = {}
                self.assertTrue(self.invoke(**opts, skipped=skipped))
                self.assertEqual(skipped, {0:'nonfinite', 3:'nonfinite'})
                self.assertEqual(self.reports[-1], (5,5,9,3))
                path = self.root/'picks.jsonl'
                events = list(map(json.loads, path.read_text().splitlines()))
                for i in skipped:
                    self.assertEqual(events[i]['xy'], [])
                    self.assertEqual(events[i]['filament'], {k:[] for k in events[1]['filament']})
                if bridge == 'cryosparc':
                    rows, _, _, stats = read_picks(path, self.items, complete=True, with_scores=True)
                    np.testing.assert_array_equal(rows, np.repeat([1,2,4], 3))
                    self.assertEqual(stats['filament_axes']['filament_power'], 'wiggle')

    def test_unusable_inputs_cannot_complete_an_entirely_bad_run(self):
        def unusable(*_):
            raise UnusableImage('constant')
        with self.assertRaisesRegex(ValueError, 'No usable micrographs'):
            self.invoke(read=unusable)
        self.assertEqual(self.reports[-1], (4,5,0))
        self.assertEqual(len(self.path.read_text().splitlines()), 4)
        # Even a reader-style exception from inference must propagate.
        with self.assertRaises(UnusableImage):
            self.invoke(net=None, predict_plane=unusable)
        self.assertTrue(self.invoke())
        self.assertEqual(self.reports[-1], (5,5,1))

    def write_prefix(self, rows):
        data = b"".join((json.dumps(row)+"\n").encode() for row in rows)
        self.path.write_bytes(data)
        state = dict(size=len(data), sha256=hashlib.sha256(data).hexdigest(),
                     done=len(rows), picks=sum(len(row["xy"]) for row in rows))
        (self.root/"picks.commit.json").write_text(json.dumps(state))
        return data

    def test_invalid_skip_records_rejected_even_with_matching_checksum(self):
        row = dict(uid=self.items[0]['uid'], xy=[], scores=[], skip_reason='constant')
        for bad in (dict(row, skip_reason='missing'), dict(row, xy=[[.1,.2]], scores=[.9])):
            data = self.write_prefix([bad])
            with self.assertRaisesRegex(ValueError, 'skipped micrograph'):
                self.invoke()
            self.assertEqual(self.path.read_bytes(), data)
        self.assertFalse(self.reads)

    def test_legacy_resume_and_reopen_never_mix_formats(self):
        prefix = self.write_prefix([dict(uid=self.items[0]["uid"], xy=[]),
                                    dict(uid=self.items[1]["uid"], xy=[[.1,.2]])])
        with self.assertRaisesRegex(ValueError,"overlap"):
            self.invoke(overlap_scorer=lambda *_: None)
        self.assertTrue(self.invoke())
        self.assertEqual(self.reads, [2,3,4])
        self.assertTrue(self.path.read_bytes().startswith(prefix))
        rows = list(map(json.loads, self.path.read_text().splitlines()))
        self.assertEqual(len(rows), 5)
        self.assertTrue(all(set(row) == {"uid", "xy"} for row in rows))
        self.assertTrue(self.invoke())
        self.assertEqual(self.reports[-1], (5,5,4))

    def test_reject_mixed_or_invalid_scores_before_resume(self):
        first = dict(uid=self.items[0]["uid"], xy=[], scores=[])
        second = dict(uid=self.items[1]["uid"], xy=[[.1,.2]])
        for bad in ({}, {"scores":[]}, {"scores":[.1,.2]}, {"scores":None},
                    {"scores":[float("nan")]}, {"scores":[1.1]}):
            data = self.write_prefix([first, {**second,**bad}])
            with self.assertRaisesRegex(ValueError, "score"):
                self.invoke()
            self.assertEqual(self.path.read_bytes(),data)
        self.assertFalse(self.reads)

    def test_exact_score_order_after_filtering_and_range_check(self):
        points = [dict(x=0,y=0,score=1.), dict(x=115,y=0,score=.97),
                  dict(x=12,y=50,score=.8145679235458374), dict(x=100,y=89,score=.4),
                  dict(x=114,y=88,score=0.)]
        line, count = batch_runner._row(self.items[0], points, 3)
        self.assertEqual(count, 3)
        record = json.loads(line)
        self.assertEqual(record["scores"], [1.,.8145679235458374,0.])
        xy = (np.asarray(record["xy"])*[346,269]+.5)/3-.5
        np.testing.assert_allclose(xy, [[0,0],[12,50],[114,88]], atol=1e-10)
        for value in (float("inf"), float("nan"), -.01, 1.001, True, "0.5"):
            with self.assertRaisesRegex(ValueError, "score"):
                batch_runner._row(self.items[0], [dict(x=2, y=3, score=value)], 3)
            with self.assertRaisesRegex(ValueError, "overlap"):
                batch_runner._row(self.items[0], [dict(x=2, y=3, score=.8, overlap=value)], 3, overlap=True)

    def test_overlap_scores_follow_order_across_resume(self):
        seen = []
        def annotate(images,fields,pixel):
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertEqual(pixel,3.)
            self.assertEqual(len(images),len(fields))
            for image, row in zip(images,fields,strict=True):
                torch.testing.assert_close(image,binned_input(self.arrays[len(seen)])[0])
                self.assertEqual(len(row),1)
                row[0]["overlap"] = np.float32(len(seen)/4)
                seen.append(row[0]["score"])
        def pause(done,*_):
            if done==2:
                self.paused.set()
        self.assertFalse(self.invoke(progress=pause,overlap_scorer=annotate))
        self.paused.clear()
        with self.assertRaisesRegex(ValueError,"overlap"):
            self.invoke()
        self.assertTrue(self.invoke(overlap_scorer=annotate))
        rows = list(map(json.loads,self.path.read_text().splitlines()))
        self.assertEqual([r["scores"] for r in rows],[[value] for value in seen])
        self.assertEqual([r["overlap"] for r in rows],[[i/4] for i in range(5)])

    def test_signed_gaps_follow_scores_across_empty_rows_and_resume(self):
        seen = []
        delta = .75 - float(np.float32(1e-8))
        def predict(a, threshold):
            seen.append(float(a[0, 0]))
            if len(seen) % 2:
                return []
            return [dict(x=0, y=0, score=.75, score_gap=delta),
                    dict(x=115, y=0, score=.9, score_gap=.5),  # padded, discard
                    dict(x=12, y=50, score=.8, score_gap=0.),
                    dict(x=114, y=88, score=.72, score_gap=-.23)]
        predict.score_gap_power = True
        def pause(done, *_):
            if done == 2:
                self.paused.set()
        self.assertFalse(self.invoke(net=None, predict_plane=predict, progress=pause))
        prefix = self.path.read_bytes()
        self.paused.clear()
        predict.score_gap_power = False
        with self.assertRaisesRegex(ValueError, 'score gap'):
            self.invoke(net=None, predict_plane=predict)
        self.assertEqual(self.path.read_bytes(), prefix)
        predict.score_gap_power = True
        self.assertTrue(self.invoke(net=None, predict_plane=predict))
        self.assertEqual(seen, self.arrays[:, 0, 0].tolist())
        self.assertEqual(self.reports[-1], (5, 5, 6))
        rows = list(map(json.loads, self.path.read_text().splitlines()))
        for i, row in enumerate(rows):
            self.assertEqual(row['score_gaps'], [delta, 0., -.23] if i % 2 else [])
            self.assertEqual(row['scores'], [.75, .8, .72] if i % 2 else [])
            self.assertEqual(len(row['xy']), len(row['score_gaps']))

    def test_signed_gaps_validate_inputs_and_committed_prefix(self):
        def predict(*_):
            return []
        predict.score_gap_power = True
        point = dict(x=1, y=2, score=.8)
        invalid = (True, 1.01, -1.01, float('nan'), float('inf'), '0', None, [.2])
        for value in invalid:
            with self.assertRaisesRegex(ValueError, "score"):
                batch_runner._row(self.items[0], [dict(point, score_gap=value)], 3, score_gap_power=True)
        for incompatible in (dict(overlap=True), dict(scored=False), dict(combined=True)):
            with self.assertRaisesRegex(ValueError, "score gap"):
                batch_runner._row(self.items[0], [], 3, score_gap_power=True, **incompatible)
        record = dict(uid=self.items[0]["uid"], xy=[[.1,.2]], scores=[.8])
        for bad in (record, dict(record, score_gaps=None), dict(record, score_gaps=[]),
                    dict(record, score_gaps=[1., 0.]), dict(record, score_gaps=[0.], yolo_scores=[.8]),
                    dict(record, score_gaps=[.1], power=[85.]),
                    dict(uid=record['uid'], xy=[], score_gaps=[]),
                    *(dict(record, score_gaps=[value]) for value in invalid)):
            data = self.write_prefix([bad])
            with self.assertRaisesRegex(ValueError, 'score'):
                self.invoke(net=None, predict_plane=predict)
            self.assertEqual(self.path.read_bytes(), data)
        self.assertFalse(self.reads)
        with self.assertRaisesRegex(ValueError, "score gap"):
            self.invoke(net=None, predict_plane=predict, spacing=10.)
        predict.combined = True
        with self.assertRaisesRegex(ValueError, "score gap"):
            self.invoke(net=None, predict_plane=predict)
        predict.combined = False
        self.write_prefix([dict(record, score_gaps=[-1.]),
                           dict(record, uid=self.items[1]["uid"], score_gaps=[1.])])
        self.assertTrue(self.invoke(net=None, predict_plane=predict))

    def test_overlap_required_even_for_empty_rows(self):
        def noop(*_):
            pass
        with self.assertRaisesRegex(ValueError,"overlap"):
            self.invoke(overlap_scorer=noop)
        self.assertTrue(self.invoke(overlap_scorer=noop,threshold=1.))
        for row in map(json.loads,self.path.read_text().splitlines()):
            self.assertEqual((row["xy"],row["scores"],row["overlap"]),([],[],[]))
        self.write_prefix([dict(uid=self.items[0]["uid"],xy=[],scores=[])])
        with self.assertRaisesRegex(ValueError,"overlap"):
            self.invoke(overlap_scorer=noop)

    def test_concurrent_writer_cannot_append_duplicate_rows(self):
        def progress(done, total, picks):
            if done == 2:
                with self.assertRaises(BlockingIOError):
                    self.invoke()
        self.assertTrue(self.invoke(progress=progress))
        self.assertEqual(len(self.path.read_text().splitlines()), len(self.items))

    def test_interrupted_commit_retries_only_uncommitted_fields(self):
        original = batch_runner._commit
        skipped = {}
        def read(i):
            if i == 3:
                raise UnusableImage('constant')
            return self.read(i)
        def fail(file, checkpoint, digest, done, picks):
            if done == 4:
                raise OSError("simulated disk error")
            original(file, checkpoint, digest, done, picks)
        with patch.object(batch_runner, "_commit", fail), self.assertRaises(OSError):
            self.invoke(read=read, skipped=skipped)
        self.assertEqual(skipped, {})
        self.reads.clear()
        self.assertTrue(self.invoke(skipped=skipped))
        self.assertEqual(skipped, {})
        self.assertEqual(self.reads, [2,3,4])
        self.assertEqual(self.reports[-1], (5,5,5))
        self.assertEqual(len(self.path.read_text().splitlines()), 5)

    def test_corrupt_committed_prefix_or_wrong_order_is_never_rewritten(self):
        self.invoke()
        data = self.path.read_bytes()
        self.items.reverse()
        with self.assertRaisesRegex(ValueError, "UID"):
            self.invoke()
        self.items.reverse()
        for broken in (data.replace(b"0.", b"0.1", 1), data[:-4]):
            self.path.write_bytes(broken)
            with self.assertRaises(ValueError):
                self.invoke()
            self.assertEqual(self.path.read_bytes(), broken)

    def test_bad_geometry_duplicate_uid_or_invalid_pixels(self):
        for key, wrong in [("psize_A", 4.), ("native_psize_A", .9),
                           ("uid",self.items[0]["uid"]), ("shape",[90,115])]:
            with patch.dict(self.items[-1], {key:wrong}), self.assertRaises(ValueError):
                self.invoke()
        self.assertFalse(self.reads)
        for invalid in (self.arrays[0].astype(float), self.arrays[0][:-1], self.arrays[0]*np.nan):
            with self.assertRaisesRegex(ValueError, "Invalid binned"):
                self.invoke(read=lambda i: invalid)
        self.assertEqual(self.path.read_bytes(), b"")

    def test_batched_logits_and_fractional_picks_match_single_field(self):
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(418)
            net = Picker().eval().to(memory_format=torch.channels_last)
            net.head.bias[0] = 1.
            scores = [net(binned_input(a)).permute(0,2,3,1) for a in self.arrays]
            expected = [peaks(s, 3*500/110, .70)[0] for s in scores]
            actual = []
            def capture(logits, *args, **kwargs):
                actual.append(logits)
                return peaks(logits, *args, **kwargs)
            with patch.object(batch_runner, "peaks", capture):
                self.invoke(net=net)
            torch.testing.assert_close(torch.cat(actual), torch.cat(scores), rtol=1e-5, atol=2e-6)
        rows = [json.loads(line) for line in self.path.read_text().splitlines()]
        self.assertGreater(sum(len(row["xy"]) for row in rows), 0)
        for row, points in zip(rows, expected, strict=True):
            xy = [[p["x"],p["y"]] for p in points if p["x"] < 115 and p["y"] < 89]
            coords = np.asarray(row["xy"]).reshape(-1,2)
            np.testing.assert_allclose((coords*[346,269]+.5)/3-.5, np.asarray(xy).reshape(-1,2), atol=1e-10)

    def test_small_grids_and_high_density_limit(self):
        self.assertEqual(batch_runner.peak_limit((30,40), 300, 3.), 512)
        self.assertEqual(peaks(torch.full((1,2,3,2),-30.), 3.), [[]])
        logits = torch.full((1,96,96,2), -30.)
        logits[:,1::4,1::4,0] = 5.
        limit = batch_runner.peak_limit((768,768), 500, 12.)
        self.assertEqual(limit, 2718)
        self.assertEqual(len(peaks(logits, 12.)[0]), 512)
        self.assertEqual(len(peaks(logits, 12., limit=limit)[0]), 576)


if __name__ == "__main__":
    unittest.main()
