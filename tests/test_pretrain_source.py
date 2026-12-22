# SPDX-License-Identifier: AGPL-3.0-only
"""Disconnected source checks for pretraining from a curated particle job."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import cs_bridge as cs
from pretrain_source import prepare
from test_cs_bridge import MRC, dataset, job


class PretrainSourceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.raw = dataset()
        # Adjacent 64-bit UIDs would be indistinguishable as floats.
        a, b = 2**64-2, 2**64-1
        self.raw["uid"] = np.array([a, b], dtype=np.uint64)
        self.refs = {
            "uid": np.arange(5, dtype=np.uint64),
            "location/micrograph_uid": np.array([b, a, b, 0, b], dtype=np.uint64),
            "location/micrograph_shape": [[42, 54]]*5,
            "location/micrograph_path": ["J2/stack.mrcs"]*5,
            "location/micrograph_idx": [0, 1, 0, 0, 0],
            "location/micrograph_psize_A": [1.25]*5,
            "location/center_x_frac": [.5, .1, .25, .7, .9999],
            "location/center_y_frac": [.5, .6, .75, .5, .5],
            "alignments2D/psize_A": [2.5]*5,
            "alignments2D/shift": [[2., -1.], [0., 0.], [0., 0.], [0., 0.], [0., 0.]],
            "alignments3D/psize_A": [1.25]*5,
            "alignments3D/shift": [[-3., 1.], [0., 0.], [0., 0.], [0., 0.], [0., 0.]],
        }
        self.jobs = {"J3": job("J3", self.raw), "J7": job("J7", self.refs, "particle")}
        self.project = SimpleNamespace(dir=self.root, find_job=self.jobs.__getitem__, create_external_job=Mock())
        patcher = patch.object(cs, "connect", return_value=self.project)
        self.connection = patcher.start()
        self.addCleanup(patcher.stop)
        self.params = dict(project="P1", job="J3", references="J7", diameter=20., bin=2,
                           limit=1, offset=99, training=1, exclude_uids=[str(a)], auto_masks=True)

    def test_only_selected_micrographs_loaded_after_planning(self):
        for alignment, expected in [("stored", [13.75, 10.75]), ("2D", [11.75, 11.75]),
                                    ("3D", [15.25, 10.25])]:
            with self.subTest(alignment=alignment), patch.object(cs, "load_plane") as read:
                summary, fields = prepare(dict(self.params, alignment=alignment))
                read.assert_not_called()
                self.assertEqual(summary, json.loads(json.dumps(summary, allow_nan=False)))
                self.assertEqual([summary[k] for k in ("total", "positives", "fields", "outside",
                                                       "excluded", "off_grid", "bin", "diameter_px")],
                                 [5, 2, 1, 1, 1, 1, 2, 8.])
                self.assertEqual((summary["job"], summary["references"]), ("J3:exposures", "J7:particles"))
                (image, xy, mask), = fields
                self.assertIs(image, read.return_value)
                read.assert_called_once()
                self.assertEqual((read.call_args.args[1]["idx"], read.call_args.args[-1]), (0, False))
                self.assertIsNone(mask)
                np.testing.assert_allclose(xy, [expected, [7., 16.]])
        self.project.create_external_job.assert_not_called()

    def test_plan_detects_equal_count_coordinate_changes(self):
        with patch.object(cs, "load_plane") as read:
            first, _ = prepare(self.params)
            self.assertEqual(first, prepare(self.params)[0])
            self.refs["location/center_x_frac"][0] = .45
            second, _ = prepare(self.params)
            self.assertNotEqual(first.pop("assignment"), second.pop("assignment"))
            self.assertEqual(first, second)
            read.assert_not_called()

    def test_source_validation_and_choice_precede_image_io(self):
        with patch.object(cs, "load_plane") as read:
            for invalid in (dict(exclude_uids=[1]), dict(mode="filament"), dict(alignment="bad"),
                            dict(bin=True), dict(references="")):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    prepare(dict(self.params, **invalid))
            with self.assertRaisesRegex(ValueError, "No usable picks"):
                prepare(dict(self.params, exclude_uids=list(map(str, self.raw["uid"]))))
            self.jobs["J3"].status = "running"
            with self.assertRaisesRegex(ValueError, "completed"):
                prepare(self.params)
            self.jobs["J3"].status = "completed"
            self.refs["location/micrograph_idx"][0] = 1
            with self.assertRaisesRegex(ValueError, "geometry"):
                prepare(self.params)
            self.refs["location/micrograph_idx"][0] = 0
            refs = self.jobs["J7"]
            refs.outputs["selected"] = refs.outputs["particles"]
            with self.assertRaises(cs.OutputChoice) as error:
                prepare(self.params)
            self.assertEqual(error.exception.prompt["field"], "references")
            refs.status = "waiting"
            with self.assertRaisesRegex(ValueError, "completed"):
                prepare(dict(self.params, references="J7:particles"))
            read.assert_not_called()

    def test_optional_masks_and_explicit_mask_failures(self):
        self.raw["annotation_blob/is_annotated"] = [True, True]
        self.jobs["J3"] = job("J3", self.raw)
        with patch.object(cs, "load_plane"), patch.object(cs, "mask_interior", side_effect=OSError):
            summary, fields = prepare(self.params)
            self.assertIsNone(next(fields)[2])
            self.assertEqual(summary["mask_failures"], 1)
            _, fields = prepare(dict(self.params, masks="J3"))
            with self.assertRaises(OSError):
                next(fields)

    def test_skip_only_confirmed_bad_pixels_and_all_matching_centres(self):
        def read(_,info,*args):
            if info['idx']==0:
                raise cs.UnusableImage('constant')
            return np.ones((21,27),dtype=np.float32)
        with patch.object(cs,'load_plane',side_effect=read):
            summary, fields = prepare(dict(self.params,exclude_uids=[]))
            self.assertEqual(len(list(fields)),1)
            self.assertEqual((summary['skipped_fields'],summary['skipped_positives']),(1,2))
            self.assertEqual(summary['skipped_indices'],[1])
            _, fields = prepare(self.params)
            with self.assertRaisesRegex(ValueError,'All pretraining micrographs'):
                list(fields)
        for failure in (OSError('missing'),ValueError('geometry')):
            with patch.object(cs,'load_plane',side_effect=failure):
                summary, fields = prepare(self.params)
                with self.assertRaises(type(failure)):
                    list(fields)
                self.assertEqual(summary['skipped_fields'],0)

    def test_mixed_raw_denoised_aliases_rejected_before_training(self):
        for key in ('path','idx','psize_A','shape'):
            self.raw[cs.DENOISED+'/'+key] = self.raw[cs.RAW+'/'+key].copy()
        self.jobs['J3'] = job('J3',self.raw)
        opts = dict(self.params,auto_denoised=True)
        self.assertEqual(prepare(opts)[0]['input_kind'],'raw')
        self.raw[cs.DENOISED+'/path'][0] = b'J3/den.mrcs'
        with self.assertRaises(ValueError):
            prepare(opts)

    @MRC
    def test_denoising_and_junk_match_review_pixels(self):
        import mrcfile
        data = np.arange(2*42*54, dtype=np.float32).reshape(2, 42, 54)
        for filename, values in (("J2/stack.mrcs", data), ("J3/den.mrcs", -data[:, ::2, ::2].copy())):
            path = self.root/filename
            path.parent.mkdir()
            with mrcfile.new(path) as f:
                f.set_data(values)
        for key, values in dict(path=["J3/den.mrcs"]*2, idx=[1, 0], shape=[[21, 27]]*2, psize_A=[2.5]*2).items():
            self.raw[cs.DENOISED+"/"+key] = values
        labels = np.ones((42, 54), np.uint8)
        labels[:, :10] = 0
        np.save(self.root/"mask.npy", labels)
        for key, value in dict(is_annotated=True, label_names="background,carbon_gold", num_labels=2,
                               path="mask.npy", shape=[42, 54], psize_A=1.25, idx=0).items():
            self.raw["annotation_blob/"+key] = [value]*2
        self.jobs["J3"] = job("J3", self.raw)
        result = cs.export_subset("P1", "J3", self.root/"review", diameter=20., bin=2,
                                  auto_denoised=True, auto_masks=True)
        for use_den in (True, False):
            summary, fields = prepare(dict(self.params, auto_denoised=use_den))
            kind = "denoised" if use_den else "raw"
            self.assertEqual(summary["input_kind"], kind)
            image, _, mask = next(fields)
            self.assertEqual((image.dtype, mask.dtype), (np.float32, bool))
            self.assertTrue(mask.any() and not mask.all())
            for key, plane in ((kind, image), ("mask", mask)):
                np.testing.assert_array_equal(plane, np.load(self.root/"review"/result["images"][1][key]))

    def test_more_fields_than_gallery_limit_ignore_offset_and_limit(self):
        count = cs.MAX_SAMPLE_IMAGES + 7
        ids = np.arange(count, dtype=np.uint64)
        raw = {key: np.repeat(value[:1], count, axis=0) for key, value in self.raw.items()}
        raw["uid"] = ids
        refs = {key: np.repeat(value[1:2], count, axis=0) for key, value in self.refs.items()}
        refs.update(uid=ids, **{"location/micrograph_uid": ids[::-1]})
        self.jobs.update(J3=job("J3", raw), J7=job("J7", refs, "particle"))
        with patch.object(cs, "load_plane") as read:
            summary, fields = prepare(dict(self.params, bin=None, exclude_uids=["0", "1"]))
            self.assertEqual((summary["bin"], summary["fields"], summary["positives"]), (1, count-2, count-2))
            read.assert_not_called()
            next(fields)
            read.assert_called_once()
            list(fields)
            self.assertEqual({int(c.args[1]["uid"]) for c in read.call_args_list}, set(range(2, count)))


if __name__ == "__main__":
    unittest.main()
