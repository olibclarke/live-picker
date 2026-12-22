# SPDX-License-Identifier: AGPL-3.0-only
"""Validate crossing tracks on both CryoSPARC particle outputs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import cs_bridge
import filament_native


class CrossingTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "picks.jsonl"
        self.item = dict(uid=str(2**64-1), shape=[96, 96], native_shape=[192, 192],
                         psize_A=2., native_psize_A=1., file="image.mrc", idx=0)
        self.manifest = dict(version=1, project="P1", job="J1", group="micrographs",
                             bin=2, images=[self.item])

    def encode(self, traces):
        event = filament_native.encode(self.item, traces, np.zeros((96,96), np.float32),
                                       factor=2, diameter=30., spacing=20.)
        self.path.write_text(json.dumps(event)+"\n")
        return event

    def test_distinct_tracks_keep_both_poses_on_one_centre(self):
        event = self.encode([dict(id="H", score=.8, points=[[30,40],[40,40],[50,40]]),
                             dict(id="V", score=.7, points=[[40,30],[40,40],[40,50]])])
        _, xy, _, stats = cs_bridge.read_picks(self.path, [self.item], complete=True, with_scores=True)
        labels = cs_bridge._training_labels(dict(manifest=self.manifest, events=[event]), "P1", True)
        self.assertEqual(len(xy), 6)
        np.testing.assert_array_equal(xy[1], xy[4])
        np.testing.assert_array_equal(labels.xy, xy)
        for segments in (stats["filament"], labels.segments):
            ids = np.concatenate(segments["filament/filament_uid"])
            angles = np.concatenate(segments["filament/filament_pose"])
            self.assertNotEqual(ids[1], ids[4])
            np.testing.assert_allclose(angles[[1,4]], [0., np.pi/2])

    def test_repeat_on_one_track_or_ordinary_image_still_fails(self):
        event = self.encode([dict(id="H", score=.8,
                                  points=[[30,40],[40,40],[40,50],[40,40],[50,40]])])
        with self.assertRaisesRegex(ValueError, "Duplicate pick"):
            cs_bridge.read_picks(self.path, [self.item], complete=True)
        with self.assertRaisesRegex(ValueError, "Duplicate pick"):
            cs_bridge._training_labels(dict(manifest=self.manifest, events=[event]), "P1", True)
        self.path.write_text(json.dumps(dict(uid=self.item['uid'], xy=event['xy']))+"\n")
        with self.assertRaisesRegex(ValueError, "Duplicate pick"):
            cs_bridge.read_picks(self.path, [self.item], complete=True)
