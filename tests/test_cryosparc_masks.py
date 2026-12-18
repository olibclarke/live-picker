# SPDX-License-Identifier: AGPL-3.0-only
"""Tiny schema and geometry fixtures. No CryoSPARC connection or image data."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cryosparc_masks import _project_tiles, weak_negative_mask


class NativeMaskTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.uid = 2**63 + 100
        self.exposures = {
            "uid": np.array([self.uid, self.uid + 1], dtype=np.uint64),
            "micrograph_blob/shape": [(20, 28)] * 2,
            "micrograph_blob/psize_A": [1.5] * 2,
        }
        self.masks = {
            **self.exposures,
            "uid": self.exposures["uid"][::-1].copy(),
            "annotation_blob/is_annotated": [0, 1],
            "annotation_blob/path": ["", b">labels.npy"],
            "annotation_blob/shape": [(0, 0), (10, 14)],
            "annotation_blob/psize_A": [0, 3],
            "annotation_blob/idx": [0, 1],
            "annotation_blob/label_names": ["", "no_label,intrinsic_ice,carbon_gold,extrinsic_ice"],
            "annotation_blob/num_labels": [0, 4],
            "junk_mask_params/num_labels": [0, 4],
            "junk_mask_params/label_is_junk": [[0] * 4, [0, 0, 1, 0]],
            "junk_mask_params/dilation_radius_A": [0, 0],
            "junk_mask_params/soft_pad_width_A": [0, 0],
        }
        self.stack = np.ones((2, 10, 14), dtype=np.uint8)
        self.stack[1, :, 6:] = 2
        np.save(self.root / "labels.npy", self.stack)

    def read(self, stride=1, positives=(), **options):
        return weak_negative_mask(self.root, self.exposures, self.masks, self.uid,
                                  positives_xy=positives, exclusion_radius_A=1.5, stride=stride,
                                  **options)

    def test_uid_order_stack_active_label_and_grid(self):
        expected = np.zeros((20, 28), bool)
        expected[2:18, 14:26] = True
        np.testing.assert_array_equal(self.read(), expected)
        expected[7:10, 18:21] = False
        np.testing.assert_array_equal(self.read(positives=[(19, 8)]), expected)
        # Tile cells touching an uncertain boundary or positive must be dropped.
        tiles = np.zeros((5, 7), bool)
        tiles[1:4, 4:6] = True
        tiles[1:3, 4:6] = False
        np.testing.assert_array_equal(self.read(4, [(19, 8)]), tiles)
        np.testing.assert_array_equal(np.load(self.root / "labels.npy"), self.stack)

    def test_native_weak_supervision_only_where_selected(self):
        from model import native_targets

        t, w = native_targets(self.root, self.exposures, self.masks, self.uid,
                              [], exclusion_radius_A=1.5)
        self.assertEqual(tuple(w.shape), (2, 2, 3))
        self.assertFalse(t.any())
        self.assertFalse(w[1].any())
        self.assertTrue(w[0].any())
        np.testing.assert_array_equal(w[0].numpy() > 0, self.read(8))

    def test_soft_and_signed_dilation_excluded(self):
        self.masks["junk_mask_params/soft_pad_width_A"][1] = 3
        expected = np.zeros((20, 28), bool)
        expected[6:14, 18:22] = True
        for d in (-3, 3):
            self.masks["junk_mask_params/dilation_radius_A"][1] = d
            np.testing.assert_array_equal(self.read(), expected)

    def test_preview_only_and_unannotated(self):
        self.masks["annotation_blob/path"][1] = ""
        self.masks["annotation_blob/idx"][1] = 0
        self.masks["annotation_blob/path_small"] = ["", "preview.npy"]
        self.masks["annotation_blob/psize_A_small"] = [0, 3]
        self.masks["annotation_blob/shape_small"] = [(0, 0), (10, 14)]
        np.save(self.root / "preview.npy", self.stack[1])
        self.assertEqual(self.read().sum(), 16 * 12)
        self.masks["annotation_blob/is_annotated"][1] = 0
        self.assertFalse(self.read().any())

    def test_explicit_subset_only_without_selection(self):
        self.masks = {k: v for k, v in self.masks.items() if not k.startswith("junk_mask_params/")}
        with self.assertRaises(ValueError):
            self.read()
        for subset in [("no_label",), ("unknown",), "carbon_gold"]:
            with self.assertRaises(ValueError):
                self.read(labels_if_unconfigured=subset)
        # The default extra 50 Å is wider than this tiny fixture.
        self.assertFalse(self.read(labels_if_unconfigured=("carbon_gold",)).any())
        expected = np.zeros((20, 28), bool)
        expected[4:16, 16:24] = True
        np.testing.assert_array_equal(
            self.read(labels_if_unconfigured=("carbon_gold",), extra_margin_A=3), expected)
        expected[4:16, 16:24] = False
        expected[4:16, 4:8] = True
        np.testing.assert_array_equal(
            self.read(labels_if_unconfigured=("intrinsic_ice",), extra_margin_A=3), expected)

    def test_configured_selection_wins_even_if_all_disabled(self):
        expected = self.read()
        np.testing.assert_array_equal(self.read(labels_if_unconfigured=("intrinsic_ice",)), expected)
        self.masks["junk_mask_params/label_is_junk"][1] = [0] * 4
        self.assertFalse(self.read(labels_if_unconfigured=("carbon_gold",), extra_margin_A=0).any())

    def test_uneven_sampling_and_pixel_centres(self):
        self.exposures["micrograph_blob/shape"] = [(21, 29)] * 2
        self.masks["micrograph_blob/shape"] = [(21, 29)] * 2
        self.masks["annotation_blob/psize_A"][1] = np.float32(3.00001)
        expected = np.zeros((21, 29), bool)
        expected[2:19, 14:27] = True
        np.testing.assert_array_equal(self.read(), expected)

    def test_tiles_match_full_grid_reference(self):
        rng = np.random.default_rng(10)
        for shape in [(23, 36), (40, 60), (81, 123)]:
            core = rng.random((9, 13)) < 0.7
            y, x = (np.floor((np.arange(size) + 0.5) * original / size).astype(np.intp)
                    for size, original in zip(shape, core.shape))
            full = core[np.ix_(y, x)]
            for stride in (1, 2, 5, 8):
                rows, cols = shape[0] // stride, shape[1] // stride
                ref = full[:rows * stride, :cols * stride].reshape(rows, stride, cols, stride)
                np.testing.assert_array_equal(_project_tiles(core, shape, stride), ref.all((1, 3)))

    def test_refuse_uncertain_metadata(self):
        for key, bad in [
            ("uid", self.uid + 1),
            ("micrograph_blob/shape", (28, 20)),
            ("micrograph_blob/psize_A", 3),
            ("annotation_blob/idx", 2),
            ("annotation_blob/psize_A", 10),
            ("annotation_blob/label_names", "no_label,ice,known_particles,unused"),
            ("junk_mask_params/num_labels", 0),
            ("junk_mask_params/label_is_junk", [1, 0, 0, 0]),
        ]:
            with self.subTest(key=key):
                original = self.masks[key]
                self.masks[key] = np.array([original[0], bad])
                with self.assertRaises(ValueError):
                    self.read()
                self.masks[key] = original
        del self.masks["junk_mask_params/label_is_junk"]
        with self.assertRaises(ValueError):
            self.read()


if __name__ == "__main__":
    unittest.main()
