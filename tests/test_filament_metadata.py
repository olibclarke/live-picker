# SPDX-License-Identifier: AGPL-3.0-only
"""Offline unit fixtures for copying existing segment metadata."""
import unittest

import numpy as np

from filament_metadata import filament_columns, verify_filament_columns, write_filament_columns


class Dataset:
    """Minimal array-backed stand-in for the two Dataset methods used here."""
    def __init__(self, columns):
        self.columns = columns

    def fields(self):
        return list(self.columns)

    def __getitem__(self, key):
        return self.columns[key]


def fixture():
    # Neighboring uint64 IDs would collide if converted to float64.
    high = 2**64-1
    scalar = {
        "arc_length_A": [105., 105., 105., 60.],
        "straight_length_A": [98., 98., 98., 59.],
        "filament_pose": [-1.2, -.9, -.3, 2.4],
        "inter_box_dist_A": [20., 20., 20., 10.],
        "position_A": [18., 38., 58., 25.],
        "curvature": [.02, -.01, -.04, .01],
        "sinuosity": [1.07, 1.07, 1.07, 1.02],
    }
    columns = {
        "uid": np.array([high-1, high, high-2, 17], np.uint64),
        "location/center_x_frac": np.array([.3,.4,.5,.8], np.float32),
        "filament/filament_uid": np.array([high-6]*3+[high-7], np.uint64),
        "filament/start_frac": np.array([[.2,.7]]*3+[[.77,.6]], np.float32),
        "filament/end_frac": np.array([[.68,.1]]*3+[[.9,.54]], np.float32),
    }
    columns.update({"filament/"+key: np.array(a, np.float32) for key, a in scalar.items()})
    return columns


def allocation(source, indices):
    out = {k: np.zeros_like(v[indices]) for k, v in source.items()}
    out["uid"][:] = source["uid"][indices]
    return out


class FilamentTests(unittest.TestCase):
    def setUp(self):
        self.source = fixture()

    def test_detached_slot_and_subset_preserve_track_geometry(self):
        expected = {k for k in self.source if k.startswith("filament/")}
        for rows in (None, [2,1,3], np.array([3,1,0], np.uint64), []):
            actual = filament_columns(Dataset(self.source), rows)
            self.assertEqual(set(actual), expected)
            for key, values in actual.items():
                selected = self.source[key] if rows is None else self.source[key][rows]
                np.testing.assert_array_equal(values, selected)
                self.assertEqual(values.dtype, selected.dtype)
                self.assertFalse(np.shares_memory(values, self.source[key]))
        slot = filament_columns(self.source, [1,2])
        self.assertEqual(slot["filament/position_A"].tolist(), [38., 58.])
        self.assertEqual(slot["filament/arc_length_A"].tolist(), [105., 105.])
        self.assertEqual(slot["filament/start_frac"].shape, (2,2))
        self.assertEqual(slot["filament/filament_uid"].tolist(), [2**64-7]*2)

    def test_write_and_verify_reordered_subset_by_particle_uid(self):
        out = allocation(self.source, [3,0,1])
        ids = out["uid"].copy()
        write_filament_columns(Dataset(self.source), Dataset(out), indices=[1,3,0])
        np.testing.assert_array_equal(out["uid"], ids)
        np.testing.assert_array_equal(out["location/center_x_frac"], np.zeros(3))
        for k, a in filament_columns(self.source, [3,0,1]).items():
            np.testing.assert_array_equal(out[k], a)
        verify_filament_columns(self.source, out, [0,1,3])
        out["filament/position_A"][1] = 0.
        with self.assertRaisesRegex(ValueError, "position_A"):
            verify_filament_columns(self.source, out, [0,1,3])

    def test_noncontiguous_structured_columns_and_empty_selection(self):
        source = np.empty(4, dtype=[(k, a.dtype, a.shape[1:]) for k, a in self.source.items()])
        for k, a in self.source.items():
            source[k] = a
        # Verify exact floating-point bits survive a round trip.
        source["filament/curvature"].view(np.uint32)[:2] = [0x80000000, 0x7fc00003]
        out = np.zeros_like(source)
        out["uid"] = source["uid"][::-1]
        write_filament_columns(source, out)
        verify_filament_columns(source, out)
        np.testing.assert_array_equal(out["filament/curvature"].view(np.uint32),
                                      source["filament/curvature"][::-1].view(np.uint32))
        write_filament_columns(source, out[:0], [])
        verify_filament_columns(source, out[:0], [])

    def test_missing_extra_duplicate_or_replaced_particle(self):
        for rows in ([0,1], [0,1,2,3], [0,0,1], [0,1,3]):
            out = allocation(self.source, rows)
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, "row count|particle uid"):
                write_filament_columns(self.source, out, [0,1,2])
            self.assertFalse(out["filament/filament_uid"].any())
        out = allocation(self.source, [0,1,2,3])
        self.source["uid"][1] = self.source["uid"][0]
        with self.assertRaisesRegex(ValueError, "unique"):
            write_filament_columns(self.source, out)
        del self.source["uid"]
        with self.assertRaisesRegex(ValueError, "Particle uid"):
            write_filament_columns(self.source, out)

    def test_bad_schema_fails_before_writing(self):
        for key, bad in (
            ("uid", np.zeros(4, np.int64)),
            ("filament/filament_uid", np.zeros(4, np.float64)),
            ("filament/start_frac", np.zeros((4,3), np.float32)),
            ("filament/end_frac", np.zeros((2,4), np.float32)),
            ("filament/arc_length_A", np.zeros((4,1), np.float32)),
            ("filament/filament_pose", np.zeros(3, np.float32)),
            ("filament/sinuosity", np.zeros(4, np.float64)),
        ):
            with self.subTest(key=key):
                out = allocation(self.source, [0,1,2,3])
                out[key] = bad
                with self.assertRaisesRegex(ValueError, key):
                    filament_columns(out)
                with self.assertRaisesRegex(ValueError, key):
                    write_filament_columns(self.source, out)
                self.assertFalse(out["filament/filament_uid"].any())
        out = allocation(self.source, [0,1,2,3])
        out["filament/sinuosity"].flags.writeable = False
        with self.assertRaisesRegex(ValueError, "read-only"):
            write_filament_columns(self.source, out)
        self.assertFalse(out["filament/filament_uid"].any())
        out["filament/unrecognized"] = np.zeros(4, np.float32)
        with self.assertRaisesRegex(ValueError, "unrecognized"):
            filament_columns(out)
        del self.source["filament/curvature"]
        with self.assertRaisesRegex(ValueError, "curvature"):
            filament_columns(self.source)

    def test_reject_invalid_row_indices(self):
        for bad in ([0,0], [1.0], [-1], [4], [True,2], [[1,2]], 2, np.array([2**64-1], np.uint64)):
            with self.subTest(indices=bad), self.assertRaises(ValueError):
                filament_columns(self.source, bad)


if __name__ == "__main__":
    unittest.main()
