# SPDX-License-Identifier: AGPL-3.0-only
"""CPU fixtures for offline filament exports. No project or server required."""
import json
import unittest

import numpy as np

from filament_geometry import segment_rows
from filament_metadata import FILAMENT_SCHEMA, filament_columns


UID = str(2**64-1)


def make(points, uid=UID, name='track-1', **params):
    defaults = dict(shape=(100, 200), psize=2., spacing=27.5)
    return segment_rows(dict(id=name, points=points), uid=uid, **(defaults | params))


def column(rows, name):
    return np.array([r['filament/'+name] for r in rows])


class GeometryTests(unittest.TestCase):
    def test_native_shapes_and_exact_endpoint_columns(self):
        points = [[10, 20], [13, 24], [19, 32]]
        rows = json.loads(json.dumps(make(points), allow_nan=False))
        self.assertEqual(len(rows), 3)
        self.assertEqual({k for k in rows[0] if k.startswith('filament/')}, set(FILAMENT_SCHEMA))
        cols = {k: np.asarray([r[k] for r in rows], dtype=dtype)
                for k, (dtype, shape) in FILAMENT_SCHEMA.items()}
        cols['uid'] = np.asarray([r['uid'] for r in rows], dtype=np.uint64)
        self.assertEqual(len(filament_columns(cols)), 10)
        for i, row in enumerate(rows):
            xy = [row['location/center_'+axis+'_frac'] for axis in 'xy']
            np.testing.assert_array_equal(xy, np.array(points[i], np.float32)/np.array([200, 100], np.float32))
            self.assertEqual(row['location/micrograph_uid'], UID)
            for key, j in [('start_frac', 0), ('end_frac', -1)]:
                self.assertEqual(row['filament/'+key], [rows[j]['location/center_'+a+'_frac'] for a in 'xy'])
        np.testing.assert_allclose(column(rows, 'position_A'), [0, 10, 30])
        for key, value in [('arc_length_A', 30), ('straight_length_A', 30), ('inter_box_dist_A', 27.5),
                           ('sinuosity', 1), ('filament_pose', np.arctan2(4, 3)), ('curvature', 0)]:
            np.testing.assert_allclose(column(rows, key), value, atol=1e-7)

    def test_directed_pose_wrap_reversal_and_curvature(self):
        angles = np.linspace(.25*np.pi, .75*np.pi, 17)
        points = 40 + 30*np.stack((np.cos(angles), np.sin(angles)), axis=1)
        forward, backward = make(points), make(points[::-1])
        poses = column(forward, 'filament_pose')
        np.testing.assert_allclose(np.exp(1j*poses), np.exp(1j*(angles+np.pi/2)), atol=2e-7)
        np.testing.assert_allclose(np.exp(1j*column(backward, 'filament_pose')[::-1]),
                                   -np.exp(1j*poses), atol=3e-7)
        for rows in (forward, backward):
            np.testing.assert_allclose(column(rows, 'curvature'), 1/60, rtol=.001)
            np.testing.assert_allclose(column(rows, 'sinuosity'), np.pi/(2*np.sqrt(2)), rtol=.001)
            self.assertTrue((np.diff(column(rows, 'position_A')) > 0).all())

    def test_stable_distinct_unsigned_ids_and_two_points(self):
        points = [[5., 9.5], [5., 1.]]
        rows = make(points)
        self.assertEqual(rows, make(points))
        np.testing.assert_allclose(column(rows, 'filament_pose'), -np.pi/2)
        np.testing.assert_equal(column(rows, 'curvature'), 0)
        def ids(group):
            self.assertEqual(group[0]['filament/filament_uid'], group[1]['filament/filament_uid'])
            return {group[0]['filament/filament_uid'], *(r['uid'] for r in group)}
        combined = ids(rows) | ids(make(points, uid='42')) | ids(make(points, name='other'))
        self.assertEqual(len(combined), 9)
        self.assertTrue(all(isinstance(v,str) and 0 <= int(v) < 2**64 for v in combined))
        self.assertTrue(any(int(v) >= 2**63 for v in combined))

    def test_invalid_geometry(self):
        for pts in ([], [[1,2]], [[1,2],[1,2]], [[1,2],[3,4],[1,2]],
                    [[1,2],[np.nan,2]], [[1,2],[200,5]], [[1,2],[0,100]]):
            with self.subTest(pts=pts), self.assertRaises(ValueError):
                make(pts)
        for args in [dict(uid='-1'), dict(uid=str(2**64)), dict(name=''), dict(psize=0),
                     dict(spacing=np.inf), dict(shape=(0,5))]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                make([[0,0],[1,1]], **args)


if __name__ == '__main__':
    unittest.main()
