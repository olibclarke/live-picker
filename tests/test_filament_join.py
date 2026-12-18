# SPDX-License-Identifier: AGPL-3.0-only
"""Numerical tests for image-guided joining. No training data or network."""
from copy import deepcopy
import unittest

import numpy as np

from filament_join import Link, _match, join_fragments, settings
from filament_model import Ridge, arc


def fragment(name, x0, x1, y=64., score=.87):
    x = np.arange(x0,x1+1,4.)
    return dict(id=name, points=np.column_stack([x,np.full_like(x,y)]).tolist(), score=score)


class Backbone(unittest.TestCase):
    def setUp(self):
        self.paths = [fragment('a',20,100), fragment('b',132,212,score=.71)]
        self.r = Ridge(np.full((150,260),3.),np.zeros((150,260)),1,8.)

    def join(self, **changes):
        return join_fragments(self.paths,self.r,4.,dict(enabled=True,**changes))

    def test_strict_options_and_off(self):
        self.assertFalse(settings()['enabled'])
        for bad in [False,{'enabled':1},{'enabled':'true'},dict(max_gap=0),dict(max_gap=True),
                    dict(stiffness=float('nan')),dict(stiffness=5),dict(unknown=0)]:
            with self.assertRaises(ValueError):
                settings(bad)
        self.assertEqual(join_fragments(self.paths,None,4.,None), self.paths)
        self.assertEqual(self.join(max_gap=3.99),self.paths)

    def test_spacing_bounds_determinism_scale_and_axial_reversal(self):
        saved = deepcopy(self.paths)
        joined, = self.join(max_gap=4.)
        self.assertEqual(self.paths,saved)
        self.assertEqual(joined['members'],['a','b'])
        self.assertEqual(joined['score'],.71)
        self.assertEqual(len(joined['bridges']),1)
        pts = np.asarray(joined['points'])
        np.testing.assert_allclose(pts[:,0],np.arange(20,213,4),atol=1.e-4)
        np.testing.assert_allclose(pts[:,1],64.,atol=1.e-4)
        self.paths = [dict(t,points=t['points'][::-1]) for t in saved[::-1]]
        self.r.angle[:,::2] = np.pi
        self.assertEqual(self.join(),[joined])
        self.r.scale = 2
        scaled = [dict(t,points=(2*np.array(t['points'])).tolist()) for t in saved]
        result, = join_fragments(scaled,self.r,4.,{'enabled':True})
        np.testing.assert_allclose(result['points'][::2],2*pts,atol=1.e-4)
        self.assertEqual(result['members'],joined['members'])

    def test_curled_ends_over_arc(self):
        y,x = np.indices(self.r.score.shape)
        def parabola(x):
            return 60+.0018*(x-116)**2
        self.r.angle[:] = np.arctan(.0036*(x-116))
        self.r.score[:] = 3.2*np.exp(-((y-parabola(x))/4)**2)
        self.r.pixels = -self.r.score*.5
        for part,side in zip(self.paths,[1,-1]):
            p = np.array(part['points'])[::side]
            p[:,1] = parabola(p[:,0])
            p[-4:,1] += [0,1.5,5.,12.]
            part['points'] = p[::side].tolist()
        result, = self.join()
        curve = np.array(result['bridges'][0])
        self.assertGreater(arc(curve)[-1],32.)
        self.assertLess(np.max(abs(curve[:,1]-parabola(curve[:,0]))),1.6)
        self.assertLess(abs(np.interp(116,curve[:,0],curve[:,1])-60),1.5)
        p = np.array(result['points'])
        self.assertGreater(np.diff(p[:,0]).min(),3.4)
        self.assertLess(np.abs(np.diff(p[:,1],2)).max(),.5)

    def test_no_free_growth_or_bridging_missing_evidence(self):
        self.assertEqual(join_fragments(self.paths[:1],self.r,4.,dict(enabled=True)),self.paths[:1])
        self.r.score[:,105:128] = 0
        self.assertEqual(self.join(),self.paths)
        self.r.score[:] = 3.
        self.r.score[:,116] = -1.
        self.assertEqual(self.join(),self.paths)
        self.r.score[:] = 3.
        self.r.angle[:] = np.pi/2
        self.assertEqual(self.join(),self.paths)

    def test_wrong_direction_and_ambiguous_fork(self):
        self.paths[1]['points'] = [[132.,float(y)] for y in range(64,110,4)]
        self.assertEqual(self.join(),self.paths)
        self.paths[1:] = [fragment('b',132,212,63.),fragment('c',132,212,65.)]
        self.assertEqual(self.join(),self.paths)

    def test_no_skipping_or_reuse_in_three_part_chain(self):
        self.paths = [fragment('one',20,68),fragment('three',132,212),fragment('two',84,116)]
        result, = self.join()
        self.assertEqual(result['members'],['one','two','three'])
        self.assertEqual(len(result['bridges']),2)
        for block in ([[76,48],[76,80]], self.paths[0]['points']):
            values = join_fragments(self.paths,self.r,4.,dict(enabled=True),blocked=[block])
            self.assertEqual(len(values),2)
            self.assertEqual(values[0],self.paths[0])
            self.assertEqual(values[1]['members'],['two','three'])

    def test_crossing_observed_path_does_not_switch_branches(self):
        across = dict(id='vertical',points=[[116.,float(y)] for y in range(8,121,4)],score=.99)
        self.paths.append(across)
        self.r.angle[:,113:120] = np.pi/2
        joined,other = self.join()
        self.assertEqual(joined['members'],['a','b'])
        self.assertEqual(other,across)

    def test_closed_loops_and_crossing_bridges(self):
        def link(a,b,x,y,weight):
            return Link((a,b),(0,0),np.linspace(x,y,31),weight)
        paths = [np.zeros((12,2))]*4
        edges = [link(1,2,[0.,1.],[2.,1.],3.),link(3,4,[4.,1.],[6.,1.],2.),
                 link(5,0,[7.,1.],[9.,1.],1.5),link(6,7,[1.,0.],[1.,2.],1.)]
        matched,_ = _match(paths,edges)
        self.assertEqual(set(matched),{1,2,3,4})
        matched,_ = _match(paths,[edges[0],link(5,6,[1.,0.],[1.,2.],1.)])
        self.assertEqual(set(matched),{1,2})


if __name__=='__main__':
    unittest.main()
