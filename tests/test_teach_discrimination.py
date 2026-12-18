# SPDX-License-Identifier: AGPL-3.0-only
import unittest
import numpy as np
import torch
import teach_discrimination as td


class DiscriminationTest(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(322)
        pos=rng.normal(size=(160,24))*.1
        pos[:80,0]-=1.
        pos[80:,0]+=1.
        self.pos=pos.astype('f')
        self.out=self.pos[:12].copy()
        self.out[:,2:8]+=.45
        self.state=td.fit_prototypes(self.pos,'cpu')

    def test_views_and_outliers(self):
        x=td.typicality(self.pos,self.state)
        self.assertGreaterEqual(len(self.state['centers']),2)
        self.assertGreater(x[:80].mean(),.8)
        self.assertGreater(x[80:].mean(),.8)
        self.assertLess(td.typicality(self.out,self.state).mean(),.5)
        with self.assertRaises(ValueError):
            td.fit_prototypes(self.pos[:2],'cpu')

    def test_contrast_and_protection(self):
        self.assertIsNone(td.fit_contrast(self.state,self.pos,self.pos[:1],[]))
        self.assertTrue((td.discrimination(self.pos,self.state,None)==1).all())
        head=td.fit_contrast(self.state,self.pos,self.pos[:6],self.out[:5])
        self.assertTrue((td.discrimination(self.pos[:6],self.state,head)==1).all())
        self.assertLess(td.discrimination(self.out[5:],self.state,head).mean(),.5)
        self.assertGreater(td.discrimination(self.pos,self.state,head).mean(),.8)

    def test_mining(self):
        anchors=np.array([[10,20,0,1],[10,20,1,2]])
        rows=np.array([[10,20,.85,1],[10,21,.9,2],[10,130,.9,2],[33,50,.8,3],[35,55,.9,3]])
        picks=td.mine(self.state,anchors,self.out[:2],rows,self.out[:5],100)
        self.assertEqual(len(picks),2)
        self.assertIn(2,[j for _,j,_ in picks])
        self.assertFalse(any(j in [0,1] for _,j,_ in picks))
        self.assertEqual({rows[j,3] for _,j,_ in picks},{2,3})
        self.assertEqual(td.mine(self.state,anchors[1:],self.out[:1],rows,self.out[:5],100),[])

    def test_combinations(self):
        a=np.array([.2,.9],'f')
        j=np.array([.2,.1],'f')
        p=np.array([.9,1.],'f')
        c=np.array([.8,.5],'f')
        for key,row in zip(td.METHODS,td.combine(a,j,p,c),strict=True):
            expected=a.copy()
            for tag, v in zip('JPC',(j,p,c)):
                if tag in key:expected*=v
            np.testing.assert_array_equal(row,expected)
        with self.assertRaises(ValueError):
            td.combine(a,j,p,c*3)
        with self.assertRaises(ValueError):
            td.combine(a,j,p,c[:1])


if __name__=='__main__':unittest.main()
