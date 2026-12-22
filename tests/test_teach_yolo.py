# SPDX-License-Identifier: AGPL-3.0-only
"""CPU checks for YOLO geometry, supervision and replay without external weights."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import teach_yolo as y
from cs_bridge import UnusableImage


class TeachYOLO(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(2)

    def test_mixed_precision_requires_native_bf16(self):
        with (patch.object(torch.cuda,'is_bf16_supported',return_value=True),
              patch.object(torch.cuda,'get_device_capability',return_value=(7,5)) as capability):
            self.assertFalse(y.native_bf16('cpu'))
            capability.assert_not_called()
            self.assertFalse(y.native_bf16('cuda:1'))
            capability.assert_called_once_with(torch.device('cuda:1'))
            capability.return_value=(8,0)
            self.assertTrue(y.native_bf16('cuda'))
            with patch.object(torch.cuda,'device') as context:
                self.assertTrue(y.native_bf16('cuda:2'))
                context.assert_called_once_with(torch.device('cuda:2'))

    def test_small_particle_memory_preflight_counts_every_labelled_field(self):
        grid,_=y.geometry((4096,4096),32)
        self.assertEqual(grid,(9216,9216))
        with (patch.object(y,'_host_free',return_value=64*2**30),
              patch.object(y,'_cuda_free',return_value=12*2**30) as free):
            y.check_grid([grid],'cuda:2',training=True)
            free.assert_called_once_with(torch.device('cuda:2'))
            with self.assertRaisesRegex(ValueError,'GPU memory'):
                y.check_grid([grid]*8,'cuda:2',training=True)
            with self.assertRaisesRegex(ValueError,'filters'):
                y.check_grid([(40960,40960)],'cuda:2',training=True)
        with patch.object(y,'_host_free',return_value=8*2**30):
            with self.assertRaisesRegex(ValueError,'host memory'):
                y.check_grid([grid],'cpu',training=False)

    def test_rejection_replay_respects_ownership_padding_and_positive_guards(self):
        class Head(nn.Module):
            def forward(self,xs):
                # x=260 belongs to the second tile. y=100 is padding.
                rows=xs[0].new_tensor([[260,60,120],[20,20,100],[1,1,1],[1,1,1],[.9,.8,.7]])
                return rows[None].expand(len(xs[0]),-1,-1),None
        class Detector(nn.Module):
            def __init__(self):
                super().__init__()
                self.model=nn.ModuleList([Head()])
            def forward(self,batch):
                return self.model[-1]([batch[:,:,::s,::s] for s in y.STRIDES])

        net=Detector().eval().requires_grad_(False)
        train={3:np.empty((45,520))}
        marks={3:[[260,20,0],[60,20,1],[61,20,0]]}
        tiles=y._rejection_tiles(train,marks)
        self.assertEqual(len(tiles),2)
        images=torch.zeros(1,3,45,520)
        for source in (images,[images]):
            rows=y._projection_features(net,source,tiles)
            np.testing.assert_allclose(rows[:,-3:],[[0,1,.8],[0,0,.9],[1,0,.8]])
            self.assertFalse(net.model[-1]._forward_pre_hooks)
        with patch.object(net.model[-1],'forward',side_effect=ValueError("failure")):
            with self.assertRaisesRegex(ValueError,"failure"):
                y._projection_features(net,images,tiles)
        self.assertFalse(net.model[-1]._forward_pre_hooks)
        self.assertEqual(y._rejection_tiles(train,{3:marks[3][1:2]}),[])
        self.assertEqual(len(y._rejection_tiles(train,marks,limit=1)),1)

    def test_kernel_rejection_suppresses_similar_features_and_preserves_others(self):
        net=nn.Linear(2,2)
        features=torch.eye(448)[:10]
        labels=torch.zeros(10,3)
        labels[:,2]=.90
        labels[0,0]=1
        labels[1,1]=1
        rows=torch.cat([features,labels],1)
        with patch.object(y,'_projection_features',return_value=rows):
            y._correct_rejections(net,None,None)
        self.assertEqual(tuple(net.rejection_projection.shape),(65,449))
        # The first centre and a visually similar example should lose
        # confidence, while an unrelated explicit positive stays unchanged.
        view=torch.stack([features[0],features[0]+.05*features[1],features[1]])[None]
        raw=torch.rand(1,5,3)
        raw[:,4]=.9
        with patch.object(y,'_with_features',return_value=(raw.clone(),None)), \
             patch.object(y,'_suppression_features',return_value=view):
            out=y._run_model(net,None)
        self.assertTrue(torch.equal(raw[:,:4],out[:,:4]))
        self.assertTrue((out[:,4,:2]<.10).all())
        self.assertEqual(raw[0,4,2],out[0,4,2])
        for few in (rows[1:],rows[:4],rows[:0]):
            other=nn.Linear(2,2)
            with patch.object(y,'_projection_features',return_value=few):
                y._correct_rejections(other,None,None)
            self.assertFalse(hasattr(other,'rejection_projection'))

    def test_resize_registers_centers_and_protects_positive_under_brush(self):
        # Exercise rounding on both axes, including subpixel annotations.
        v,x=np.indices((97,131))+.5
        image=np.exp(-((x-46.5)**2+(v-37.5)**2)/32).astype(np.float32)
        marks=[dict(field=8,x=46.5,y=37.5,kind='positive'),
               dict(field=8,x=104.25,y=19.,kind='negative')]
        path=dict(field=8,points=[[4.,37.5],[121.,37.5]],radius=6.)
        for diameter in (41.,72.,110.):
            with self.subTest(diameter=diameter):
                train,labels,brush=y._prepare({8:image,9:None},marks,[path],diameter)
                h,w=(round(n*72/diameter) for n in image.shape)
                self.assertEqual(set(train),{8})
                self.assertEqual(train[8].shape,(h,w))
                np.testing.assert_allclose(labels[8],[[46.5*w/131,37.5*h/97,1],
                                                       [104.25*w/131,19*h/97,0]])
                v,x=np.indices((h,w))+.5
                centroid=[np.average(a,weights=train[8]) for a in (x,v)]
                np.testing.assert_allclose(centroid,labels[8][0][:2],atol=.005,rtol=0)
                # Nearest source pixel centers for independently rounded shapes.
                x=np.floor((np.arange(w)+.5)*131/w)+.5
                v=np.floor((np.arange(h)[:,None]+.5)*97/h)+.5
                dx=x-x.clip(4,121)
                painted=dx**2+(v-37.5)**2<=6**2
                protected=(x-46.5)**2+(v-37.5)**2<=(diameter*.5)**2
                np.testing.assert_array_equal(brush[8],painted & ~protected)

    def test_invalid_scales_and_images_fail_before_training(self):
        image=np.arange(9,dtype=np.float32).reshape(3,3)
        for diameter in (0.,-1.,np.nan,np.inf):
            with self.assertRaises(ValueError):
                y.geometry(image.shape,diameter)
        for bad in (image[:1],image[None],image.astype(np.int32),image*0,image*np.nan):
            with self.assertRaises(ValueError):
                y._resized(bad,bad.shape)

    def test_roundoff_rejected_before_resize_without_dropping_weak_signal(self):
        shape = (512,640)
        grid, _ = y.geometry(shape,90.36)
        # A one-step deviation at a corner can turn an otherwise flat
        # interior into high-contrast texture after resizing and filtering.
        for value in (.1, -10000., 1.e-26):
            a = np.full(shape, value, np.float32)
            a[0,0] = np.nextafter(a[0,0], np.float32(0))
            with self.subTest(value=value), patch.object(y.F, 'interpolate') as resize:
                with self.assertRaises(UnusableImage) as caught:
                    y._resized(a, grid)
                self.assertEqual(caught.exception.reason, 'near_constant')
                resize.assert_not_called()
        rng = np.random.default_rng(6)
        noise = rng.normal(size=shape).astype(np.float32)
        masked = np.full(shape, .1, np.float32)
        masked[:32,:32] += noise[:32,:32]*1.e-6
        for a in (noise*1.e-26, .1+noise*1.e-6, masked):
            self.assertIs(y._resized(a, shape), a)
            expected = torch.nn.functional.interpolate(torch.from_numpy(a)[None,None], grid,
                mode='bilinear', align_corners=False, antialias=True)[0,0].numpy()
            np.testing.assert_array_equal(y._resized(a, grid), expected)

    def test_junk_requires_full_source_support_and_protects_manual_marks(self):
        # Fractional source cell boundaries, an unmasked crack and a small
        # protected island exercise both shrinking and expanding masks.
        mask=np.ones((117,193),bool)
        mask[:,111]=False
        mask[34:36,32:43]=False
        original=mask.copy()
        for h,w in ((117,193),(81,137),(189,291)):
            image=np.empty((h,w),np.float32)
            labels=[[34.25,51.25,1],[123.,16.,0]]
            brush=np.zeros((h,w),bool)
            brush[40:64,80:88]=True
            got=y._junk_interiors({2:image},{2:labels},{2:brush},{2:mask})[2]
            v,x=np.ogrid[:h,:w]
            # A pixel belongs to a source interval if it has positive overlap.
            top,bottom=v*117,(v+1)*117
            left,right=x*193,(x+1)*193
            ref=~brush & ~((left<112*w)&(right>111*w))
            ref &= ~((top<36*h)&(bottom>34*h)&(left<43*w)&(right>32*w))
            for u,b,pos in labels:
                ref &= (v+.5-b)**2+(x+.5-u)**2>(.6*72 if pos else 16)**2
            np.testing.assert_array_equal(got,ref)
            np.testing.assert_array_equal(mask,original)

    def test_mixed_sizes_rotations_and_reflections_register_all_targets(self):
        rng=np.random.default_rng(5)
        images={5:rng.normal(size=(133,195)).astype(np.float32),
                7:rng.normal(size=(193,107)).astype(np.float32)}
        labels={5:[[38.5,39.5,1],[120.5,51.5,1],[73.5,112.5,1]],
                7:[[60.5,158.5,0],[29.5,22.5,0],[81.5,60.5,0]]}
        mask=np.zeros(images[7].shape,bool)
        mask[30:145,25:65]=True
        junk=np.zeros(images[5].shape,bool)
        junk[72:130,105:182]=True
        crops=y._Crops(images,labels,'cpu',173,{7:mask},{5:junk})
        anchors,_=y._anchors('cpu')
        tiles,xy,kind,valid,side,paint,weak=crops.draw(anchors)
        self.assertEqual(tiles.shape,(y.BATCH,3,y.SIDE,y.SIDE))
        self.assertTrue(torch.isfinite(tiles).all())
        self.assertEqual(kind[:,0].tolist(),[1.]*(y.BATCH-2)+[0.,0.])
        self.assertTrue((weak[-3]&valid[-3]).any())
        # The weak draw has its own random stream and does not replace
        # a manual rejection tile, or change the other seven augmentations.
        baseline=y._Crops(images,labels,'cpu',173,{7:mask}).draw(anchors)
        self.assertIsNone(baseline[-1])
        unaffected=torch.arange(y.BATCH)!=y.BATCH-3
        torch.testing.assert_close(tiles[unaffected],baseline[0][unaffected],rtol=0,atol=0)
        for i in range(y.BATCH):
            key=5 if kind[i,0] else 7
            h,w=images[key].shape
            # Recover the affine map from the three annotated centers alone.
            # Compare the masks with an independent lookup on native pixels.
            mat=np.column_stack((xy[i].numpy(),np.ones(3)))
            transform=np.linalg.solve(mat,np.array(labels[key])[:,:2])
            scale=np.linalg.norm(transform[0])
            self.assertAlmostEqual(float(side[i])*scale,y.BOX,places=3)
            src=anchors.numpy()@transform[:2]+transform[2]
            inside=((src>=0)&(src<[w,h])).all(axis=1)
            owned=((anchors.numpy()>=16)&(anchors.numpy()<y.SIDE-16)).all(axis=1)
            np.testing.assert_array_equal(valid[i],inside & owned)
            expected=np.zeros(len(src),bool)
            if key==7:
                x,v=src[inside].astype(int).T
                expected[inside]=mask[v,x]
            np.testing.assert_array_equal(paint[i],expected)
            expected.fill(False)
            if key==5:
                x,v=src[inside].astype(int).T
                expected[inside]=junk[v,x]
            np.testing.assert_array_equal(weak[i],expected)
            # Contrast jitter changes brightness, but not image registration.
            # Compare against bilinear interpolation at interior tile pixels.
            v,x=np.mgrid[0:y.SIDE:4,0:y.SIDE:4].reshape(2,-1)
            uv=(np.column_stack((x,v))+.5)@transform[:2]+transform[2]-.5
            keep=((uv>=0)&(uv<[w-1,h-1])).all(axis=1)
            u,b=uv[keep].T
            j,k=u.astype(int),b.astype(int)
            a=crops.images[0 if key==5 else 1][0,0].numpy()
            ref=((1-b+k)*((1-u+j)*a[k,j]+(u-j)*a[k,j+1])+
                 (b-k)*((1-u+j)*a[k+1,j]+(u-j)*a[k+1,j+1]))
            actual=tiles[i,0,v[keep],x[keep]].numpy()
            self.assertGreater(np.corrcoef(ref,actual)[0,1],.96)

    def test_rejections_positive_priority_and_invalid_gradient(self):
        # One positive, one explicit reject, one brush reject, one unknown
        # and one invalid (reflected) anchor. Regression is local to centers.
        anchors=torch.tensor([[40.,40.],[104.,40.],[168.,40.],[232.,40.],[296.,40.]])
        def gradient(overlap):
            raw=torch.zeros((1,65,1,5),requires_grad=True)
            points=anchors[[0,1,4,0]][None]
            kind=torch.tensor([[1,0,0,0 if overlap else -1]])
            valid=torch.tensor([[True,True,True,True,False]])
            paint=torch.tensor([[overlap,False,True,False,True]])
            loss=y._loss([raw],anchors,torch.full((5,),8.),points,kind,valid,
                         torch.tensor([64.]),paint)
            loss.backward()
            return raw.grad[0,:,0]
        grad=gradient(False)
        torch.testing.assert_close(gradient(True),grad)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertLess(grad[64,0],0)
        self.assertGreater(grad[64,1],0)
        self.assertEqual(grad[64,1],grad[64,2])
        self.assertNotEqual(grad[64,1],grad[64,3])
        self.assertGreater(grad[:64,0].abs().sum(),0)
        self.assertFalse(grad[:64,1:].any())
        self.assertFalse(grad[:,4].any())

    def test_junk_has_weak_negative_gradient_no_overlap_or_foreground_inflation(self):
        anchors=torch.tensor([[40.,40.],[76.,40.],[108.,40.],[153.,40.],
                              [202.,40.],[234.,40.],[290.,40.]])
        # Positive, localization guard, explicit reject, brush, junk, unknown,
        # and invalid padding. The first four must keep their normal targets.
        def gradient(junk,include=True):
            raw=torch.full((1,65,1,7),-2.,requires_grad=True)
            valid=torch.tensor([[True,True,True,True,include,True,False]])
            paint=torch.tensor([[False,False,False,True,False,False,False]])
            loss=y._loss([raw],anchors,torch.full((7,),8.),anchors[None,[0,2]],
                         torch.tensor([[1,0]]),valid,torch.tensor([64.]),paint,junk)
            loss.backward()
            return raw.grad[0,:,0]
        masked=torch.tensor([[True,True,True,True,True,False,True]])
        grad=gradient(masked)
        ref=gradient(None,False)
        keep=torch.arange(7)!=4
        torch.testing.assert_close(grad[:,keep],ref[:,keep],rtol=0,atol=0)
        self.assertGreater(grad[64,4],0)
        self.assertLess(grad[64,4],grad[64,2])
        self.assertFalse(grad[:64,4].any())
        self.assertFalse(grad[:,6].any())
        torch.testing.assert_close(gradient(torch.zeros_like(masked)),gradient(None),rtol=0,atol=0)

    def test_late_labels_in_crowded_images_reach_the_loss(self):
        anchors=torch.tensor([[40.,40.],[104.,40.],[168.,40.]])
        raw=torch.randn((1,65,1,3),generator=torch.Generator().manual_seed(443))
        def loss(n):
            xy=torch.cat([torch.full((n,2),512.),anchors[:2]+1.])[None]
            kind=torch.ones((1,n+2))
            kind[0,-1]=0
            return y._loss([raw],anchors,torch.full((3,),8.),xy,kind,
                           torch.ones((1,3),dtype=torch.bool),torch.tensor([64.]))
        torch.testing.assert_close(loss(0),loss(260),rtol=0,atol=0)

    def test_brush_only_field_and_unknown_mass_prior(self):
        shape=(89,113)
        images={i:np.arange(np.prod(shape),dtype=np.float32).reshape(shape) for i in [2,7]}
        marks=[dict(field=2,kind='positive',x=36.,y=55.)]
        path=dict(field=7,points=[[10.,30.],[105.,65.]],radius=10.)
        train,labels,brush=y._prepare(images,marks,[path],72)
        self.assertEqual(labels[7],[])
        crops=y._Crops(train,labels,'cpu',37,brush)
        anchors,stride=y._anchors('cpu')
        _,xy,kind,valid,side,paint,junk=crops.draw(anchors)
        self.assertIsNone(junk)
        i=slice(-2,-1)
        self.assertTrue((kind[i]==-1).all())
        rejected=valid[i]&paint[i]
        unknown=valid[i]&~paint[i]
        self.assertTrue(rejected.any() and unknown.any())
        raw=torch.full((1,65,1,len(anchors)),-6.,requires_grad=True)
        loss=y._loss([raw],anchors,stride,xy[i],kind[i],valid[i],side[i],paint[i])
        loss.backward()
        grad=raw.grad[:,64,0]
        # With vanishing total mass, unknowns are pushed up, rejects down.
        self.assertTrue((grad[unknown]<0).all())
        self.assertTrue((grad[rejected]>0).all())
        self.assertFalse(raw.grad[:,:64].any())

    def test_window_ownership_and_padded_inference(self):
        for size in (2,319,320,321,519,520,521,1601):
            end=0
            for start,left,right in y._windows(size):
                self.assertEqual(left,end)
                self.assertTrue(0<=start<=left<right<=start+y.SIDE)
                end=right
            self.assertEqual(end,size)
        # 37 x 287 becomes 67 x 517. The tile seam at x=258.5 belongs
        # only to the second tile, even if the first gives a higher score.
        class Decoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight=nn.Parameter(torch.ones(()))
            def forward(self,tiles):
                self.shape=tiles.shape
                xywhc=[[[258.5,42.,1,1,.98],[10.,67.,1,1,.85],[.1,.1,1,1,.2]],
                       [[61.5,42.,1,1,.55],[320.,20.,1,1,.91],[319.9,66.9,1,1,.73]]]
                return (torch.tensor(xywhc).transpose(1,2),)
        net=Decoder()
        plane=np.arange(37*287,dtype=np.float32).reshape(37,287)
        picks=y.predict(net,plane,40)
        self.assertEqual(net.shape,(2,3,320,320))
        got=[[p['x'],p['y'],p['score']] for p in picks]
        np.testing.assert_allclose(got,[[286.5,36.5,.73],[143.5,42*37/67,.55],[.5,.5,.2]],
                                   rtol=0,atol=1e-5)

        for cutoff in (0, .1, .55, .6, .73, 1):
            self.assertEqual(y.predict(net,plane,40,min_score=cutoff),
                             [p for p in picks if p['score']>=cutoff])

    def test_cutoff_precedes_suppression_and_preserves_boundary_and_ties(self):
        net=nn.Conv2d(3,1,1)
        plane=np.arange(320**2,dtype=np.float32).reshape(320,320)
        # Float32 0.7 is just below Python 0.7. The two .9s compete
        # for the same centre and must retain the original tie order.
        rows=torch.tensor([[[5,5,1,1,.7],[55,40,1,1,.9],[56,41,1,1,.9],[180,74,1,1,.1]]])
        with patch.object(y,'_run_model',side_effect=lambda *_:rows.transpose(1,2).clone()):
            full=y.predict(net,plane,72)
            with patch.object(y,'_nms',wraps=y._nms) as nms:
                got=y.predict(net,plane,72,min_score=.7)
                self.assertEqual(len(nms.call_args.args[0]),2)
                self.assertEqual(got,[p for p in full if p['score']>=.7])
                self.assertEqual([p['x'] for p in got],[55.])
            rows[0,3,0]=float('nan')
            with self.assertRaisesRegex(ValueError,'Nonfinite'):
                y.predict(net,plane,72,min_score=.7)

    def test_nms_uses_euclidean_distance_across_cells(self):
        rows=np.array([[7.,8.,.2],[9.,8.,.9],[9.,16.,.6],[15.,14.,.4]])
        picks=y._nms(rows,8.)
        self.assertEqual([p['score'] for p in picks],[.9,.6])
        rows[0,2]=np.nan
        with self.assertRaises(ValueError):
            y._nms(rows,8.)

    def test_dense_nms_matches_stable_greedy_order(self):
        rng = np.random.default_rng(410)
        for spacing in (8.,36.144578,72.):
            centres = rng.uniform([0,0],[2880,2046],(900,2))
            xy = np.repeat(centres,12,axis=0)+rng.normal(0,spacing/6,(10800,2))
            rows = np.column_stack((xy,rng.integers(1,20,len(xy))*.05)).astype(np.float32)
            # Capped calls use the original greedy loop, even if the cap is unreachable.
            expected = y._nms(rows,spacing,limit=len(rows))
            with patch.object(y,'_grid_nms',wraps=y._grid_nms) as grid:
                self.assertEqual(y._nms(rows,spacing),expected)
                grid.assert_called_once()
            ranked = rows[np.argsort(-rows[:,2],kind='stable')]
            self.assertIsNotNone(y._grid_nms(ranked,spacing))
            self.assertEqual(y._nms(rows,spacing,limit=10),expected[:10])

    def test_dense_nms_checks_all_winners_and_suppression_chains(self):
        # The third point sees two winners in adjacent cells. Only the second
        # winner is in range. The fourth must survive the suppressed third.
        rows = np.array([[1.,1.,.9],[21.,9.,.8],[14.,9.,.7],[11.,17.,.6]])
        picked = y._grid_nms(rows,10.)
        np.testing.assert_array_equal(picked,rows[[0,1,3]])
        # A long chain hits the round bound. A pair exactly at the spacing
        # uses the scalar distance check and keeps both centres.
        chain = np.column_stack((np.arange(600)*9.,np.zeros(600),np.ones(600)))
        self.assertIsNone(y._grid_nms(chain,10.))
        self.assertEqual([p['x'] for p in y._nms(chain,10.)],chain[::2,0].tolist())
        chain[:,0] = np.arange(600)*10.
        self.assertEqual(len(y._nms(chain,10.)),len(chain))
        chain[-1,0] = 1e7
        self.assertEqual(len(y._nms(chain,10.)),len(chain))
        # NumPy scalar promotion can round distances differently at the boundary.
        near = np.array([[.50000012,.5,.9],[10.5,.5,.7]]*256,dtype=np.float32)
        gap = np.float32(10)
        self.assertEqual(y._nms(near,gap),y._nms(near,gap,limit=len(near)))

    def test_availability_and_checksum_without_network(self):
        with TemporaryDirectory() as tmp,patch.object(y,'version') as version, \
             patch.object(y.urllib.request,'urlopen',side_effect=AssertionError('network')):
            path=Path(tmp)/'fixture.pt'
            with patch.object(y,'weight_path',return_value=path):
                version.side_effect=y.PackageNotFoundError()
                ok,reason=y.availability('cpu')
                self.assertFalse(ok)
                self.assertIn(y.VERSION,reason)
                version.side_effect=None
                version.return_value=y.VERSION
                ok,reason=y.availability('cpu')
                self.assertFalse(ok)
                self.assertIn('--prepare-yolo',reason)
                path.write_bytes(b'fixture')
                with patch.object(y,'WEIGHT_SHA',sha256(b'fixture').hexdigest()):
                    self.assertEqual(y.availability('cpu'),(True,''))
                    self.assertEqual(y.prepare_weights(),path)
                    path.write_bytes(b'damaged')
                    with self.assertRaisesRegex(ValueError,'checksum'):
                        y.prepare_weights()
                    self.assertEqual(path.read_bytes(),b'damaged')

    def test_state_id_covers_shape_type_buffers_and_nonfinite_values(self):
        def digest(a):
            net=nn.Module()
            net.register_buffer('stats',a)
            return y.state_id(net)
        base=torch.arange(6,dtype=torch.float32)
        self.assertEqual(digest(base),digest(base.clone()))
        self.assertNotEqual(digest(base),digest(base.reshape(2,3)))
        self.assertNotEqual(digest(base),digest(base.view(torch.int32)))
        self.assertNotEqual(digest(base),digest(base+1))
        with self.assertRaises(ValueError):
            digest(base*torch.nan)

    def test_fit_cache_tracks_clicks_brush_and_diameter_across_fields(self):
        images={i:np.arange(99*115,dtype=np.float32).reshape(99,115)+i for i in [1,3,7]}
        pos=dict(field=1,x=30.,y=50.,kind='positive')
        neg=dict(field=3,x=40.,y=60.,kind='negative')
        stroke=dict(field=1,points=[[90.,39.],[98.,90.]],radius=4.)
        engine=y.YoloEngine('cpu')
        def fit(*args):
            model=nn.Module()
            model.register_buffer('unique',torch.tensor(train.call_count))
            return model,.125
        with patch.object(y,'_train',side_effect=fit) as train, \
             patch.object(y,'availability',return_value=(True,'')), \
             patch.object(y,'predict',return_value=[]) as predict:
            _,initial=engine.score(images,[pos],1,72)
            _,other=engine.score(images,[pos],7,72)
            self.assertEqual(other['new_steps'],0)
            self.assertIs(predict.call_args.args[1],images[7])
            self.assertEqual(train.call_count,1)
            _,negative=engine.score(images,[pos,neg],7,72)
            engine.score(images,[pos,neg],7,72,strokes=[stroke])
            engine.score(images,[pos,neg],7,64,strokes=[stroke])
            self.assertEqual(train.call_count,4)
            _,undo=engine.score(images,[pos],7,72)
            self.assertEqual(undo['model_id'],initial['model_id'])
            self.assertEqual(undo['new_steps'],0)
            engine.score(images,[dict(pos,x=31.)],7,72)
            self.assertEqual(train.call_count,5)
            self.assertIsNone(engine.get_model(negative['model_id']))
            self.assertIsNotNone(engine.get_model(initial['model_id']))

    def test_combined_is_lazy_and_switching_does_not_refit_yolo(self):
        engine=y.YoloEngine('cpu')
        images={1:np.arange(128**2,dtype=np.float32).reshape(128,128)}
        pos=dict(field=1,x=30.,y=50.,kind='positive')
        picks=[dict(x=30.,y=50.,score=.9),dict(x=21.,y=90.,score=.05)]
        def score(**kwargs):
            return engine.score(images,[pos],1,72,**kwargs)
        with patch.object(y,'_train',return_value=(nn.Identity(),.1)) as train, \
             patch.object(y,'availability',return_value=(True,'')), \
             patch.object(y,'predict',return_value=picks),patch('teach_ranking.fit') as fit:
            fit.return_value.active='J'
            fit.return_value.apply.return_value=[dict(picks[0],combined=.4)]
            original,initial=score()
            self.assertEqual(original,picks)
            self.assertTrue(initial['ranking_available'])
            self.assertEqual(initial['ranking'],'')
            fit.assert_not_called()
            for _ in range(2):
                ranked,info=score(ranking='combined')
                self.assertEqual(info['new_steps'],0)
                self.assertEqual(info['model_id'],initial['model_id'])
                self.assertIs(engine.get_ranker(info['model_id'],info['ranking_id']),fit.return_value)
                self.assertEqual(ranked,[dict(picks[0],combined=.4),picks[1]])
                unranked,plain=score()
                self.assertEqual(unranked,picks)
                self.assertIsNone(plain['ranking_id'])
                self.assertEqual(plain['ranking'],'')
            train.assert_called_once()
            fit.assert_called_once()

    def test_rejecting_before_first_centre_reuses_calibrated_detector(self):
        from unittest.mock import Mock
        engine=y.YoloEngine('cpu')
        library=Mock()
        library.load.return_value=nn.Identity()
        parent=y.state_id(library.load.return_value)
        images={1:np.zeros((80,90),dtype=np.float32)}
        def score(marks,ranking='yolo'):
            return engine.score(images,marks,1,72,library=library,start_model=parent,
                                calibration_source=(Path('.'),'raw'),ranking=ranking)[1]
        neg=dict(field=1,kind='negative',x=20.,y=42.)
        with patch.object(y,'make_empty'),patch.object(y,'availability',return_value=(True,'')), \
             patch('rank_calibration.load',return_value={}),patch.object(y,'predict',return_value=[]), \
             patch('teach_ranking.fit',side_effect=[Mock(active='JP'),Mock(active='JPC')]) as fit:
            self.assertTrue(score([])['ranking_available'])
            self.assertTrue(score([neg])['cache_hit'])
            fit.assert_not_called()
            initial=score([],'combined')
            revised=score([neg],'combined')
            self.assertNotEqual(initial['ranking_id'],revised['ranking_id'])
            self.assertEqual(revised['negatives'],1)
            self.assertEqual(fit.call_args.args[2],[neg])
            self.assertEqual(score([neg])['ranking'],'')
            library.load.assert_called_once()

    def test_fit_cache_depends_only_on_labelled_training_masks(self):
        images={i:np.arange(128*141,dtype=np.float32).reshape(128,141)+i for i in [1,3]}
        pos=dict(field=1,x=30.,y=50.,kind='positive')
        mask=np.zeros(images[1].shape,bool)
        engine=y.YoloEngine('cpu')
        def score(**opts):
            return engine.score(images,[pos],3,72,**opts)[1]
        with patch.object(y,'_train',return_value=(nn.Identity(),.1)) as train, \
             patch.object(y,'availability',return_value=(True,'')), \
             patch.object(y,'predict',return_value=[]):
            initial=score()
            self.assertEqual((initial['junk_fields'],initial['junk_pixels']),(0,0))
            self.assertTrue(score(masks={1:mask,3:~mask})['cache_hit'])
            self.assertTrue(score(masks={1:None,3:object()})['cache_hit'])
            for bad in (mask[:-1],mask.astype(np.uint8),object()):
                with self.assertRaisesRegex(ValueError,'boolean junk masks'):
                    score(masks={1:bad})
            mask[49:52,29:32]=True
            self.assertEqual(score(masks={1:mask})['junk_pixels'],0)
            self.assertNotIn('junk',train.call_args.kwargs)
            mask[20:104,90:130]=True
            info=score(masks={1:mask,3:~mask})
            self.assertEqual((info['junk_fields'],info['junk_pixels']),(1,84*40))
            self.assertEqual(info['negatives'],0)
            self.assertEqual(set(train.call_args.kwargs['junk']),{1})
            self.assertTrue(score(masks={1:mask.copy()})['cache_hit'])
            mask[20,90]=False
            self.assertFalse(score(masks={1:mask})['cache_hit'])
            self.assertTrue(score()['cache_hit'])


if __name__=='__main__':
    unittest.main()
