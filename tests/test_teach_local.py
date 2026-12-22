# SPDX-License-Identifier: AGPL-3.0-only
"""Offline tests for aligned folder import. The native dialog is always mocked."""
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import mrcfile
import numpy as np
from PIL import Image

from cs_bridge import UnusableImage
from teach_local import FolderPicker, Frame, files_in, local_source
from teach_session import TeachingRoom, TeachingSession


def mrc(path, image, pixel=1.25, swap=False):
    with mrcfile.new(path, overwrite=True) as f:
        f.set_data(np.asarray(image, dtype=np.float32))
        f.voxel_size = pixel
        if swap:
            f.header.mapc, f.header.mapr = 2, 1


class LocalTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.raw, self.den, self.logs = [self.root/name for name in ("raw images","den","logs")]
        self.raw.mkdir()
        self.den.mkdir()
        y,x = np.indices((163,185))
        self.a = (200*y+x).astype(np.float32)

    def source(self, **kw):
        kw.setdefault("diameter", 40.)
        return local_source(self.raw, self.logs, **kw)

    def test_aligned_formats_order_and_single_source(self):
        mrc(self.raw/"b.mrcs", self.a[None])
        mrc(self.raw/"a.MRC", self.a)
        inferred = self.source()
        self.assertEqual((inferred.pixel,inferred.diameter), (1.25,32.))
        np.save(self.raw/"c.npy", self.a.astype(np.int32))
        Image.fromarray(self.a.astype(np.uint16)).save(self.raw/"d.tif")
        np.save(self.raw/".hidden.npy", self.a)
        (self.raw/"linked.npy").symlink_to(self.raw/"c.npy")
        (self.raw/"notes.txt").write_text("ignored")
        with self.assertRaises(ValueError):
            self.source()
        s = self.source(pixel=1.25, training=2)
        rows = list(s.fields.values())
        self.assertEqual([r["filename"] for r in rows], ["a.MRC","b.mrcs","c.npy","d.tif"])
        self.assertEqual([r["training"] for r in rows], [True,True,False,False])
        self.assertEqual(s.sources, ["raw"])
        for i in s.fields:
            a = s.plane(i,"raw")
            self.assertEqual(a.dtype, np.float32)
            np.testing.assert_array_equal(a, self.a)
            self.assertIsNone(s.mask(i))
        self.assertRaises(ValueError, s.plane, 0, "denoised")
        np.save(self.raw/"d.npy", self.a)
        self.assertRaises(ValueError, files_in, self.raw)

    def test_one_grayscale_plane_per_file(self):
        mrc(self.raw/"volume.mrcs", np.stack([self.a,self.a]))
        mrc(self.raw/"swapped.mrc", self.a, swap=True)
        np.save(self.raw/"movie.npy", self.a[None])
        img = Image.fromarray(self.a)
        img.save(self.raw/"stack.tiff", save_all=True, append_images=[img])
        img.convert("RGB").save(self.raw/"color.tif")
        for path in self.raw.iterdir():
            with self.subTest(path=path.name), self.assertRaises(ValueError):
                Frame.inspect(path)
        for value in (0.,np.nan,np.inf):
            np.save(self.den/"bad.npy", np.full(self.a.shape,value))
            self.assertRaises(ValueError, Frame.inspect(self.den/"bad.npy").read, 1)
        almost = np.full_like(self.a, .1)
        almost[0,0] = np.nextafter(almost[0,0], np.float32(1))
        np.save(self.den/"bad.npy", almost)
        with self.assertRaisesRegex(UnusableImage, 'bad.npy') as caught:
            Frame.inspect(self.den/"bad.npy").read(1)
        self.assertEqual(caught.exception.reason, 'near_constant')

    def test_sampling_diameter_and_training_limits(self):
        mrc(self.raw/"a.mrc", self.a)
        mrc(self.raw/"b.mrc", self.a, pixel=1.5)
        self.assertRaises(ValueError, self.source)
        for field,values in [("pixel", [0,-1,True,np.nan,np.inf,"2"]),
                             ("diameter", [0,-1,True,np.nan,np.inf,"8",7.99,81.5]),
                             ("training", [False,0,-1,1.5,3])]:
            for value in values:
                with self.subTest(field=field,value=value), self.assertRaises(ValueError):
                    self.source(**{"pixel":1.,field:value})
        s = self.source(pixel=1., diameter=8., training=2)
        self.assertTrue(all(row["training"] for row in s.fields.values()))

    def test_paired_stems_grids_binning_and_pixel_centres(self):
        mrc(self.raw/"a.mrc", self.a)
        self.assertRaises(ValueError, self.source, denoised=self.raw)
        mrc(self.den/"wrong.mrc", self.a)
        self.assertRaises(ValueError, self.source, denoised=self.den)
        mrc(self.den/"a.mrcs", self.a, pixel=1.75)
        self.assertRaises(ValueError, self.source, denoised=self.den)
        mrc(self.den/"a.mrcs", self.a[:-1])
        self.assertRaises(ValueError, self.source, denoised=self.den)
        (self.den/"a.mrcs").unlink()
        np.save(self.den/"a.npy", -self.a)
        s = self.source(diameter=100., denoised=self.den)
        self.assertEqual(s.sources, ["raw","denoised"])
        row = s.fields[0]
        self.assertEqual((row["bin"],row["height"],row["width"]), (3,54,61))
        self.assertEqual((row["nativeShape"],row["nativePixel"]), (self.a.shape,1.25))
        self.assertEqual(s.diameter*s.pixel, 100.)
        # For a linear ramp each area mean equals the value at its centre.
        # The bottom row and last two columns must not stretch the grid.
        y,x = (np.indices((54,61))+.5)*s.pixel/1.25-.5
        expected = 200*y+x
        np.testing.assert_array_equal(s.plane(0,"raw"), expected)
        np.testing.assert_array_equal(s.plane(0,"denoised"), -expected)

    def test_pair_without_raw_header_uses_explicit_sampling(self):
        np.save(self.raw/"same.npy", self.a)
        mrc(self.den/"same.mrc", -self.a, pixel=1.5)
        self.assertRaises(ValueError, self.source, pixel=1.25, denoised=self.den)
        paired = self.source(pixel=1.5, denoised=self.den)
        np.testing.assert_array_equal(paired.plane(0,"denoised"), -self.a)
        self.assertNotEqual(paired.path, self.source(pixel=1.5).path)

    @patch("teach_local.choose_folder")
    def test_chooser_mixed_folder_and_header_checks(self, choose):
        choose.return_value = self.raw
        picker = FolderPicker(self.logs)
        mrc(self.raw/"a.mrc", self.a)
        mrc(self.raw/"b.mrc", self.a, pixel=2.)
        token = picker.handle(dict(op="choose"))["token"]
        self.assertRaises(ValueError, picker.handle, dict(op="open", token=token, diameter=40.))
        mrc(self.raw/"b.mrc", self.a)
        self.assertEqual(picker.handle(dict(op="choose"))["pixel"], 1.25)
        np.save(self.raw/"c.npy", self.a)
        item = picker.handle(dict(op="choose"))
        self.assertIsNone(item["pixel"])
        request = dict(op="open",token=item["token"],diameter=40.)
        self.assertRaises(ValueError, picker.handle, request)
        self.assertEqual(picker.handle(dict(request,pixel=1.25)).pixel,1.25)

    def test_reopen_isolation_and_changed_file_guard(self):
        for n in ("one","two"):
            np.save(self.raw/f"{n}.npy",self.a)
        before = {p:p.read_bytes() for p in self.raw.iterdir()}
        s = self.source(pixel=1.)
        session = TeachingSession(s)
        req = dict(sample=s.name, version=session.version, op="add", kind="positive",
                   field=0, x=4.75, y=23.25)
        self.assertRaises(ValueError, session.edit, dict(req,field=1))
        self.assertRaises(ValueError, session.edit, dict(req,x=s.fields[0]["width"]))
        state = session.edit(req)
        self.assertEqual(s.path.parent, self.logs)
        reopened = self.source(pixel=1.)
        self.assertEqual(TeachingSession(reopened).state(), state)
        self.assertEqual(before, {p:p.read_bytes() for p in self.raw.iterdir()})
        for change in ({"training":2},{"diameter":41.},{"pixel":1.25}):
            other = self.source(**{"pixel":1.,**change})
            self.assertNotEqual(other.path, s.path)
            self.assertFalse(TeachingSession(other).marks)
        np.save(self.raw/"one.npy", self.a[:-1])
        self.assertRaises(ValueError, s.plane, 0, "raw")
        self.assertNotEqual(self.source(pixel=1.).path, s.path)

    def test_live_size_reuses_original_bin_and_native_coordinates(self):
        mrc(self.raw/'a.mrc',self.a)
        src = self.source(diameter=65.)
        session = TeachingSession(src)
        initial = session.state()
        self.assertEqual(initial['diameterOrigin'],'Folder setup')
        self.assertEqual(initial['fields'][0]['bin'],2)
        state = session.edit(dict(sample=src.name,version=session.version,op='diameter',
                                  field=0,diameter_A=40.))
        self.assertEqual(state['title'],'raw images · 40 Å')
        self.assertEqual(state['fields'],initial['fields'])
        self.assertEqual((state['pixel'],state['diameter'],state['initialDiameter_A']),(2.5,16.,65.))
        self.assertEqual(TeachingSession(self.source(diameter=65.)).state(),state)

    @patch("teach_local.subprocess.run")
    def test_native_chooser_authorization(self, run):
        mrc(self.raw/"image.mrc", self.a)
        picker = FolderPicker(self.logs)
        request = dict(op="open",token="forged",diameter=40.,folder=str(self.den))
        self.assertRaises(ValueError, picker.handle, request)
        run.assert_not_called()
        run.return_value = CompletedProcess([],0,str(self.raw)+"/\n","")
        chosen = picker.handle(dict(op="choose"))
        self.assertEqual((chosen["name"],chosen["pixel"],chosen["count"]), ("raw images",1.25,1))
        self.assertNotIn(str(self.root),str(chosen))
        self.assertRaises(ValueError, picker.handle, request)
        request["token"] = chosen["token"]
        self.assertRaises(ValueError, picker.handle, dict(request,diameter=0))
        authorized = picker.handle(request)
        self.assertEqual(authorized.identity,self.source().identity)
        self.assertRaises(ValueError, picker.handle, request)
        room = TeachingRoom(self.logs, studies=False, folder_picker=True)
        self.assertEqual(room.register(authorized)["selected"], authorized.name)
        self.assertEqual(room.get(authorized.name).state()["sources"], ["raw"])
        request["token"] = picker.handle(dict(op="choose"))["token"]
        run.return_value = CompletedProcess([],1,"","cancelled (-128)")
        self.assertEqual(picker.handle(dict(op="choose")), {"cancelled":True})
        self.assertRaises(ValueError, picker.handle, request)
        run.return_value = CompletedProcess([],1,"","other error")
        self.assertRaises(ValueError, picker.handle, dict(op="choose"))

    @patch("teach_local.choose_folder")
    def test_optional_denoised_folder_requires_authorized_pair(self, choose):
        picker = FolderPicker(self.logs)
        mrc(self.raw/"image.mrc",self.a)
        np.save(self.den/"image.npy",-self.a)
        choose.side_effect = [self.raw,None,self.den]
        token = picker.handle(dict(op="choose"))["token"]
        req = dict(op="open",token=token,diameter=40.,paired="invalid")
        self.assertRaises(ValueError,picker.handle,req)
        pair = dict(op="pair",token=token)
        self.assertTrue(picker.handle(pair)["cancelled"])
        req["paired"] = picker.handle(pair)["token"]
        s = picker.handle(req)
        self.assertEqual(s.sources,["raw","denoised"])
        np.testing.assert_array_equal(s.plane(0,"denoised"),-self.a)
        self.assertRaises(ValueError,picker.handle,req)


if __name__=="__main__":
    unittest.main()
