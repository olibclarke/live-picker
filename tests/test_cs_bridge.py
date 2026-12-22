# SPDX-License-Identifier: AGPL-3.0-only
"""Disconnected controller and round-trip tests. No credentials or server access."""
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import Mock, patch

import numpy as np

import cs_bridge as bridge


U = [2**64-3, 2**63+555]
MRC = unittest.skipUnless(importlib.util.find_spec("mrcfile"), "Install mrcfile for MRC fixture checks")


def dataset():
    return {"uid": np.array(U,dtype=np.uint64),
            "micrograph_blob/path": np.array([b"J2/stack.mrcs", b"J2/stack.mrcs"]),
            "micrograph_blob/psize_A": np.full(2,1.25),
            "micrograph_blob/idx": np.array([1,0]),
            "micrograph_blob/shape": np.tile([42,54],(2,1)),
            "ctf/exp_group_id": np.array([14,9])}


def denoised_dataset():
    d = dataset()
    for key,values in dict(path=["J10/den.mrcs"]*2,idx=[0,1],
                           shape=[[21,27]]*2,psize_A=[2.5]*2).items():
        d[bridge.DENOISED+"/"+key] = np.asarray(values)
    return d


def job(key, data, kind="exposure"):
    group = "particles" if kind == "particle" else "exposures"
    spec = Obj(type=kind, num_items=len(data["uid"]), slots=[],
               results=[Obj(name=col.split("/")[0],dtype="blob") for col in data if "/" in col])
    def load(name, slots):
        assert name == group
        return {k:v for k,v in data.items() if k == "uid" or k.split("/")[0] in slots}
    return Obj(uid=key, status="completed", outputs={group:spec}, load_output=load)


def allocate(name, n):
    assert name == "particles"
    result = {"uid":np.arange(201, 201+n, dtype=np.uint64)}
    for key,dtype in {"micrograph_uid":"u8","micrograph_path":object, "micrograph_shape":"2u4",
                      "micrograph_psize_A":"f4", "center_x_frac":"f4","center_y_frac":"f4",
                      "diameter_A":"f4","exp_group_id":"u4","micrograph_idx":"u4"}.items():
        result["location/"+key] = np.zeros(n,dtype=dtype)
    return result


def scored_output(name, n):
    output = allocate(name, n)
    for col in ('pick_stats/ncc_score','pick_stats/power'):
        output[col] = np.zeros(n, np.float32)
    return output


class BridgeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = dataset()
        self.jobs = {"J9":job("J9",self.raw)}
        output = Mock(uid="J99")
        output.alloc_output.side_effect = allocate
        output.run.return_value = nullcontext()
        output.connect.return_value = True
        def save(name, rows):
            # Reload in the opposite order to test UID-based verification.
            self.jobs["J99"] = job("J99",{k:v[::-1] for k,v in rows.items()},"particle")
        output.save_output.side_effect = save
        self.output = output
        self.cs = Obj(dir=self.root, find_job=self.jobs.__getitem__,find_workspace=Mock(),
                      create_external_job=Mock(return_value=output))
        connection = patch.object(bridge,"connect",return_value=self.cs)
        self.connect = connection.start()
        self.addCleanup(connection.stop)
        self.manifest,self.get = bridge.open_source("p1","j9",bin=2)
        self.manifest_path = self.root/"manifest.json"
        self.manifest_path.write_text(json.dumps(self.manifest))
        self.picks = self.root/"marks.json"
        self.marks = [dict(uid=str(U[1]),x_frac=.125,y_frac=.25),
                      dict(uid=str(U[0]),x_frac=.375,y_frac=.5)]
        self.picks.write_text(json.dumps(dict(picks=self.marks,diameter_A=280)))

    def make_mrc(self, path, values):
        import mrcfile
        path.parent.mkdir(exist_ok=True)
        with mrcfile.new(path) as f:
            f.set_data(values.astype(np.float32))

    def test_source_indices_are_export_only_and_include_the_offset(self):
        def plane(project, info, native, *args):
            return np.zeros(native['shape'], np.float32)
        with patch.object(bridge, 'load_plane', side_effect=plane):
            whole = bridge.export_subset('P1', 'J9', self.root/'full')
            subset = bridge.export_subset('P1', 'J9', self.root/'partial', offset=1, limit=1)
        self.assertEqual([(r['source_index'], r['idx']) for r in whole['images']], [(0,1),(1,0)])
        row, = subset['images']
        self.assertEqual((row['source_index'], row['uid'], row['raw']), (1, str(U[1]), 'raw/0.npy'))
        self.assertEqual(json.loads((self.root/'partial/manifest.json').read_text()), subset)
        stream, _ = bridge.open_source('P1', 'J9', offset=1)
        self.assertNotIn('source_index', stream['images'][0])
        self.assertEqual(stream['images'][0]['uid'], row['uid'])

    def test_raw_binning_matches_float32_reduction_bit_for_bit(self):
        rng = np.random.default_rng(308)
        for factor in range(1, 11):
            for dtype in ('f2', 'f4', '>f4', 'i2', 'u2'):
                # Cross a strip boundary, exercise cancellation and leave
                # incomplete bins at the right and bottom of the plane.
                a = rng.standard_normal((35*factor+1, 19*factor+1), dtype=np.float32)
                a *= np.exp2(rng.integers(-12, 12, size=a.shape))
                if dtype == 'u2':
                    a = np.abs(a)
                a = a.astype(dtype)
                for plane in (a, a[:, ::-1], a[:, :factor].copy()):
                    h, w = (n//factor for n in plane.shape)
                    ref = plane[:h*factor, :w*factor].reshape(h, factor, w, factor)
                    expected = ref.mean((1, 3), dtype=np.float32)
                    actual = bridge._bin_raw(plane, factor)
                    self.assertEqual(actual.dtype, np.float32)
                    np.testing.assert_array_equal(actual.view('u4'), expected.view('u4'))

    @MRC
    def test_truncated_and_complex_mrc_are_structural_failures(self):
        import mrcfile
        import warnings
        data = np.arange(42*54,dtype=np.float32).reshape(42,54)
        for kind, match in (("short","truncated"),("header","header"),("complex","real-valued")):
            path = self.root/(kind+".mrc")
            with mrcfile.new(path) as f:
                f.set_data(data*1j if kind=="complex" else data)
            if kind!="complex":
                path.write_bytes(path.read_bytes()[:128 if kind=="header" else -1024])
            row = dict(file=path.name,idx=0,native_shape=[42,54],native_psize_A=1.25)
            for den in (False, True):
                with self.subTest(kind=kind,denoised=den), warnings.catch_warnings():
                    warnings.filterwarnings("ignore", "Error opening memmap", RuntimeWarning)
                    with self.assertRaisesRegex(ValueError,match) as caught:
                        bridge.load_plane(self.cs,row,row,2,None,denoised=den)
                    self.assertIn(path.name,str(caught.exception))
                    self.assertNotIsInstance(caught.exception,bridge.UnusableImage)
            with self.assertRaisesRegex(ValueError,match), bridge.open_mrc(path,path.name):
                self.fail("A malformed or complex image should not be processed")

    @MRC
    def test_half_precision_stack_binning_and_invalid_pixels(self):
        import mrcfile
        path = self.root/'half.mrcs'
        a = np.random.default_rng(33).standard_normal((2, 101, 172)).astype(np.float16)
        with mrcfile.new(path) as f:
            f.set_data(a)
            f.data[0, 3, 4] = np.nan
        row = dict(file=path.name, idx=1, native_shape=[101, 172])
        image = bridge.load_plane(self.cs, row, row, 3, None)
        expected = a[1, :99, :171].reshape(33, 3, 57, 3).mean((1, 3), dtype=np.float32)
        np.testing.assert_array_equal(image, expected)
        with self.assertRaisesRegex(bridge.UnusableImage, 'NaN or infinity') as caught:
            bridge.load_plane(self.cs, dict(row, idx=0), row, 3, None)
        self.assertEqual(caught.exception.reason,"nonfinite")

    @MRC
    def test_fully_masked_denoised_plane_but_not_metadata_errors_is_skippable(self):
        self.make_mrc(self.root/"masked.mrc",np.zeros((42,54),np.float32))
        row = dict(file="masked.mrc",idx=0,native_shape=[42,54],native_psize_A=2.)
        with self.assertRaises(bridge.UnusableImage) as caught:
            bridge.load_plane(self.cs,row,row,2,None,denoised=True)
        self.assertEqual(caught.exception.reason,"constant")
        with self.assertRaisesRegex(ValueError,"shape") as caught:
            bridge.load_plane(self.cs,dict(row,native_shape=[42,55]),row,2,None,denoised=True)
        self.assertNotIsInstance(caught.exception,bridge.UnusableImage)

    @MRC
    def test_lazy_read_and_partial_bins(self):
        stack = np.arange(2*42*54,dtype=np.float32).reshape(2,42,54)
        self.make_mrc(self.root/"J2/stack.mrcs",stack)
        self.assertEqual([m["uid"] for m in self.manifest["images"]],list(map(str,U)))
        self.assertEqual(self.manifest["images"][0]["shape"],[21,27])
        np.testing.assert_array_equal(self.get(0),stack[1].reshape(21,2,27,2).mean((1,3)))
        out = self.root/"export"
        info = bridge.export_subset("1","J9:exposures",out,offset=1,limit=1,diameter=480)
        self.assertEqual(info["bin"],4)
        item, = info["images"]
        self.assertEqual(item["shape"],[10,13])
        self.assertEqual(item["psize_A"],5)
        np.testing.assert_array_equal(np.load(out/item["raw"]),stack[0,:40,:52].reshape(10,4,13,4).mean((1,3)))
        self.assertEqual(json.loads((out/"manifest.json").read_text()),info)
        self.cs.create_external_job.assert_not_called()

    @MRC
    def test_denoised_reordered_shrunk_input(self):
        stack = np.arange(2*21*27,dtype=np.float32).reshape(2,21,27)
        self.make_mrc(self.root/"J10/den.mrcs",stack)
        d = {k:v[::-1] for k,v in dataset().items()}
        for key, values in {"path":["J10/den.mrcs"]*2,"idx":[0,1],
                            "shape":[[21,27]]*2,"psize_A":[2.5]*2}.items():
            d[bridge.DENOISED+"/"+key] = values
        self.jobs["J10"] = job("J10",d)
        m,read = bridge.open_source("1","J9",bin=2,denoised="J10",limit=1)
        self.assertEqual(m["sources"]["denoised"],"J10:exposures")
        np.testing.assert_array_equal(read(0),stack[1])
        d[bridge.DENOISED+"/psize_A"][1] = 2.9
        with self.assertRaisesRegex(ValueError,"fields of view"):
            read(0)

    @MRC
    def test_atomic_failure_and_nonmounted_download(self):
        self.cs.download_file = Mock(side_effect=lambda src, dest: self.make_mrc(
            dest,np.ones((2,42,54))))
        out = self.root/"missing"
        with self.assertRaisesRegex(ValueError, "constant"):
            bridge.export_subset("P1","J9",out)
        self.assertFalse(out.exists())
        self.cs.download_file.assert_called_once()

    def test_mask_projection_and_shifted_centres(self):
        labels = np.ones((42,54), dtype=np.uint8)
        labels[12,12] = 0
        np.save(self.root/"labels.npy", labels)
        d = dataset()
        for key,val in {"label_names":"background,gold_carbon", "num_labels":2,"path":"labels.npy",
                        "shape":[42,54],"psize_A":1.25, "idx":0,"is_annotated":True}.items():
            d["annotation_blob/"+key]=[val]*2
        for key,val in {"num_labels":2,"label_is_junk":[0,1],"soft_pad_width_A":0.,
                        "dilation_radius_A":0.}.items():
            d["junk_mask_params/"+key]=[val]*2
        self.jobs["J2"] = job("J2",d)
        refs = {"uid":np.array([70,71]),"location/micrograph_uid":np.array([U[0],99],dtype=np.uint64),
                "location/micrograph_path":["J2/stack.mrcs"]*2,"location/micrograph_shape":[[42,54]]*2,
                "location/micrograph_psize_A":[1.25]*2,"location/center_x_frac":[.5,.3],
                "location/center_y_frac":[.5,.4],"alignments3D/psize_A":[2.5]*2,
                "alignments3D/shift":[[1.,-3.]]*2}
        self.jobs["J12"] = job("J12",refs,"particle")
        out = self.root/"export"
        with patch.object(bridge,"load_plane",return_value=np.ones((21,27),np.float32)):
            info = bridge.export_subset("P1","J9",out,limit=1,bin=2,masks="J2",
                                        references="J12",refine_centres=True)
        first = info["images"][0]
        np.testing.assert_allclose(first["refs"],[[25/54,27/42]])
        weak = np.load(out/first["mask"])
        self.assertEqual(weak.shape,(21,27))
        self.assertEqual(weak.dtype,bool)
        self.assertTrue(weak[10,12])
        self.assertFalse(weak[0].any() or weak[5:7,5:7].any())

    def test_group_and_exposure_identity_checks(self):
        self.jobs["J9"].outputs["another"] = self.jobs["J9"].outputs["exposures"]
        with patch("sys.stdin.isatty",return_value=True), patch("builtins.input",side_effect=AssertionError), \
                self.assertRaisesRegex(ValueError,"J9:another"):
            bridge.open_source("P1","J9")
        self.raw["uid"][1] = self.raw["uid"][0]
        with self.assertRaisesRegex(ValueError,"duplicate"):
            bridge.open_source("P1","J9:exposures")

    def test_default_dry_run_and_offline(self):
        self.connect.reset_mock()
        args = ["publish","P1","W5",str(self.root),str(self.picks)]
        self.assertIsNone(bridge.main(args+["--offline"]))
        self.connect.assert_not_called()
        self.assertIsNone(bridge.main(args))
        self.cs.find_workspace.assert_called_once_with("W5")
        self.cs.create_external_job.assert_not_called()
        with patch("sys.stderr",io.StringIO()), self.assertRaises(SystemExit):
            bridge.main(args+["--pub"])
        self.cs.create_external_job.assert_not_called()

    def test_explicit_external_location_readback(self):
        result = bridge.publish_picks("P1","W5",self.manifest_path,self.picks,publish=True)
        self.assertEqual(result,"J99")
        self.output.connect.assert_called_once_with(target_input="micrographs",source_job_uid="J9",
                                                   source_output="exposures")
        self.output.add_output.assert_called_once_with(type="particle",name="particles",slots=["location"])
        d = self.output.save_output.call_args.args[1]
        np.testing.assert_array_equal(d["location/micrograph_uid"],np.array(U[::-1],dtype=np.uint64))
        np.testing.assert_array_equal(d["location/micrograph_shape"],[[42,54]]*2)
        np.testing.assert_array_equal(d["location/micrograph_path"],["J2/stack.mrcs"]*2)
        np.testing.assert_array_equal(d["location/micrograph_idx"],[0,1])
        np.testing.assert_array_equal(d["location/micrograph_psize_A"],[1.25]*2)
        np.testing.assert_array_equal(d["location/center_x_frac"],[.125,.375])
        np.testing.assert_array_equal(d["location/center_y_frac"],[.25,.5])
        np.testing.assert_array_equal(d["location/diameter_A"],[280,280])
        np.testing.assert_array_equal(d["location/exp_group_id"],[9,14])

    def training_outputs(self, *, filament=False, corrupt=False):
        saved = {}
        def alloc(group, n):
            data = allocate("particles",n)
            if group=="training_picks":
                data["uid"] += 100
            elif filament:
                data = scored_output(group,n)
            if filament:
                from filament_native import CTF_SCHEMA, FILAMENT_SCHEMA
                for name,(dtype,shape) in {**CTF_SCHEMA, **FILAMENT_SCHEMA}.items():
                    data[name] = np.empty((n,*shape),dtype)
                for name in ("location/min_dist_A","pick_stats/angle_rad","pick_stats/template_idx"):
                    if group=="particles" or name.startswith("location/"):
                        data[name] = np.zeros(n,np.float32)
            return data
        def reload(group,slots):
            data = {k:v[::-1].copy() for k,v in saved[group].items()
                    if k=="uid" or k.split("/")[0] in slots}
            if corrupt and group=="training_picks":
                data["location/center_x_frac"][0] += .125
            return data
        self.jobs["J99"] = Obj(load_output=reload)
        self.output.alloc_output.side_effect = alloc
        self.output.save_output.side_effect = saved.__setitem__
        return saved

    def test_live_training_picks_preserve_original_source_and_coordinates(self):
        saved = self.training_outputs()
        raw = dataset()
        raw["uid"] -= 200
        raw["micrograph_blob/shape"][:] = [81,105]
        self.jobs["J8"] = job("J8",raw)
        sample,_ = bridge.open_source("P1","J8",bin=4)
        sample["images"].reverse()
        labels = dict(manifest=sample,rows=[0,0,1],xy=[[.1,.25],[.2,.5],[.9,.75]])
        with bridge.live_run("P1","W5",self.manifest,training=labels) as active:
            active.progress(2,2,2,1.)
            active.finish(self.picks)
        self.output.add_output.assert_any_call(type="particle",name="training_picks",slots=["location"])
        self.output.connect.assert_any_call(target_input="training_micrographs",source_job_uid="J8",
                                            source_output="exposures")
        result = saved["training_picks"]
        np.testing.assert_array_equal(result["location/micrograph_uid"],raw["uid"][[1,1,0]])
        np.testing.assert_array_equal(result["location/center_x_frac"],np.float32([.1,.2,.9]))
        np.testing.assert_array_equal(result["location/center_y_frac"],[.25,.5,.75])
        np.testing.assert_array_equal(result["location/micrograph_shape"],[[81,105]]*3)
        np.testing.assert_array_equal(result["location/micrograph_idx"],[0,0,1])
        np.testing.assert_array_equal(result["location/exp_group_id"],[9,9,14])
        np.testing.assert_array_equal(result["location/diameter_A"],[280]*3)
        np.testing.assert_array_equal(saved["particles"]["location/micrograph_uid"],np.uint64(U[::-1]))
        self.assertNotIn("pick_stats/ncc_score",result)

    def test_republish_verifies_training_picks_even_outside_production_subset(self):
        sample = dict(self.manifest,images=self.manifest["images"][:1])
        path = self.root/"subset.json"
        path.write_text(json.dumps(sample))
        self.picks.write_text(json.dumps(dict(picks=[self.marks[1]])))
        labels = dict(manifest=self.manifest,rows=[1],xy=[[.1,.2]])
        saved = self.training_outputs(corrupt=True)
        with self.assertRaisesRegex(RuntimeError,"training_picks.*center_x_frac"):
            bridge.publish_picks("P1","W5",path,self.picks,publish=True,training=labels)
        self.output.connect.assert_called_once()
        np.testing.assert_array_equal(saved["training_picks"]["location/micrograph_uid"],np.uint64(U[1:]))

    def test_training_validation_precedes_creation_and_rechecks_source_before_saving(self):
        sample = dict(self.manifest,review=dict(training=1))
        labels = dict(manifest=sample,rows=[0],xy=[[.1,.2]])
        for invalid in (dict(manifest=dict(sample,project="P2")),dict(rows=[1]),dict(rows=[-1]),
                        dict(rows=[True]),dict(xy=[[np.nan,.2]]),dict(xy=[[1.,.2]]),
                        dict(rows=[0,0],xy=[[.1,.2],[.1,.2]])):
            with self.assertRaises(ValueError),bridge.live_run("P1","W5",self.manifest,
                                                               training={**labels,**invalid}):
                pass
        self.cs.create_external_job.assert_not_called()
        sample["job"] = "J8"
        original = dataset()
        self.jobs["J8"] = job("J8",original)
        with self.assertRaisesRegex(ValueError,"changed"),bridge.live_run("P1","W5",self.manifest,
                                                                         training=labels) as active:
            active.progress(2,2,2,1.)
            original["micrograph_blob/idx"][0] = 9
            active.finish(self.picks)
        self.output.save_output.assert_not_called()

    def test_filament_training_output_preserves_order_ctf_and_native_track_fields(self):
        from filament_native import encode, CTF_SCHEMA, FILAMENT_SCHEMA
        for key,(dtype,shape) in CTF_SCHEMA.items():
            self.raw.setdefault(key,np.zeros((2,*shape),dtype))
        self.raw["ctf/type"] = np.array(["simple","simple"])
        self.raw["ctf/df1_A"][:] = [9500,10300]
        self.raw["mscope_params/accel_kv"] = np.array([300,300])
        self.jobs["J9"] = job("J9",self.raw)
        saved = self.training_outputs(filament=True)
        def event(i,points):
            item = self.manifest["images"][i]
            tracks = [dict(id="track",score=.76,points=points)] if points else []
            return encode(item,tracks,np.zeros(item["shape"],np.float32),factor=2,diameter=10,spacing=5)
        training = event(0,[[5,8],[7,8],[9,8]])
        path = self.root/"tracks.jsonl"
        path.write_text("".join(json.dumps(e)+"\n" for e in [event(0,[]),event(1,[[3,4],[5,4]])]))
        with patch.object(bridge,"save_exposures"),patch.object(bridge,"verify_exposures"):
            bridge.publish_picks("P1","W5",self.root,path,publish=True,diameter=10,
                                 training=dict(manifest=self.manifest,events=[training]))
        self.output.add_output.assert_any_call(type="particle",name="training_picks",
                                               slots=["location","filament","ctf"])
        result = saved["training_picks"]
        self.assertFalse(any(k.startswith("pick_stats/") for k in result))
        for key,(dtype,_) in FILAMENT_SCHEMA.items():
            np.testing.assert_array_equal(result[key],np.asarray(training["filament"][key],dtype))
        np.testing.assert_array_equal(result["ctf/df1_A"],[9500]*3)
        np.testing.assert_array_equal(saved["particles"]["ctf/df1_A"],[10300]*2)

    def test_inspect_only_exact_outputs_and_leave_waiting(self):
        inputs = {k: Obj(connections=[Obj(job_uid="J10",output=k)]) for k in ("particles","micrographs")}
        native = Mock(uid="J13",status="waiting",inputs=inputs)
        self.jobs["J10"] = Obj(status="completed",outputs={"particles":Obj(num_items=44),"micrographs":Obj(num_items=4)})
        self.jobs["J13"] = native
        self.cs.create_job = Mock(return_value=native)
        with self.assertRaises(ValueError):
            bridge.start_inspector("P1","W5","J10",5,44)
        self.cs.create_job.assert_not_called()
        stages = []
        self.assertEqual(bridge.start_inspector("P1","W5","J10",4,44,created=lambda *x:stages.append(x)),"J13")
        self.assertEqual(stages[-1],("J13","waiting"))
        self.assertEqual(self.cs.create_job.call_args.kwargs["params"]["n_mic_to_plot"],4)
        native.queue.assert_called_once_with()
        native.interact.assert_not_called()

    def _new_inspect(self, info, scores=(.1,.9), power=(.005,82.), status="waiting", **kwargs):
        source = Obj(num_items=2, results=[Obj(name=k) for k in ("pick_stats","ctf","filament")])
        self.jobs["J10"] = Obj(status="completed",outputs={"particles":source,"micrographs":Obj(num_items=1)})
        inputs = {k: Obj(connections=[Obj(job_uid="J10",output=k)]) for k in ("particles","micrographs")}
        native = Mock(uid="J13",status=status,inputs=inputs)
        self.jobs["J13"] = native
        self.cs.create_job = Mock(return_value=native)
        native.load_input.return_value = {"pick_stats/ncc_score":np.float32(scores),
                                          "pick_stats/power":np.float32(power)}
        native.interact.side_effect = info
        messages = []
        opts = dict(scored=True,weighted=True,yolo=True,on_warning=messages.append)
        self.assertEqual(bridge.start_inspector("P1","W5","J10",1,2,**{**opts,**kwargs}),"J13")
        return native, messages

    def test_inspect_widens_only_clipping_yolo_limits(self):
        initial = dict(ncc_range_min=-.3,ncc_score_thresh=0.,lpower_range_min=1.15,
                       lpower_thresh_min=1.15,lpower_range_max=104.69,lpower_thresh_max=104.69,
                       num_particles_total=2)
        for start,scores,power,expected in (
                (initial,(.1,.9),(.005,82.),(0.,-1.,104.69)),
                (dict(initial,lpower_range_max=95.,lpower_thresh_max=95.),(0.,1.),(0.,100.),(-.01,-1.,101.)),
                (dict(initial,ncc_range_min=.2,ncc_score_thresh=.2),(.1,.8),(4.,50.),(0.,1.15,104.69))):
            threshold = dict(zip(("ncc_score_thresh","lpower_thresh_min","lpower_thresh_max"),expected))
            native, messages = self._new_inspect([start,start,None,{**start,**threshold}],scores,power)
            self.assertEqual(len(messages),1)
            self.assertIn("of 2 picks", messages[0])
            native.load_input.assert_called_once_with("particles", slots=["pick_stats"])
            calls = native.interact.call_args_list
            self.assertEqual([c.args[0] for c in calls],["get_interactive_info"]*2+
                             ["set_thresholds","get_interactive_info"])
            self.assertEqual(calls[2].args[1],threshold)
            np.testing.assert_array_equal(native.load_input.return_value["pick_stats/power"],np.float32(power))

    def test_inspect_warns_even_when_only_browser_rounding_hides_scores(self):
        info = dict(ncc_range_min=-.3,ncc_score_thresh=0.,lpower_range_min=-.1,
                    lpower_thresh_min=-.1,lpower_range_max=99.4,lpower_thresh_max=99.4,num_particles_total=2)
        native, messages = self._new_inspect([info],power=(0.,99.25))
        self.assertIn("2 of 2", messages[0])
        native.interact.assert_called_once_with("get_interactive_info",timeout=60)
        _, messages = self._new_inspect([info],power=(0.,22.))
        self.assertIn("1 of 2", messages[0])

    def test_inspect_species_gap_limits_include_extremes_and_warn_for_clipped_handles(self):
        info = dict(ncc_range_min=-.3,ncc_score_thresh=0.,lpower_range_min=0.,
                    lpower_thresh_min=0.,lpower_range_max=200.,lpower_thresh_max=200.,num_particles_total=2)
        opts = dict(weighted=False, score_gap_power=True)
        widened = dict(info,lpower_thresh_min=-1.,lpower_thresh_max=201.)
        native, messages = self._new_inspect([info,info,None,widened], power=(0.,200.), **opts)
        self.assertEqual(native.interact.call_args_list[2].args,("set_thresholds",dict(
            ncc_score_thresh=0.,lpower_thresh_min=-1.,lpower_thresh_max=201.)))
        self.assertIn("2 of 2", messages[0])
        params = self.cs.create_job.call_args.kwargs
        self.assertIn("species gap", params["title"])
        self.assertIn("0.05", params["desc"])
        self.assertFalse(params["params"]["calibrate_pow"])
        native, messages = self._new_inspect([info], power=(99.,199.9), **opts)
        self.assertEqual(messages, [])
        native.interact.assert_called_once_with("get_interactive_info",timeout=60)
        # Rounding the browser's minimum to 105 hides only the sub-threshold pick.
        info.update(lpower_range_min=104.8, lpower_thresh_min=104.8)
        power = bridge.species_gap_power([np.nextafter(.05, 0.), .05])
        _, messages = self._new_inspect([info], power=power, **opts)
        self.assertIn("1 of 2", messages[0])

    def test_inspect_skips_covered_scores_legacy_and_completed_jobs(self):
        info = dict(ncc_range_min=-.3,ncc_score_thresh=0.,lpower_range_min=-.1,
                    lpower_thresh_min=-.1,lpower_range_max=105.,lpower_thresh_max=105.,num_particles_total=2)
        native, messages = self._new_inspect([info])
        self.assertEqual(messages,[])
        native.interact.assert_called_once_with("get_interactive_info",timeout=60)
        for args in (dict(yolo=False),dict(weighted=False),dict(overlap=True),
                     dict(filament=True),dict(status="completed")):
            native, messages = self._new_inspect([],**args)
            native.interact.assert_not_called()
            native.load_input.assert_not_called()
            self.assertEqual(messages,[])

    def test_inspect_keeps_edits_and_warns_on_missing_or_unverified_response(self):
        initial = dict(ncc_range_min=-.3,ncc_score_thresh=0.,lpower_range_min=1.,
                       lpower_thresh_min=1.,lpower_range_max=105.,lpower_thresh_max=105.,num_particles_total=2)
        edited = dict(initial,ncc_score_thresh=.5)
        for responses, writes in (([edited],0),([initial,edited],0),([{}],0),
                                  ([dict(initial,num_particles_total=1)],0),
                                  ([initial,initial,TimeoutError("secret")],1),
                                  ([initial,initial,None,initial],1)):
            native, messages = self._new_inspect(responses)
            self.assertEqual(len(messages),1)
            self.assertNotIn("secret",messages[0])
            self.assertEqual(sum(c.args[0]=="set_thresholds" for c in native.interact.call_args_list), writes)

    def test_density_counts_neighbours_in_physical_space(self):
        # Two fields have the same nearest gap, but only the first has two neighbours.
        rows = dict(zip(["location/micrograph_uid","location/center_x_frac","location/center_y_frac",
                         "location/micrograph_shape","location/micrograph_psize_A"],
                        [np.array([U[0],U[1],U[0],U[1],U[0],32],np.uint64),
                         [.5,.5,.625,.75,.5,.5],[.5,.5,.5,.5,.75,.5],
                         [[200,400]]*6,[2.,1.,2.,1.,2.,1.]]))
        values = bridge.density_power(rows,100)
        np.testing.assert_allclose(values,[50,100/3,300/7,100/3,300/7,0],rtol=1e-6)
        self.assertIn("candidate density",bridge.score_description(True,False))
        self.assertGreater(values[0],values[1])
        with self.assertRaises(ValueError):
            bridge.density_power(rows,None)

    def test_centre_only_inspect_native_strict_cutoffs(self):
        self.output.alloc_output.side_effect=scored_output
        path=self.root/'centre.jsonl'
        path.write_text(''.join(json.dumps(dict(uid=str(key),xy=[[.1,.5],[.3,.5],[.7,.5]],
                  scores=[.22,.65,.86]))+'\n' for key in U))
        with bridge.live_run('P1','W5',self.manifest,scored=True) as active:
            active.progress(2,2,6,.5)
            active.finish(path,13.5)
        output=self.output.save_output.call_args.args[1]
        power=output['pick_stats/power']
        ncc=output['pick_stats/ncc_score']
        lo,hi=np.percentile(power,[1,99])
        ok=(power>lo-(hi-lo)/2)&(power<hi+(hi-lo)/2)
        self.assertEqual(int(ok.sum()),6)
        self.assertEqual(int((ok&(ncc>.6)).sum()),4)
        self.assertLess(power[2],power[0])
        self.assertGreater(power[1],power[0])

    def test_two_scores_follow_coordinates_and_particle_uids(self):
        self.output.alloc_output.side_effect=scored_output
        rows=[dict(uid=str(U[1]),xy=[[.2,.1],[.4,.1],[.6,.1]],scores=[.31,.70,.91],overlap=[1,.5,0]),
              dict(uid=str(U[0]),xy=[],scores=[],overlap=[])]
        path=self.root/'scored.jsonl'
        path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
        with bridge.live_run('P1','W5',self.manifest,scored=True,overlap=True) as active:
            active.progress(2,2,3,1.5)
            active.finish(path,500)
        self.assertEqual(self.output.add_output.call_args.kwargs['slots'],['location','pick_stats'])
        saved=self.output.save_output.call_args.args[1]
        np.testing.assert_array_equal(saved['pick_stats/ncc_score'],np.float32([.31,.7,.91]))
        np.testing.assert_array_equal(saved['pick_stats/power'],[100.,50.5,1.])

    def test_gap_power_strict_integer_handles_match_picker_cutoffs(self):
        boundaries = np.arange(-99,100,dtype=np.float64) / 100.
        gaps = np.sort(np.r_[-1.,np.nextafter(boundaries,-np.inf),boundaries,
                             np.nextafter(boundaries,np.inf),1.])
        power = bridge.species_gap_power(gaps)
        self.assertEqual(power.dtype, np.float32)
        self.assertTrue(np.all(np.diff(power) >= 0))
        np.testing.assert_allclose(power, 100. + 100. * gaps,rtol=0,atol=2e-5)
        np.testing.assert_array_equal(power[[0,-1]],[0.,200.])
        np.testing.assert_array_equal(power < 100, gaps < 0)
        np.testing.assert_array_equal(power == 100, gaps == 0)
        np.testing.assert_array_equal(power > 100, gaps > 0)
        for tick in range(1,100):
            np.testing.assert_array_equal(power > 100 + tick, gaps >= tick / 100.)

    def test_gap_publication_and_live_run_preserve_score_order_and_precision(self):
        self.output.alloc_output.side_effect = scored_output
        gaps = [-.12, 0., float(np.nextafter(.05, 0.)), .05]
        scores = [.31,.5,.69,.72]
        rows = [dict(uid=str(U[1]),xy=[[i/5,.1] for i in range(1,5)],scores=scores,score_gaps=gaps),
                dict(uid=str(U[0]),xy=[],scores=[],score_gaps=[])]
        path = self.root/"joint.jsonl"
        path.write_text("".join(json.dumps(row)+"\n" for row in rows))
        stats = bridge.read_picks(path,self.manifest["images"],with_scores=True)[3]
        self.assertEqual(stats["score_gaps"].dtype, np.float64)
        np.testing.assert_array_equal(stats["score_gaps"], gaps)
        with patch.object(bridge, "density_power", side_effect=AssertionError("Unexpected density")):
            with bridge.live_run("P1","W5",self.manifest,scored=True,score_gap_power=True) as active:
                active.progress(2,2,4,.3)
                active.finish(path,500)
            bridge.main(["publish","P1","W5",str(self.root),str(path),"--publish"])
        self.assertEqual(self.output.save_output.call_count,2)
        for call in self.output.save_output.call_args_list:
            saved = call.args[1]
            np.testing.assert_array_equal(saved["pick_stats/ncc_score"],np.float32(scores))
            np.testing.assert_array_equal(saved["location/micrograph_uid"],np.full(4,U[1],np.uint64))
            power = saved["pick_stats/power"]
            np.testing.assert_array_equal(power[:2],[88.,100.])
            np.testing.assert_array_equal(power > 105,[False,False,False,True])
        self.assertIn("species gap",self.cs.create_external_job.call_args.kwargs["title"])
        self.assertIn("100 is a tie",self.cs.create_external_job.call_args.kwargs["desc"])
        self.assertTrue(any("strongest competing species" in call.args[0] for call in self.output.log.call_args_list))

    def test_invalid_gap_columns_and_mappings_fail_before_publication(self):
        path = self.root/"joint.jsonl"
        row = dict(uid=str(U[0]),xy=[[.3,.2],[.4,.6]],scores=[.4,.7])
        valid = dict(row,score_gaps=[.04,-.1])
        def publish(events,**kwargs):
            path.write_text("".join(json.dumps(r)+"\n" for r in events))
            bridge.publish_picks("P1","W5",self.root,path,publish=True,diameter=300,**kwargs)
        for gap in ([.1], [.1,True], ["0",.2], [.1,None], [[0],[-.4]], [-1.1,.2], [.1,1.1],
                    [float("nan"),.3], [.3,float("inf")]):
            with self.subTest(gap=gap),self.assertRaises(ValueError):
                publish([dict(row,score_gaps=gap)])
        for change in (dict(overlap=[.1,.2]),dict(filament={}),dict(power=[1,2]),dict(yolo_scores=[.1,.2])):
            with self.assertRaises(ValueError):
                publish([dict(valid,**change)])
        with self.assertRaises(ValueError):
            publish([dict(uid=str(U[1]),xy=[],score_gaps=[]),valid])
        with self.assertRaises(ValueError):
            publish([valid,dict(uid=str(U[1]),xy=[],scores=[])])
        with self.assertRaises(ValueError):
            publish([valid],weighted=True)
        with self.assertRaises(ValueError):
            publish([valid],score_gap_power=False)
        with self.assertRaises(ValueError):
            publish([row],score_gap_power=True)
        for flags in (dict(),dict(scored=True,weighted=True),dict(scored=True,overlap=True)):
            with self.assertRaises(ValueError),bridge.live_run("P1","W5",self.manifest,score_gap_power=True,**flags):
                self.fail("Invalid run started")
        self.cs.create_external_job.assert_not_called()

    def test_live_run_never_switches_gap_and_density(self):
        path = self.root/"joint.jsonl"
        for declared in (True,False):
            extra = {} if declared else dict(score_gaps=[0.])
            path.write_text("".join(json.dumps(dict(uid=str(key),xy=[[.4,.1]],scores=[.6],**extra))+"\n"
                                    for key in U))
            with self.assertRaisesRegex(ValueError,"declared output"):
                with bridge.live_run("P1","W5",self.manifest,scored=True,score_gap_power=declared) as run:
                    run.progress(2,2,2,.2)
                    run.finish(path,300)
        self.output.save_output.assert_not_called()

    def test_score_validation_precedes_creation(self):
        path=self.root/'broken.jsonl'
        event=dict(uid=str(U[0]),xy=[[.4,.1]],scores=[.6],overlap=[.3])
        for change in (dict(scores=[]),dict(overlap=[-1]),dict(scores=[float("nan")]),dict(overlap=[2])):
            path.write_text(json.dumps({**event,**change}))
            with self.assertRaises(ValueError):
                bridge.publish_picks('P1','W5',self.root,path,publish=True)
        path.write_text(json.dumps(event)+'\n'+json.dumps(dict(uid=str(U[1]),xy=[])))
        with self.assertRaises(ValueError):
            bridge.publish_picks('P1','W5',self.root,path,publish=True)
        self.cs.create_external_job.assert_not_called()

    def test_jsonl_batch_order_and_empty_field(self):
        path = self.picks.with_suffix(".jsonl")
        def line(i, xy):
            return json.dumps(dict(uid=str(U[i]),xy=xy))+"\n"
        data = line(1,[])+line(0,[[.2,.3],[.6,.5]])
        path.write_text(data)
        idx, xy, _ = bridge.read_picks(path,self.manifest["images"])
        np.testing.assert_array_equal(idx,[0,0])
        np.testing.assert_allclose(xy,[[.2,.3],[.6,.5]])
        path.write_text(data+line(0,[[.2,.3]]))
        with self.assertRaisesRegex(ValueError,"repeated"):
            bridge.read_picks(path,self.manifest["images"])

    def test_invalid_skip_records_cannot_be_published(self):
        path = self.picks.with_suffix(".jsonl")
        blank = dict(uid=str(U[0]),xy=[],skip_reason="constant")
        for change in ({"xy":[[.2,.3]]},{"skip_reason":"missing"},{}):
            path.write_text(json.dumps(dict(blank,**change))+"\n"+json.dumps(dict(blank,uid=str(U[1])))+"\n")
            with self.subTest(change=change), self.assertRaisesRegex(ValueError,"skipped|unusable"):
                bridge.publish_picks("P1","W5",self.root,path,publish=True)
        self.cs.create_external_job.assert_not_called()

    def test_invalid_input_never_creates_job(self):
        for change in ({"uid":U[0]}, {"uid":"8"}, {"x_frac":-.001}, {"y_frac":1.},
                       {"x_frac":float("nan")}, {"x_frac":1-1e-10}, self.marks[1]):
            self.picks.write_text(json.dumps({"picks":[dict(self.marks[0],**change),self.marks[1]]}))
            with self.subTest(change=change), self.assertRaises(ValueError):
                bridge.publish_picks("P1","W5",self.root,self.picks,publish=True)
        self.cs.create_external_job.assert_not_called()

    def test_changed_source_caught_before_creation(self):
        self.raw["micrograph_blob/idx"][0] = 0
        with self.assertRaisesRegex(ValueError,"changed"):
            bridge.publish_picks("P1","W5",self.root,self.picks,publish=True)
        self.cs.create_external_job.assert_not_called()

    def test_denoised_planes_must_be_distinct_and_separate_from_raw(self):
        d = denoised_dataset()
        self.jobs["J10"] = job("J10",d)
        path,idx = bridge.DENOISED+"/path",bridge.DENOISED+"/idx"
        d[path] = [">J10/den.mrcs",str(self.root/"J10/den.mrcs")]
        bridge.open_source("P1","J9",denoised="J10",bin=2)
        # Even a one-image preview should catch a collision in its source.
        d[idx] = [1,1]
        with self.assertRaisesRegex(ValueError,"same denoised image.*0 and 1"):
            bridge.open_source("P1","J9",denoised="J10",limit=1)
        d[path][0] = ">J2/stack.mrcs"
        for indices in ([1,1], [0,1]):
            d[idx] = indices
            with self.assertRaisesRegex(ValueError,"aligned raw image"):
                bridge.open_source("P1","J10",denoised="J10")
        # A different raw file for an unselected UID still counts as raw.
        d[bridge.RAW+"/path"] = [b"J2/stack.mrcs", b"J2/other.mrcs"]
        d[path] = ["J2/other.mrcs","J10/den.mrcs"]
        d[idx] = [0,1]
        with self.assertRaisesRegex(ValueError,"aligned raw image"):
            bridge.open_source("P1","J9",denoised="J10",limit=1)
        d[bridge.RAW+"/path"] = [b"J2/stack.mrcs"]*2
        d[path] = [">J2/stack.mrcs",str(self.root/"J2/stack.mrcs")]
        d[idx] = [0,1]
        with self.assertRaisesRegex(ValueError,"aligned raw image"):
            bridge.open_source("P1","J9",denoised="J10")
        self.cs.create_external_job.assert_not_called()

    def test_changed_denoised_mapping_and_legacy_runs_blocked_before_publication(self):
        d = denoised_dataset()
        self.jobs["J10"] = job("J10",d)
        for job_id in ("J9","J10"):
            with self.subTest(job=job_id):
                m,read = bridge.open_source("P1",job_id,denoised="J10",bin=2)
                self.manifest_path.write_text(json.dumps(m))
                d[bridge.DENOISED+"/idx"][:] = [1,0]
                changed,_ = bridge.open_source("P1",job_id,denoised="J10",bin=2)
                self.assertNotEqual(changed,m)
                with self.assertRaisesRegex(ValueError,"Denoised image changed"):
                    read(0)
                with self.assertRaisesRegex(ValueError,"Denoised image changed"):
                    bridge.publish_picks("P1","W5",self.root,self.picks,publish=True)
                d[bridge.DENOISED+"/idx"][:] = [0,1]
                for row in m["images"]:
                    del row["denoised_input"]
                with self.assertRaisesRegex(ValueError,"older run"),bridge.live_run("P1","W5",m):
                    self.fail("Started an unverified denoised run")
        self.cs.create_external_job.assert_not_called()

    def test_completed_sources_required_on_launch_resume_and_delayed_publication(self):
        self.jobs["J10"] = job("J10",denoised_dataset())
        for endpoint in ("J9","J10"):
            controller = self.jobs[endpoint]
            controller.model = Obj(completed_at=datetime(2026,1,1,tzinfo=timezone.utc),completed_count=1)
            options = dict(denoised="J10" if endpoint=="J10" else None)
            manifest,_ = bridge.open_source("P1","J9",**options)
            self.manifest_path.write_text(json.dumps(manifest))
            controller.status = "running"
            for probe in (False,True):
                with self.assertRaisesRegex(ValueError,"completed"):
                    bridge.open_source("P1","J9",probe=probe,**options)
            with self.assertRaisesRegex(ValueError,"completed"):
                bridge.publish_picks("P1","W5",self.root,self.picks,publish=True)
            controller.status = None
            with self.assertRaisesRegex(ValueError,"unknown"):
                bridge.open_source("P1","J9",**options)
            controller.status = "completed"
            controller.model.completed_at += timedelta(hours=1)
            changed,_ = bridge.open_source("P1","J9",**options)
            self.assertNotEqual(changed,manifest)
            with self.assertRaisesRegex(ValueError,"changed"):
                bridge.publish_picks("P1","W5",self.root,self.picks,publish=True)
        self.cs.create_external_job.assert_not_called()
        with self.assertRaisesRegex(ValueError,"changed"),bridge.live_run("P1","W5",changed) as run:
            run.progress(2,2,2,1.)
            controller.model.completed_count += 1
            run.finish(self.picks)
        self.output.save_output.assert_not_called()

    def test_monitored_external_run_and_single_log_event(self):
        events = []
        def log(text, **kwargs):
            if kwargs:
                events.append((text,kwargs))
                return "event_1" if "name" in kwargs else None
        self.output.log.side_effect = log
        path = self.root/"stream.jsonl"
        path.write_text(json.dumps(dict(uid=str(U[0]),xy=[[.5,.25]]))+"\n"+
                        json.dumps(dict(uid=str(U[1]),xy=[]))+"\n")
        self.jobs["J10"] = job("J10",denoised_dataset())
        manifest,_ = bridge.open_source("P1","J9",denoised="J10",bin=2)
        with bridge.live_run("P1","W5",manifest) as run:
            self.assertEqual(run.uid,"J99")
            self.output.run.assert_called_once()
            self.assertEqual(self.output.connect.call_count,2)
            run.progress(0,2,0,0.)
            run.last_log -= 3
            run.progress(1,2,1,3.)
            with self.assertRaisesRegex(ValueError,"monotonic"):
                run.progress(0,2,0,4.)
            run.progress(2,2,1,6.)
            self.output.save_output.assert_not_called()
            self.assertEqual(run.finish(path,225),"J99")
            with self.assertRaisesRegex(RuntimeError,"Already saved"):
                run.finish(path,225)
        self.assertEqual([k for _,k in events],
                         [{"name":"picker_progress"},{"id":"event_1"},{"id":"event_1"}])
        self.assertIn("100.0%",events[-1][0])
        self.output.save_output.assert_called_once()

    def test_pause_kill_or_missing_finish_never_saves(self):
        with self.assertRaisesRegex(InterruptedError,"paused"):
            with bridge.live_run("P1","W5",self.manifest) as run:
                run.progress(1,2,1,5.)
                raise InterruptedError("paused")
        with self.assertRaisesRegex(RuntimeError,"Incomplete picker run"):
            with bridge.live_run("P1","W5",self.manifest):
                pass
        self.jobs["J9"].model = Obj(status="killed")
        with self.assertRaisesRegex(InterruptedError,"killed"):
            with bridge.live_run("P1","W5",self.manifest) as run:
                run.progress(1,2,1,5.)
        self.output.save_output.assert_not_called()

    def test_monitored_empty_particle_and_gap_results_have_typed_readback(self):
        self.output.alloc_output.side_effect = scored_output
        path = self.root/"empty.jsonl"
        for gaps in (False,True):
            events = [dict(uid=str(key),xy=[],scores=[]) for key in U]
            if gaps:
                for event in events:
                    event.update(score_gaps=[])
            path.write_text("".join(json.dumps(e)+"\n" for e in events))
            with bridge.live_run("P1","W5",self.manifest,scored=True,score_gap_power=gaps) as run:
                run.progress(2,2,0,1.)
                run.finish(path,200)
            self.assertEqual(run.saved[0].shape,(0,))
            self.assertEqual(run.saved[1]["location/micrograph_shape"].shape,(0,2))
            self.assertEqual(run.saved[1]["pick_stats/power"].shape,(0,))
            with self.assertRaisesRegex(ValueError,"No picks supplied"):
                bridge.publish_picks("P1","W5",self.root,path,publish=True)
        self.assertEqual(self.cs.create_external_job.call_count,2)
        for event,error in ((dict(uid=str(U[0]),xy=[],scores=[]),"Incomplete JSONL"),
                            (dict(uid=str(U[0]),xy=[],scores=[.7]),"Invalid scores")):
            path.write_text(json.dumps(event)+"\n")
            with self.assertRaisesRegex(ValueError,error):
                bridge.read_picks(path,self.manifest["images"],complete=True,with_scores=True)

    def test_empty_monitored_filament_output_still_exports_training_picks(self):
        from filament_native import encode, CTF_SCHEMA
        for key,(dtype,shape) in CTF_SCHEMA.items():
            self.raw.setdefault(key,np.zeros((2,*shape),dtype))
        self.raw["ctf/type"] = np.array(["simple","simple"])
        self.raw["mscope_params/accel_kv"] = np.array([300,300])
        self.jobs["J9"] = job("J9",self.raw)
        saved = self.training_outputs(filament=True)
        def event(item,tracks):
            return encode(item,tracks,np.zeros(item["shape"],np.float32),factor=2,diameter=10,spacing=5)
        path = self.root/"empty-filaments.jsonl"
        items = self.manifest["images"]
        path.write_text("".join(json.dumps(event(item,[]))+"\n" for item in items))
        traces = [dict(id="track",score=.76,points=[[5,8],[7,8],[9,8]])]
        labels = dict(manifest=self.manifest,events=[event(items[0],traces)])
        with patch.object(bridge,"save_exposures"),patch.object(bridge,"verify_exposures"):
            with bridge.live_run("P1","W5",self.manifest,scored=True,filament=True,training=labels) as run:
                run.progress(2,2,0,1.)
                run.finish(path,10)
        self.assertEqual(saved["particles"]["uid"].shape,(0,))
        self.assertEqual(saved["particles"]["filament/start_frac"].shape,(0,2))
        self.assertEqual(saved["particles"]["ctf/shift_A"].shape,(0,2))
        self.assertEqual(saved["training_picks"]["uid"].shape,(3,))

    def test_incomplete_stream_or_source_drift_aborts(self):
        path = self.root/"stream.jsonl"
        path.write_text(json.dumps(dict(uid=str(U[1]),xy=[[.2,.4]]))+"\n")
        with self.assertRaisesRegex(ValueError,"Incomplete JSONL"):
            with bridge.live_run("P1","W5",self.manifest) as run:
                run.progress(2,2,1,1.)
                run.finish(path)
        with self.assertRaisesRegex(ValueError,"changed"):
            with bridge.live_run("P1","W5",self.manifest) as run:
                run.progress(2,2,2,1.)
                self.raw["micrograph_blob/idx"][0] = 0
                run.finish(self.picks)
        self.output.save_output.assert_not_called()


if __name__ == "__main__":
    unittest.main()
