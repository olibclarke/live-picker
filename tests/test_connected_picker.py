# SPDX-License-Identifier: AGPL-3.0-only
"""Connected workflow using an in-memory CryoSPARC controller and no user configuration."""
from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import cs_bridge as cs
from sample_hub import Hub
from teach_session import TeachingRoom
from test_cs_bridge import allocate, dataset, job


class Data(dict):
    def fields(self):
        return list(self)

    def take(self, indices):
        return Data({k: np.asarray(v)[indices] for k,v in self.items()})

    def filter_fields(self, names, copy):
        return Data({k:self[k].copy() for k in names})


class ConnectedTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        previous = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,previous)
        torch.set_num_threads(2)
        self.hub = Hub(self.root,connected=True,batch_size=1)
        self.addCleanup(self.hub.jobs.shutdown)
        self.hub.web_url = "https://picker.example.org"
        self.room = TeachingRoom(hub=self.hub)
        dataset0 = dataset()
        dataset0["micrograph_blob/shape"] = np.tile([160,192],(2,1))
        dataset0["mscope_params/accel_kv"] = np.array([300,300])
        self.raw = Data(dataset0)
        self.paired = Data(self.raw)
        self.paired.update({cs.DENOISED+"/"+k:v for k,v in dict(
            path=["J3/den.mrcs"]*2,idx=[0,1],shape=[[80,96]]*2,psize_A=[2.5]*2).items()})
        self.jobs = {}
        for name,ds in [('J2',self.raw),('J3',self.paired)]:
            j = job(name,ds)
            j.status = "completed"
            j.model = SimpleNamespace(workspace_uids=["W4"],status="completed")
            j.load_output = lambda name,slots,d=ds:d
            self.jobs[name] = j
        self.project = Mock(find_job=self.jobs.__getitem__)
        for stub in (patch.object(cs,"connect",return_value=self.project),
                     patch("teach_unet.START",2),patch("teach_unet.UPDATE",2)):
            stub.start()
            self.addCleanup(stub.stop)
        def read(project,info,native,factor,override,denoised=False):
            rng = np.random.default_rng(info["idx"]+20*int(denoised))
            return rng.standard_normal(native["shape"],dtype=np.float32)
        planes = patch.object(cs,"load_plane",side_effect=read)
        self.planes = planes.start()
        self.addCleanup(planes.stop)
        self.options = dict(name="new",project="P1",job="J3",fields=2,training=1,
                            diameter_A=80,auto_denoised=True)

    def wait(self):
        self.hub.jobs.submit(lambda:None).result(timeout=15)
        state = self.hub.status()
        self.assertIsNone(state["error"])
        return state["runs"][0]

    def test_probe_has_no_image_or_job_io(self):
        for name,auto,den in [('J2',True,None),('J3',True,'J3:exposures'),('J3',False,None)]:
            result = self.hub.handle(dict(self.options,action="probe",job=name,auto_denoised=auto))
            self.assertEqual(result["denoised"],den)
            self.assertEqual(result["job"],name+":exposures")
            self.assertTrue(result["can_inspect"])
            self.assertEqual(result["workspace"],"W4")
            self.assertTrue(result["job_url"].endswith("#job(P1-"+name+")"))
            self.assertEqual(result["count"],2)
        self.jobs["J2"].outputs["exposures"].results.pop()
        result = self.hub.handle(dict(self.options,action="probe",job="J2",diameter_A=30))
        self.assertFalse(result["can_inspect"])
        self.assertFalse(result["review_available"])
        self.assertTrue(result["warnings"])
        self.paired[cs.DENOISED+"/psize_A"][1] = 4.
        with self.assertRaisesRegex(ValueError,"fields of view"):
            self.hub.handle(dict(self.options,action="probe"))
        self.jobs["J3"].status = "running"
        with self.assertRaisesRegex(ValueError,"completed"):
            self.hub.handle(dict(self.options,action="probe"))
        self.planes.assert_not_called()
        self.project.create_external_job.assert_not_called()
        self.assertEqual(self.hub.names(),[])

    def test_load_status_uses_requested_source_even_with_an_active_sample(self):
        self.hub.install(dict(self.options,name='previous',job='J2'))
        for action,expected,previous in (
            (dict(self.options,action='prepare',job='j3:exposures'),
             'Preparing review images for P1 / J3:exposures · Sample new','previous'),
            (dict(action='open',name='previous'),
             'Opening P1 / J2:exposures · Sample previous','new')):
            # Keep the asynchronous task queued while checking status from two clients.
            release = Event()
            self.hub.jobs.submit(release.wait,10)
            try:
                reply = self.hub.handle(action)
                self.assertEqual(reply['sample']['name'],previous)
                self.assertEqual(reply['busy'],expected)
                self.assertEqual(self.hub.status()['busy'],expected)
                initial = dict(loaded=0 if action['action']=='prepare' else None,previews=0,total=None)
                self.assertEqual(reply['loading'],initial)
            finally:
                release.set()
            self.hub.jobs.submit(lambda:None).result(timeout=10)
            status = self.hub.status()
            self.assertIsNone(status['error'])
            self.assertIsNone(status['busy'])
            self.assertIsNone(status['loading'])
            self.assertEqual(reply['loading'],initial)
            self.assertEqual(status['sample']['name'],action['name'])

    def test_progress_counts_images_only_after_all_planes_and_then_previews(self):
        import sample_model
        snapshots = []
        def observe(fn):
            def record(*args,**kwargs):
                snapshots.append(self.hub.status()['loading'])
                return fn(*args,**kwargs)
            return record
        self.planes.side_effect = observe(self.planes.side_effect)
        with patch.object(sample_model,'binned_input',observe(sample_model.binned_input)):
            self.hub.handle(dict(self.options,action='prepare'))
            self.hub.jobs.submit(lambda:None).result(timeout=10)
            self.assertIsNone(self.hub.error)
            self.hub.handle(dict(action='open',name='new'))
            self.hub.jobs.submit(lambda:None).result(timeout=10)
            self.assertIsNone(self.hub.error)
        self.assertEqual(snapshots,[dict(loaded=n,previews=p,total=2) for n,p in (
            (0,0),(0,0),(1,0),(1,0),  # original and denoised, twice
            (2,0),(2,1),              # new previews
            (None,0),(None,1))])      # cached sample, no source reads
        self.assertIsNone(self.hub.status()['loading'])

    def test_yolo_opens_without_rendering_legacy_review_jpegs(self):
        from sample_model import local_plane
        from real_picker import display

        self.hub.install(self.options)
        sample = self.hub.sample
        query = dict(sample=['new'],field=['1'])
        before = self.room.read('/api/teach/image',query)
        self.assertEqual(before[1],'image/png')
        folder = sample.real/'display'
        self.assertFalse(list(folder.glob('*.jpg')))

        raw = local_plane(sample.data,sample.rows[1],'raw')
        display(raw,self.root,1)
        self.assertEqual(sample.review_jpeg(1,'low'),(self.root/'1-low.jpg').read_bytes())
        self.assertFalse((folder/'1-denoised.jpg').exists())
        with patch('sample_model.local_plane',side_effect=AssertionError('Expected cached JPEG')):
            self.assertEqual(sample.review_jpeg(1,'raw'),(self.root/'1-raw.jpg').read_bytes())
        self.assertTrue(sample.review_jpeg(1,'denoised').startswith(b'\xff\xd8'))
        self.assertFalse(list(folder.glob('0-*.jpg')))
        self.hub.open('new')
        self.assertEqual(sample.identity,self.hub.sample.identity)
        self.assertEqual(self.room.read('/api/teach/image',query),before)
        self.assertFalse(list(folder.glob('0-*.jpg')))

    def test_review_jpeg_rejects_missing_fields_and_planes(self):
        self.hub.install(dict(self.options,job='J2'))
        for field,kind in [(-1,'low'),(2,'raw'),(1,'denoised'),(0,'other')]:
            with self.subTest(field=field,kind=kind), self.assertRaises(ValueError):
                self.hub.sample.review_jpeg(field,kind)

    def test_failure_clears_partial_progress_and_preserves_active_sample(self):
        self.hub.install(dict(self.options,name='previous'))
        self.planes.side_effect = [np.ones((160,192),np.float32),OSError('Image unavailable')]
        self.hub.handle(dict(self.options,action='prepare',job='J2'))
        self.hub.jobs.submit(lambda:None).result(timeout=10)
        state = self.hub.status()
        self.assertIn('Image unavailable',state['error'])
        self.assertIsNone(state['loading'])
        self.assertIsNone(state['busy'])
        self.assertEqual(state['sample']['name'],'previous')
        self.assertEqual(state['samples'],['previous'])

    def test_short_sample_reports_source_output_and_count(self):
        error = r"P1/J3:exposures contains 2 images. After skipping 1, 1 remains. You requested 2"
        with self.assertRaisesRegex(ValueError,error):
            self.hub.handle(dict(self.options,action='probe',offset=1,training=2))
        self.planes.assert_not_called()

    def test_curated_output_selection_preserves_group_and_denoising(self):
        # A Curate Exposures job can advertise the same slots in several outputs.
        j = self.jobs['J3']
        groups = {'exposures_accepted':self.paired, 'exposures_rejected':self.paired.take([1]),
                  'exposures_manual_rejected':self.paired.take([])}
        j.outputs = {key:job('J3',d).outputs['exposures'] for key,d in groups.items()}
        j.outputs['other'] = SimpleNamespace(type='exposure',num_items=9,slots=[],results=[])
        j.load_output = Mock(side_effect=lambda name,slots:groups[name])
        req = dict(self.options,action='probe')
        expected = [dict(endpoint='J3:exposures_accepted',count=2),
                    dict(endpoint='J3:exposures_rejected',count=1)]
        for extra in ({},dict(mode='filament',spacing_A=20)):
            choice = self.hub.handle(dict(req,**extra))['output_choice']
            self.assertEqual(choice,dict(job='J3',field='job',choices=expected))
        j.load_output.assert_not_called()
        with self.assertRaisesRegex(ValueError,'exposures_accepted'):
            self.hub.handle(dict(req,job='J3:other'))
        probe = self.hub.handle(dict(req,job='J2',denoised='J3'))
        self.assertEqual(probe['output_choice'],dict(job='J3',field='denoised',choices=expected))
        selected = dict(self.options,job='J3:exposures_rejected')
        with self.assertRaisesRegex(ValueError,r"P1/J3:exposures_rejected contains 1 image\. You requested 2"):
            self.hub.handle(dict(selected,action='probe',training=2))
        resolved = self.hub.handle(dict(selected,action='probe'))
        self.assertEqual((resolved['job'],resolved['denoised'],resolved['count']),
                         (selected['job'],selected['job'],1))
        self.planes.assert_not_called()
        self.hub.install(selected)
        manifest = self.hub.sample.manifest
        self.assertEqual(manifest['group'],'exposures_rejected')
        self.assertEqual(manifest['sources']['denoised'],selected['job'])
        self.assertEqual([r['uid'] for r in manifest['images']],[str(self.paired['uid'][1])])
        self.project.create_external_job.assert_not_called()

    def test_choose_only_populated_compatible_groups(self):
        j = self.jobs['J2']
        single = j.outputs['exposures']
        j.outputs['empty'] = SimpleNamespace(**{**vars(single),'num_items':0})
        j.outputs['unrelated'] = SimpleNamespace(type='particle',num_items=2,slots=[],results=single.results)
        probe = dict(self.options,job='J2',action='probe')
        self.assertEqual(self.hub.handle(probe)['job'],'J2:exposures')
        del j.outputs['exposures']
        with self.assertRaisesRegex(ValueError,'J2.*micrograph_blob'):
            self.hub.handle(probe)
        self.planes.assert_not_called()

    def preview(self,kind):
        self.hub.install(self.options)
        session = self.room.get("new")
        def edit(op,**kv):
            session.edit(dict(sample="new",version=session.version,field=0,op=op,**kv))
        edit("diameter",diameter_A=45.)
        edit("add",kind="positive",x=75.,y=42.)
        edit("add",kind="negative",x=114.,y=48.)
        result = session.score(dict(sample="new",version=session.version,engine="B",input=kind,field=1))
        model = self.hub.status()["sample"]["unet"]
        self.assertEqual(model["model_id"],result["info"]["model_id"])
        self.assertEqual(model["diameter"],45.)
        self.assertTrue(result["picks"])
        request = dict(action="launch",name="run",sample="new",encoder="unet",input=kind,
                       threshold=.0,model_id=model["model_id"],version=session.version)
        return request,result["picks"]

    def test_run_the_reviewed_unet_on_larger_independent_source(self):
        request,_ = self.preview("denoised")
        other = self.paired.take([0,1,0,1,0])
        other["uid"] = np.arange(5,dtype=np.uint64)+np.uint64(2**63+123)
        for slot in (cs.RAW,cs.DENOISED):
            other[slot+"/path"] = np.array([f"J8/{slot}.mrcs"]*5)
            other[slot+"/idx"] = np.arange(5)
        self.jobs["J8"] = job("J8",other)
        self.jobs["J8"].status = "completed"
        req = dict(request,job="J8:exposures",denoised="J8")
        probe = dict(req,action="probe_run")
        self.planes.reset_mock()
        self.assertEqual(self.hub.handle(probe)["count"],5)
        self.assertEqual(self.hub.handle(dict(probe,limit=3))["count"],3)
        self.assertEqual(self.hub.handle(probe)["denoised"],"J8:exposures")
        with self.assertRaisesRegex(ValueError,"missing requested exposure"):
            self.hub.handle(dict(probe,denoised="J3"))
        other[cs.RAW+"/psize_A"] *= 2
        other[cs.DENOISED+"/psize_A"] *= 2
        with self.assertRaisesRegex(ValueError,"sampling"):
            self.hub.handle(probe)
        other[cs.RAW+"/psize_A"] /= 2
        other[cs.DENOISED+"/psize_A"] /= 2
        self.planes.assert_not_called()
        self.hub.handle(req)
        run = self.wait()
        self.assertEqual((run["done"],run["total"],run["model_id"]),(5,5,request["model_id"]))
        records = (self.root/"new/runs/run/picks.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(r)["uid"] for r in records],list(map(str,other["uid"])))
        self.assertEqual(self.planes.call_count,5)
        self.project.create_external_job.assert_not_called()

    def test_private_uses_the_exact_score_input_and_rejects_stale_launch(self):
        request,peaks = self.preview("raw")
        for changes in (dict(version=0),dict(input="denoised"),dict(sample="other"),
                        dict(model_id="old"),dict(workspace="W4"),dict(denoised="J3")):
            with self.assertRaises(ValueError):
                self.hub.handle(dict(request,**changes))
        self.hub.handle(request)
        r = self.wait()
        self.assertIsNone(r["denoised"])
        self.assertIsNone(r["published"])
        self.assertEqual(r["diameter"],45.)
        self.project.create_external_job.assert_not_called()
        folder = self.root/"new/runs/run"
        prediction = json.loads((folder/"picks.jsonl").read_text().splitlines()[1])
        self.assertEqual(prediction["scores"],[p["score"] for p in peaks])
        self.assertEqual(prediction["xy"],[[(p["x"]-.5)/192,(p["y"]-.5)/160] for p in peaks])
        self.room.get("new").edit(dict(sample="new",op="undo",version=request["version"]))
        self.assertIsNone(self.hub.status()["sample"]["unet"])
        with self.assertRaises(ValueError):
            self.hub.handle(dict(request,name="second"))

    def output(self):
        result = Mock(uid="J100",status="completed",outputs={})
        result.model.status = "completed"
        self.jobs[result.uid] = result
        self.project.create_external_job.return_value = result
        result.run.return_value = nullcontext()
        def alloc(name,n):
            if name=="training_picks":
                rows = allocate("particles",n)
                rows["uid"] += np.uint64(2**63)
                return rows
            rows = allocate(name,n)
            for k in ["ncc_score","power"]:
                rows["pick_stats/"+k] = np.empty(n,np.float32)
            return rows
        self.saved = {}
        def save(name,rows):
            # Simulate native passthrough. Verification still reloads by UID.
            self.saved[name] = self.paired if name=="micrographs" else rows
            slots = {k.split("/")[0] for k in self.saved[name] if "/" in k}
            result.outputs[name] = SimpleNamespace(num_items=len(rows["uid"]),
                results=[SimpleNamespace(name=k) for k in slots])
        result.alloc_output.side_effect = alloc
        result.save_output.side_effect = save
        result.load_output.side_effect = lambda name,slots:self.saved[name]
        return result

    def check_training_pick(self, output, x_frac, y_frac, diameter):
        """One positive on field 0, linked to the native stack and independent of inference."""
        output.add_output.assert_any_call(type="particle",name="training_picks",slots=["location"])
        output.load_output.assert_any_call("training_picks",slots=["location"])
        rows = self.saved["training_picks"]
        self.assertEqual(len(rows["uid"]),1)
        self.assertFalse(np.intersect1d(rows["uid"],self.saved["particles"]["uid"]).size)
        self.assertTrue(all(k=="uid" or k.startswith("location/") for k in rows))
        self.assertGreater(int(self.raw["uid"][0]),2**53)
        self.assertEqual(int(rows["location/micrograph_uid"][0]),int(self.raw["uid"][0]))
        self.assertEqual(rows["location/micrograph_path"][0],"J2/stack.mrcs")
        self.assertEqual(rows["location/micrograph_idx"][0],1)
        self.assertEqual(rows["location/exp_group_id"][0],14)
        self.assertEqual(rows["location/micrograph_psize_A"][0],1.25)
        np.testing.assert_array_equal(rows["location/micrograph_shape"][0],self.raw[cs.RAW+"/shape"][0])
        self.assertEqual(rows["location/center_x_frac"][0],np.float32(x_frac))
        self.assertEqual(rows["location/center_y_frac"][0],np.float32(y_frac))
        self.assertEqual(rows["location/diameter_A"][0],diameter)

    def check_publish(self,private):
        output = self.output()
        request,peaks = self.preview("denoised")
        if private:
            self.hub.handle(request)
            self.assertFalse(self.wait()["published"])
            self.project.create_external_job.assert_not_called()
            request.update(action="publish")
        with self.assertRaises(ValueError):
            self.hub.handle(dict(request,workspace="W4"))
        self.hub.handle(dict(request,workspace="W4",confirm=True))
        result = self.wait()
        self.assertTrue(result["can_inspect"])
        self.assertEqual(result["published"],"J100")
        self.assertTrue(result["job_url"].endswith("#job(P1-J100)"))
        self.assertEqual(output.connect.call_count,1)
        self.assertIn(request["model_id"],str(output.log.call_args_list))
        data = self.saved["particles"]
        self.assertTrue(np.all(data["location/diameter_A"]==45.))
        np.testing.assert_array_equal(data["pick_stats/ncc_score"][-len(peaks):],
                                      np.float32([p["score"] for p in peaks]))
        np.testing.assert_array_equal(data["pick_stats/power"],
            cs.density_power(data,45.,data["pick_stats/ncc_score"]))
        self.check_inspect(result,private)

    def check_inspect(self, result, private):
        data = self.saved["particles"]
        self.assertEqual(result["picks"],len(data["uid"]))
        inspector = Mock(uid="J101",status="waiting")
        inspector.inputs = {k:SimpleNamespace(connections=[SimpleNamespace(job_uid="J100",output=k)])
                            for k in ("particles","micrographs")}
        low = float(data["pick_stats/power"].min())
        info = dict(ncc_range_min=-.1,ncc_score_thresh=0.,lpower_range_min=low,lpower_thresh_min=low,
                    lpower_range_max=105.,lpower_thresh_max=105.,num_particles_total=result["picks"])
        inspector.load_input.return_value = data
        inspector.interact.side_effect = ([NotImplementedError()] if private
            else [info,info,None,dict(info,lpower_thresh_min=-1.)])
        self.jobs["J101"] = inspector
        self.project.create_job.return_value = inspector
        self.hub.handle(dict(action="inspect",sample="new",name="run",confirm=True))
        review = self.wait()
        self.assertTrue(review["inspect_url"].endswith("#job(P1-J101)"))
        self.assertEqual(self.project.create_job.call_args.kwargs["connections"],
                         {key:("J100",key) for key in ("particles","micrographs")})
        inspector.queue.assert_called_once()
        if result["encoder"] != "yolo":
            inspector.interact.assert_not_called()
        elif private:
            self.assertIn("Could not verify",review["inspect_warning"])
        else:
            # The detector below gives one isolated pick per field. Inspect's
            # strict lower bound can still hide both after rounding the slider.
            self.assertIn("may hide 2 of 2 picks",review["inspect_warning"])
            inspector.interact.assert_any_call("set_thresholds",
                dict(ncc_score_thresh=0.,lpower_thresh_min=-1.,lpower_thresh_max=105.),timeout=60)

    def test_linked_run_and_inspect(self):
        self.check_publish(False)

    def test_private_run_then_publish_and_inspect(self):
        self.check_publish(True)

    def check_yolo_training(self,private):
        import teach_yolo

        class Detector(torch.nn.Module):
            def __init__(self,device):
                super().__init__()
                self.box = torch.nn.Parameter(torch.tensor([35.,60.,64.,64.,.85],device=device))

            def forward(self,images):
                return (self.box[None,:,None].expand(len(images),-1,-1),)

        self.enterContext(patch.object(teach_yolo,"availability",return_value=(True,"")))
        self.enterContext(patch.object(teach_yolo,"make_empty",side_effect=Detector))
        self.enterContext(patch.object(teach_yolo,"_train",return_value=(Detector("cpu").eval().requires_grad_(False),.1)))
        # Review bins by two, discarding a partial row and column. Native fractions
        # must still use the entire 385 x 321 detector and the pixel centre offset.
        self.raw[cs.RAW+"/shape"][:] = [321,385]
        self.paired[cs.DENOISED+"/shape"] = [[160,192]]*2
        self.hub.install(dict(self.options,diameter_A=190.))
        self.assertEqual(self.hub.sample.manifest["bin"],2)
        session = self.room.get("new")
        def label(kind,x,y,**extra):
            session.edit(dict(sample="new",version=session.version,field=0,op="add",
                              kind=kind,x=x,y=y,**extra))
        label("positive",75.125,42.25)
        label("negative",114.,48.)
        model = session.score(dict(sample="new",version=session.version,engine="C",input="denoised",field=1))
        request = dict(action="launch",name="run",sample="new",encoder="yolo",input="denoised",
                       threshold=.8,model_id=model["info"]["model_id"],version=session.version)
        output = self.output()
        if private:
            self.hub.handle(request)
            self.assertFalse(self.wait()["published"])
            self.project.create_external_job.assert_not_called()
            label("positive",32.,98.,index=0)
            self.hub.open("new")
            request = dict(action="publish",name="run",sample="new")
        self.hub.handle(dict(request,workspace="W4",confirm=True))
        result = self.wait()
        self.assertEqual(result["picks"],2)
        self.assertEqual(result["training_picks"],1)
        self.check_training_pick(output,(75.125*2-.5)/385,(42.25*2-.5)/321,190.)
        self.check_inspect(result,private)

    def test_yolo_training_picks_and_inspect(self):
        self.check_yolo_training(False)

    def test_yolo_training_picks_survive_edits_and_reopen_before_publish(self):
        self.check_yolo_training(True)

    def test_neighbour_weight_excludes_self(self):
        locations = {"location/micrograph_uid":[1,1],"location/micrograph_shape":[[100,400]]*2,
                     "location/center_x_frac":[.25,.5],"location/center_y_frac":[.5,.5],
                     "location/micrograph_psize_A":[1.,1.]}
        expected = [100*.05/1.05,100*.45/1.45]
        np.testing.assert_allclose(cs.density_power(locations,100,[.9,.1]),expected,rtol=1.e-6)


if __name__=="__main__":
    unittest.main()
