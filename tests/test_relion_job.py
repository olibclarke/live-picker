# SPDX-License-Identifier: AGPL-3.0-only
"""The native bridge registers one new job without modifying an earlier pick set."""
import json
from pathlib import Path
import shutil
import subprocess
from threading import Event
import unittest
from unittest.mock import patch

import batch_runner
import relion_bridge
import relion_export
import relion_job
from relion_star import star_table, write_star
import test_relion_bridge


class NativeJobTests(unittest.TestCase):
    def setUp(self):
        data = self.data = test_relion_bridge.RelionBridgeTests()
        data.setUp()
        self.addCleanup(data.doCleanups)
        self.folder = data.base / "run"
        self.folder.mkdir()
        self.project = data.project
        self.pipeline = self.project / "default_pipeline.star"
        self.pipeline.write_text("data_pipeline_general\n\n_rlnPipeLineJobCounter 18\n\n")
        (self.project / ".gui_projectdir").touch()
        self.manifest, read = relion_bridge.open_source(**data.source, bin=2)
        batch_runner.run(self.folder, self.manifest, read, None, diameter=168, threshold=.1,
                         paused=Event(), progress=lambda *args: None,
                         predict_plane=lambda plane, cutoff: [dict(x=54, y=56, score=.75)])
        relion_export.export(self.folder, self.manifest, self.folder / "relion")

    def publish(self):
        return relion_job.publish(self.folder, self.project, self.manifest)

    def test_detect_version_and_node(self):
        for major, expected in [(4, "MicrographsCoords"), (5, "MicrographCoordsGroup")]:
            with self.subTest(version=major), patch.object(
                    relion_job, "_run", return_value=f"RELION version: {major}.1.1-commit-1234"):
                version = relion_job._version(f"binary{major}")
                self.assertEqual(relion_job.NODE[version], expected + ".star.relion.autopick")
        with patch.object(relion_job, "_run", return_value="RELION version: 3.1.0"):
            self.assertRaises(ValueError, relion_job._version, "binary3")
        with patch("shutil.which", return_value=None):
            self.assertIn("PATH", relion_job.unavailable(self.project))
            self.assertRaises(ValueError, self.publish)

    @patch.object(relion_job, "_run")
    def test_source_and_command_validation_before_registration(self, command):
        original = self.data.job
        for name in ("../input.star", "/tmp/input.star", "bad;file.star", "x\n.star", "in one.star"):
            self.manifest["job"] = name
            self.assertRaises(ValueError, self.publish)
        self.manifest["job"] = original
        self.data.star.write_text(self.data.star.read_text() + "# source updated\n")
        with self.assertRaisesRegex(ValueError, "STAR changed"):
            self.publish()
        command.assert_not_called()
        self.assertFalse((self.project / "External").exists())

    @patch.object(relion_job, "_run")
    def test_redirected_image_directory_is_rejected_before_publication(self, command):
        old = self.project / "MotionCorr/job002"
        moved = old.rename(old.parent / "job003")
        old.symlink_to(moved.name, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "alias changed"):
            self.publish()
        command.assert_not_called()
        self.assertFalse((self.project / "External").exists())

    @patch.object(relion_job, "_tools")
    def test_publication_requires_original_file_revisions(self, tools):
        item = self.manifest["images"][1]
        saved = item.pop("image_revision")
        with self.assertRaisesRegex(ValueError, "older RELION run.*Start a new run"):
            self.publish()
        item["image_revision"] = saved
        image = self.project / self.data.files[1]
        image.write_bytes((self.project / self.data.files[2]).read_bytes())
        with self.assertRaisesRegex(ValueError, "mic 1.mrc changed"):
            self.publish()
        tools.assert_not_called()
        self.assertFalse((self.project / "External").exists())

    @patch.object(relion_job, "_tools", return_value=("relion_pipeliner", 4))
    @patch.object(relion_job, "_run")
    def test_preexisting_job_or_corrupt_copy_never_scheduled(self, command, tools):
        private = self.folder / "relion/picks/00000003.star"
        original = private.read_bytes()
        private.write_text("truncated\n")
        self.assertRaisesRegex(ValueError, "changed", self.publish)
        private.write_bytes(original)
        target = self.project / "External/job018"
        target.mkdir(parents=True)
        (target / "autopick.star").write_text("prior picks")
        self.assertRaisesRegex(ValueError, "already exists", self.publish)
        self.assertEqual((target / "autopick.star").read_text(), "prior picks")
        command.assert_not_called()

    @patch.object(relion_job, "_tools", return_value=("relion_pipeliner", 4))
    def test_concurrent_external_job_never_launched(self, tools):
        def schedule(binary, project, *args):
            self.assertEqual(args[0], "--addJob")
            rival = project / "External/job018"
            rival.mkdir(parents=True)
            write_star(self.pipeline, [
                ("pipeline_processes", ["rlnPipeLineProcessName", "rlnPipeLineProcessTypeLabel",
                                        "rlnPipeLineProcessStatusLabel"],
                 [["External/job018/", "relion.external", "Scheduled"]]),
                ("pipeline_input_edges", ["rlnPipeLineEdgeFromNode", "rlnPipeLineEdgeProcess"],
                 [[self.data.job, "External/job018/"]])])
            write_star(rival / "job.star", [("joboptions_values",
                       ["rlnJobOptionVariable", "rlnJobOptionValue"], [["fn_exe", "another-job"]])])
        with patch.object(relion_job, "_run", side_effect=schedule) as command:
            self.assertRaisesRegex(ValueError, "does not match", self.publish)
            self.assertEqual(command.call_count, 1)
        self.assertFalse((self.project / "External/job018/autopick.star").exists())

    @unittest.skipUnless(shutil.which("relion_pipeliner"), "Optional native RELION job registration")
    def test_lost_schedule_response_resumes_original_external_job(self):
        run = relion_job._run

        def missed(binary, directory, *args):
            message = run(binary, directory, *args)
            if args[0] == "--addJob":
                raise RuntimeError("Response lost")
            return message

        with patch.object(relion_job, "_run", side_effect=missed):
            self.assertRaisesRegex(RuntimeError, "Response lost", self.publish)
        self.assertEqual(self.publish()["job"], "External/job018")
        self.assertEqual(len(star_table(self.pipeline, "pipeline_processes")), 1)

    def test_partial_retry_rejects_changed_files_and_symlinks(self):
        stage = self.data.base / 'stage'
        job = self.project / 'External/job018'
        for path in stage, job:
            (path/'picks').mkdir(parents=True)
            (path/'picks/1.star').write_text('coordinates')
            (path/'autopick.star').write_text('list')
        (stage/'live_picker.json').write_text('settings')
        (stage/'run.sh').write_text('script')
        def reject():
            self.assertRaises(FileExistsError,relion_job._install,stage,job,'run.sh',True)
            self.assertFalse((job/'live_picker.json').exists())
        changed = job/'picks/1.star'
        changed.write_text('edited')
        reject()
        self.assertEqual(changed.read_text(),'edited')
        changed.unlink()
        reject()
        changed.symlink_to(stage/'picks/1.star')
        reject()
        changed.unlink()
        changed.write_text('coordinates')
        (job/'run.sh').write_text('changed script')
        reject()
        (job/'run.sh').unlink()
        (job/'run.sh').symlink_to(stage/'run.sh')
        reject()
        (job/'run.sh').unlink()
        self.assertRaises(FileExistsError,relion_job._install,stage,job,'run.sh',False)
        existing = changed.stat().st_ino
        relion_job._install(stage,job,'run.sh',True)
        self.assertEqual(changed.stat().st_ino,existing)
        self.assertEqual((job/'run.sh').read_text(),'script')

    @unittest.skipUnless(shutil.which("relion_pipeliner"), "Optional native RELION job registration")
    def test_interrupt_each_publication_step_and_resume_one_external_job(self):
        job = self.project/'External/job018'
        rename, run = Path.rename, relion_job._run
        def before_add(binary, directory, *args):
            if args[0]=='--addJob':
                raise RuntimeError('before add')
            return run(binary,directory,*args)
        with patch.object(relion_job,'_run',side_effect=before_add):
            self.assertRaisesRegex(RuntimeError,'before add',self.publish)
        receipt = json.loads((self.folder/'relion-job.json').read_text())
        for name in ('picks','autopick.star','live_picker.json',receipt['publication']+'.sh'):
            def interrupt(path,dest):
                if dest == job/name:
                    raise RuntimeError('interrupted')
                return rename(path,dest)
            with patch.object(Path,'rename',interrupt):
                self.assertRaisesRegex(RuntimeError,'interrupted',self.publish)
            self.assertFalse((job/name).exists())
        def missed(binary, directory, *args):
            if args[0]=='--RunJobs':
                if after:
                    run(binary,directory,*args)
                raise RuntimeError('interrupted')
            return run(binary,directory,*args)
        for after in (False,True):
            with patch.object(relion_job,'_run',side_effect=missed):
                self.assertRaisesRegex(RuntimeError,'interrupted',self.publish)
            self.assertTrue((job/'autopick.star').exists())
        self.assertEqual(self.publish()['job'],'External/job018')
        self.assertEqual(len(star_table(self.pipeline,'pipeline_processes')),1)

    @unittest.skipUnless(shutil.which("relion_pipeliner"), "Optional native RELION job registration")
    def test_native_pipeline_and_retry_after_manual_edits(self):
        before = self.data.star.read_bytes()
        result = self.publish()
        self.assertEqual(result["job"], "External/job018")
        args = result["manualpick"]
        self.assertEqual(args[args.index("--angpix")+1], "1")
        self.assertEqual(args[args.index("--particle_diameter")+1], "168")
        entries = star_table(self.project / result["coordinates"], "coordinate_files")
        self.assertEqual([entry["rlnMicrographName"] for entry in entries], self.data.files)
        path = self.project / entries[0]["rlnMicrographCoordinates"]
        private = self.folder / "relion/picks/00000001.star"
        self.assertEqual(path.read_bytes(), private.read_bytes())
        self.assertFalse(path.samefile(private))
        self.assertEqual(len(star_table(self.pipeline, "pipeline_processes")), 1)
        settings = json.loads((self.project / result["job"] / "live_picker.json").read_text())
        self.assertEqual((settings["picks"], settings["images"]), (5, 5))
        path.write_text("# curated\n")
        pipeline = self.pipeline.read_bytes()
        self.assertEqual(self.publish(), result)
        self.assertEqual(self.pipeline.read_bytes(), pipeline)
        self.assertEqual(path.read_text(), "# curated\n")
        self.assertEqual(self.data.star.read_bytes(), before)

    @unittest.skipUnless(shutil.which("relion_pipeliner") and shutil.which("relion_preprocess"),
                         "Optional native RELION registration and extraction")
    def test_native_ctf_and_optics_join(self):
        # Use distinct per-micrograph defocus values, two optics groups, and
        # a STAR order that differs from filename order.
        names = []
        for i in (4, 2, 1, 3, 0):
            name = f"MotionCorr/job002/frames/image_{i}.mrc"
            shutil.copyfile(self.project/self.data.files[i], self.project/name)
            names.append(name)
        expected = {name: (1+i%2, 13000+50*i, 14000+50*i, 10*i) for i, name in enumerate(names)}
        write_star(self.data.star, [
            ("optics", ["rlnOpticsGroupName", "rlnOpticsGroup", "rlnMicrographPixelSize",
                        "rlnMicrographOriginalPixelSize", "rlnVoltage", "rlnSphericalAberration",
                        "rlnAmplitudeContrast"], [(f"group{i}", i, 1., 1., 300, 2.7, .1) for i in (1, 2)]),
            ("micrographs", ["rlnMicrographName", "rlnOpticsGroup", "rlnDefocusU", "rlnDefocusV",
                             "rlnDefocusAngle"], [(name, *values) for name, values in expected.items()])])
        self.folder = self.folder / "ctf"
        self.folder.mkdir()
        self.manifest, read = relion_bridge.open_source(**self.data.source, bin=2)
        batch_runner.run(self.folder, self.manifest, read, None, diameter=168, threshold=.1,
                         paused=Event(), progress=lambda *args: None,
                         predict_plane=lambda plane, cutoff: [dict(x=54, y=56, score=.75)])
        relion_export.export(self.folder, self.manifest, self.folder/"relion")
        result = self.publish()
        extract = "Extract/job019/"
        output = extract + "particles.star"
        proc = subprocess.run(["relion_preprocess", "--i", self.data.job, "--extract",
                               "--extract_size", "48", "--part_dir", extract, "--part_star", output,
                               "--coord_list", result["coordinates"]], cwd=self.project,
                              capture_output=True, timeout=60, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        particles = star_table(self.project / output, "particles")
        self.assertEqual(len(star_table(self.project / output, "optics")), 2)
        self.assertCountEqual([r["rlnMicrographName"] for r in particles], names)
        for row in particles:
            fields = ("rlnOpticsGroup", "rlnDefocusU", "rlnDefocusV", "rlnDefocusAngle")
            self.assertEqual(tuple(float(row[key]) for key in fields), expected[row["rlnMicrographName"]])
            self.assertAlmostEqual(float(row["rlnAutopickFigureOfMerit"]), .75)


if __name__ == "__main__":
    unittest.main()
