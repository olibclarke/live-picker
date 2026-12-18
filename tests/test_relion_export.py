# SPDX-License-Identifier: AGPL-3.0-only
"""Check the actual batch format, portable ZIP and optional local RELION extraction."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from zipfile import ZipFile

import numpy as np

import batch_runner
from relion_export import archive, export
from relion_star import star_records, star_table, write_star


class RelionExportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.folder = self.root / "batch with spaces"
        self.folder.mkdir()
        self.out = self.folder / "relion"
        self.items = [dict(file=name, uid=str(2**64 - 1 - i), native_shape=[257, 320],
                           shape=[85, 106], native_psize_A=1.5, psize_A=4.5)
                      for i, name in enumerate(["MotionCorr/job002/ice 1/mic.mrc",
                                                "MotionCorr/job002/ice 2/mic.mrc"])]
        self.manifest = dict(bridge="relion", bin=3, images=self.items)

    def run_batch(self, helical=False, read=None):
        def predict(plane, cutoff, **kwargs):
            if plane[0, 0] < 0:
                return []
            if helical:
                return [dict(id="A", points=[[25, 25], [30, 25], [35, 25]], score=.9),
                        dict(id="B", points=[[45, 30], [45, 35], [45, 40]], score=.8)]
            return [dict(x=25, y=30, score=.75), dict(x=35.25, y=28.5, score=.3)]
        def mock_image(i):
            return np.full((85, 106), -i, dtype=np.float32)
        self.assertTrue(batch_runner.run(
            self.folder, self.manifest, read or mock_image, None,
            diameter=40, threshold=.2, paused=Event(), progress=lambda *a: None,
            predict_plane=predict, spacing=22.5 if helical else None,
            filament_axes=dict(filament_ncc="arc_length_A", filament_power="wiggle")))

    def publish(self):
        result = export(self.folder, self.manifest, self.out)
        rows = star_table(self.out / result["coordinates"], "coordinate_files")
        self.assertEqual([r["rlnMicrographName"] for r in rows], [m["file"] for m in self.items])
        paths = [Path(r["rlnMicrographCoordinates"]) for r in rows]
        self.assertEqual(len(set(paths)), 2)
        self.assertTrue(all(p.is_absolute() and p.is_relative_to(self.out) for p in paths))
        self.assertEqual(list(star_records(paths[1])), [])
        self.assertIn("_rlnCoordinateX", paths[1].read_text())
        return result, star_table(paths[0], "")

    def test_particle_native_centres_and_portable_paths(self):
        self.run_batch()
        result, rows = self.publish()
        self.assertEqual((result["images"], result["picks"], result["filaments"]), (2, 2, 0))
        # Native pixel centres account for partial edge bins, even at sub-pixel offsets.
        coords = [[float(r[k]) for k in ("rlnCoordinateX", "rlnCoordinateY",
                                         "rlnAutopickFigureOfMerit")] for r in rows]
        np.testing.assert_allclose(coords, [[76, 91, .75], [106.75, 86.5, .3]])
        (self.out / "picks/extra.star").write_text("unrelated")
        (self.out / "notes").symlink_to(self.folder / "picks.jsonl")
        stream = BytesIO()
        archive(self.out, stream)
        with ZipFile(stream) as bundle:
            self.assertEqual(len(bundle.namelist()), 3)
            self.assertNotIn(str(self.root).encode(), bundle.read(result["portable"]))
            bundle.extractall(self.root)
        portable = star_table(self.root / result["portable"], "coordinate_files")
        self.assertEqual(star_table(self.root / portable[0]["rlnMicrographCoordinates"], ""), rows)
        self.assertEqual(list(star_records(self.root / portable[1]["rlnMicrographCoordinates"])), [])
        self.assertFalse((self.root / "MotionCorr").exists())

    def test_retry_verifies_and_reuses_published_directory(self):
        self.run_batch()
        result, _ = self.publish()
        path = self.out / "picks/00000001.star"
        before = path.stat().st_ino
        self.assertEqual(export(self.folder, self.manifest, self.out), result)
        self.assertEqual(path.stat().st_ino, before)
        path.write_text("changed")
        with self.assertRaises(FileExistsError):
            export(self.folder, self.manifest, self.out)
        self.assertEqual(path.read_text(), "changed")

    def test_filament_zero_origin_per_tube_and_signed_prior(self):
        self.run_batch(helical=True)
        result, rows = self.publish()
        self.assertEqual((result["picks"], result["filaments"]), (6, 2))
        def values(label):
            return [float(row[label]) for row in rows]
        self.assertEqual(values("rlnHelicalTubeID"), [1, 1, 1, 2, 2, 2])
        np.testing.assert_allclose(values("rlnAnglePsiPrior"), [0, 0, 0, -90, -90, -90])
        np.testing.assert_allclose(values("rlnHelicalTrackLengthAngst"), [0, 22.5, 45] * 2)
        self.assertEqual(values("rlnAngleTiltPrior"), [90]*6)
        self.assertEqual(values("rlnAnglePsiFlipRatio"), [.5]*6)
        self.assertEqual(values("rlnAngleRotFlipRatio"), [.5]*6)
        self.assertEqual(values("rlnClassNumber"), [1]*6)
        # This run maps NCC to length in CryoSPARC. RELION retains trace confidence.
        np.testing.assert_allclose(values("rlnAutopickFigureOfMerit"), [.9]*3 + [.8]*3)

    def test_curved_tangent_track_distance_and_resume(self):
        from filament_model import resample
        from relion_export import tube_count
        # The middle centre is one pixel beyond the bend. The old edge
        # covers 4/5 of the interval but the new edge defines its prior.
        curve = np.array([[10., 10.], [14., 10.], [14., 16.]])
        traces = [dict(points=resample(p,5),curve=p,score=.78)
                  for p in (curve,curve[::-1])]
        progress = []
        stop = Event()
        def update(*counts):
            progress.append(counts)
            if counts[0] == 1 and len(progress)==2:
                stop.set()
        def run():
            return batch_runner.run(
                self.folder,self.manifest,lambda i: np.zeros((85,106),np.float32),None,
                diameter=40,threshold=.2,paused=stop,progress=update,batch_size=1,spacing=22.5,
                predict_plane=lambda *args,**kw:traces)
        self.assertFalse(run())
        stop.clear()
        self.assertTrue(run())
        self.assertEqual(progress,[(0,2,0,0),(1,2,6,2),(1,2,6,2),(2,2,12,4)])
        for event in map(json.loads,(self.folder/'picks.jsonl').read_text().splitlines()):
            self.assertEqual(set(event),{'uid','xy','scores','filament'})
            self.assertEqual(tube_count(event),2)
            self.assertEqual(event['filament']['rlnHelicalTubeID'],[1,1,1,2,2,2])
            self.assertRaises(ValueError,tube_count,dict(event,filament={'filament/filament_uid':[1]*6}))
        result = export(self.folder,self.manifest,self.out)
        self.assertEqual(result['filaments'],4)
        for pair in star_table(self.out/result['coordinates'],'coordinate_files'):
            rows = star_table(Path(pair['rlnMicrographCoordinates']),'')
            np.testing.assert_allclose([float(r['rlnAnglePsiPrior']) for r in rows],
                                       [0,-90,-90,90,90,-180])
            short = 4.5*np.sqrt(17)
            np.testing.assert_allclose([float(r['rlnHelicalTrackLengthAngst']) for r in rows],
                                       [0,short,short+22.5,0,22.5,22.5+short],atol=1e-5)

    def test_reject_damaged_or_uncommitted_rows_atomically(self):
        self.run_batch()
        path, commit = self.folder / "picks.jsonl", self.folder / "picks.commit.json"
        original, state = path.read_bytes(), json.loads(commit.read_text())
        for label, data, valid_hash in [
            ("trailing data", original+b"extra", False),
            ("wrong digest", original.replace(b"0.75", b"0.65"), False),
            ("missing last row", original.splitlines(keepends=True)[0], False),
            ("reordered", b"".join(reversed(original.splitlines(keepends=True))), True),
            ("nonfinite score", original.replace(b"0.75", b"NaN"), True),
        ]:
            with self.subTest(label=label):
                path.write_bytes(data)
                if valid_hash:
                    commit.write_text(json.dumps(dict(state, size=len(data), sha256=sha256(data).hexdigest())))
                with self.assertRaises(ValueError):
                    export(self.folder, self.manifest, self.out)
                self.assertFalse(self.out.exists())
                self.assertFalse(list(self.folder.glob(".relion-*")))

    def test_reject_duplicate_micrograph_and_path_escape(self):
        self.run_batch()
        with self.assertRaises(ValueError):
            export(self.folder, self.manifest, self.folder / ".." / "outside")
        self.out.symlink_to(self.root / "outside")
        with self.assertRaises(FileExistsError):
            export(self.folder, self.manifest, self.out)
        self.out.unlink()
        self.items[1]["file"] = self.items[0]["file"]
        with self.assertRaises(ValueError):
            export(self.folder, self.manifest, self.out)
        self.assertFalse(self.out.exists())

    def test_archive_rejects_a_substituted_link(self):
        self.run_batch()
        self.publish()
        table = self.out / "project.star"
        text = table.read_text()
        table.write_text(text.replace("picks/00000001.star", "../picks.jsonl"))
        with self.assertRaises(ValueError):
            archive(self.out, BytesIO())
        table.write_text(text)
        path = self.out / "picks/00000001.star"
        path.unlink()
        path.symlink_to(self.folder / "picks.jsonl")
        with self.assertRaises((OSError, ValueError)):
            archive(self.out, BytesIO())
        with self.assertRaises((OSError, ValueError)):
            export(self.folder, self.manifest, self.out)

    @unittest.skipUnless(shutil.which("relion_preprocess"), "Optional native RELION Extract test")
    def test_native_extract(self):
        """Run the installed RELION extractor when --coord_list is available."""
        import mrcfile
        from relion_bridge import open_source
        if "--coord_list" not in subprocess.run(
                ["relion_preprocess", "--help"], cwd=self.root, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, timeout=30, text=True).stdout:
            self.skipTest("Requires RELION with --coord_list")
        for i, item in enumerate(self.items):
            item["file"] = f"MotionCorr/job002/mic{i}.mrc"
            path = self.root / item["file"]
            path.parent.mkdir(parents=True, exist_ok=True)
            with mrcfile.new(path) as mrc:
                mrc.set_data(np.arange(257*320, dtype=np.float32).reshape(257, 320) - i*1000)
                mrc.voxel_size = 1.5
        write_star(self.root / "in.star", [
            ("optics", ("rlnOpticsGroupName", "rlnOpticsGroup", "rlnMicrographPixelSize", "rlnVoltage",
                        "rlnSphericalAberration", "rlnAmplitudeContrast", "rlnMicrographOriginalPixelSize"),
             [("group1", 1, 1.5, 300, 2.7, .1, 1.5)]),
            ("micrographs", ("rlnMicrographName", "rlnOpticsGroup"),
             [(item["file"], 1) for item in self.items])])
        self.manifest, read = open_source(root=self.root, project=".", job="in.star", diameter=40, bin=3)
        for helical in (False, True):
            with self.subTest(helical=helical):
                self.folder = self.root / ("helical" if helical else "particles")
                self.folder.mkdir()
                self.out = self.folder / "STAR results"
                self.run_batch(helical, read)
                result, expected = self.publish()
                coord_list = self.out / result["coordinates"]
                if helical:
                    stream = BytesIO()
                    archive(self.out, stream)
                    with ZipFile(stream) as bundle:
                        bundle.extractall(self.root)
                    coord_list = result["portable"]
                dest = self.folder.name + "/Extract"
                args = ["relion_preprocess", "--i", "in.star", "--extract", "--extract_size", "48",
                        "--part_dir", dest, "--part_star", dest+"/particles.star", "--coord_list",
                        str(coord_list)]
                if helical:
                    args += ["--helix", "--helical_outer_diameter", "40", "--helical_bimodal_angular_priors"]
                proc = subprocess.run(args, cwd=self.root, capture_output=True, timeout=60, text=True)
                self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
                rows = star_table(self.root / dest / "particles.star", "particles")
                self.assertEqual(len(rows), len(expected))
                for row, values in zip(rows, expected):
                    for label, value in values.items():
                        self.assertAlmostEqual(float(row[label]), float(value), places=4)
                if not helical:
                    with mrcfile.open(self.root / dest / "mic0.mrcs") as stack:
                        self.assertEqual(stack.data[0, 24, 24], 91*320+76)

    @unittest.skipUnless(shutil.which("relion_helix_toolbox"), "Optional native RELION helix test")
    def test_native_helical_priors(self):
        """Round-trip native straight-tube segments through the binned picker."""
        tubes = [((45, 45), (120, 45)), ((145, 45), (145, 120)),
                 ((45, 70), (90, 130)), ((220, 180), (175, 120)),
                 ((160, 195), (85, 195))]
        xy = ("rlnCoordinateX", "rlnCoordinateY")
        write_star(self.root / "mic_tubes.star", [
            ("", xy, [point for tube in tubes for point in tube])])
        args = ["relion_helix_toolbox", "--extract_rln", "--i_root", "_tubes.star",
                "--o_root", "_segments.star", "--nr_asu", "3", "--rise", "7.5",
                "--angpix", "1.5", "--xdim", "320", "--ydim", "257", "--boxdim", "48",
                "--bimodal", "--segments"]
        proc = subprocess.run(args, cwd=self.root, capture_output=True, timeout=30, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        native = star_table(self.root / "mic_segments.star", "")
        traces = []
        for tube_id in range(1, len(tubes) + 1):
            centres = np.array([[float(row[k]) for k in xy] for row in native
                                if int(row["rlnHelicalTubeID"]) == tube_id])
            self.assertGreaterEqual(len(centres), 2)
            # Preserve RELION's fractional offset at the start of each tube.
            binned = (centres + .5) / self.manifest["bin"] - .5
            traces.append(dict(points=binned.tolist(), score=.85))

        self.assertTrue(batch_runner.run(
            self.folder, self.manifest, lambda i: np.full((85, 106), i, dtype=np.float32), None,
            diameter=40, threshold=.2, paused=Event(), progress=lambda *a: None, spacing=22.5,
            predict_plane=lambda plane, cutoff, **kw: traces if plane[0, 0] == 0 else []))
        result, rows = self.publish()
        self.assertEqual(result["filaments"], len(tubes))
        self.assertEqual(len(rows), len(native))
        for key in (*xy, "rlnHelicalTubeID", "rlnAngleTiltPrior", "rlnAnglePsiPrior",
                    "rlnHelicalTrackLengthAngst", "rlnAnglePsiFlipRatio"):
            np.testing.assert_allclose([float(r[key]) for r in rows], [float(r[key]) for r in native],
                                       atol=1e-5, rtol=0, err_msg=key)
        # AutoPick adds these fields to the segment metadata emitted by the toolbox.
        for row in rows:
            self.assertEqual(int(row["rlnClassNumber"]), 1)
            self.assertEqual(float(row["rlnAngleRotFlipRatio"]), .5)
            self.assertAlmostEqual(float(row["rlnAutopickFigureOfMerit"]), .85)


if __name__ == "__main__":
    unittest.main()
