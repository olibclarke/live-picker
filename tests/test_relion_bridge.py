# SPDX-License-Identifier: AGPL-3.0-only
"""RELION import, selection, metadata, confinement and numerical regressions."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mrcfile
import numpy as np

import cs_bridge
import relion_bridge
from relion_bridge import discover, export_subset, extraction_warning, open_source
from relion_star import records, star_table, star_token, write_star
from sample_gallery import Gallery


class RelionStarTests(unittest.TestCase):
    def test_wrapped_quoted_and_scalar(self):
        lines = """# version 30001
data_general
_rlnFoo 42 # note
data_micrographs
loop_
_rlnMicrographName #1
_rlnValue #2
  'a #1.mrc'
  3.5  b.mrc 0.2 # comment
"""
        self.assertEqual(list(records(lines.splitlines())), [
            ('general', {'rlnFoo':'42'}),
            ('micrographs', {'rlnMicrographName':'a #1.mrc', 'rlnValue':'3.5'}),
            ('micrographs', {'rlnMicrographName':'b.mrc', 'rlnValue':'0.2'})])

    def test_invalid_tables_and_tokens(self):
        for block in ('_x 1\n_x 2', 'loop_\n_x\n_y\n1', 'loop_\n_x\n_x\n1 2',
                      'loop_\n_x\n1\nloop_\n_y\n2', ';text\n;', 'loop_\n_x\n"bad'):
            with self.subTest(block=block), self.assertRaises(ValueError):
                list(records(('data_\n'+block).splitlines()))
        for value in (np.float32('nan'), float('inf'), 'new\nline', "quotes'\""):
            with self.subTest(value=value), self.assertRaises(ValueError):
                star_token(value)

    def test_streamed_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)/'micrographs.star'
            values = ['a b.mrc', 'a#b.mrc', "a'b.mrc", 'data_.mrc', '_reserved.mrc']
            write_star(dest, [('micrographs',['rlnMicrographName'],((v,) for v in values))])
            self.assertEqual([r['rlnMicrographName'] for r in star_table(dest,'micrographs')],values)


class RelionBridgeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.root = self.base/'Lab'
        self.project = self.root/'Project 1'
        self.star = self.project/'CtfFind/job017/micrographs_ctf.star'
        self.star.parent.mkdir(parents=True)
        self.job = self.star.relative_to(self.project).as_posix()
        self.source = dict(root=self.root, project=self.project.name, job=self.job, diameter=168)
        self.sample = dict(**self.source, training=1, limit=3)
        self.files = [f"MotionCorr/job002/frames/mic {i}.mrc" for i in range(5)]
        (self.project/self.files[0]).parent.mkdir(parents=True)
        self.arrays = np.random.default_rng(56).normal(size=(5,353,411)).astype('f2')
        for name, plane in zip(self.files,self.arrays):
            with mrcfile.new(self.project/name,data=plane) as out:
                out.voxel_size = 1
        self.table()

    def table(self, names=None, sizes=(1,1)):
        names = self.files if names is None else names
        optics = [(1,'group1',sizes[0]),(2,'group2',sizes[1])]
        micrographs = [(name,1+i%2,15000+i,16000+i) for i,name in enumerate(names)]
        write_star(self.star, [
            ('optics',['rlnOpticsGroup','rlnOpticsGroupName','rlnMicrographPixelSize'],optics),
            ('micrographs',['rlnMicrographName','rlnOpticsGroup','rlnDefocusU','rlnDefocusV'],micrographs)])

    def test_directory_job_discovery_and_alias(self):
        self.assertEqual(discover(self.root),dict(project='.',directories=['Project 1'],jobs=[]))
        alias = self.project/'CtfFind/good_mics'
        alias.symlink_to('job017',target_is_directory=True)
        for block, key in [('particles','rlnImageName'),('micrographs','rlnMicrographCoordinates'),
                           ('','rlnCoordinateX'),('movies','rlnMicrographMovieName')]:
            write_star(self.star.parent/f'{key}.star', [(block,['rlnMicrographName',key],[('a.mrc','b')])])
        (self.project/'bad.star').write_text('invalid file')
        write_star(self.project/'movies.star', [('micrographs',['rlnMicrographName'],[['movie.eer']])])
        other = self.project/'selected.star'
        other.symlink_to(self.job)
        actual = discover(self.root,self.project.name)
        self.assertEqual(actual['directories'],['CtfFind','MotionCorr'])
        self.assertEqual({r['job'] for r in actual['jobs']},{self.job,other.name})
        self.assertTrue(any('good_mics' in r['label'] for r in actual['jobs']))
        with self.assertRaisesRegex(ValueError,'micrograph STAR'):
            open_source(**dict(self.source, job='CtfFind/job017/rlnImageName.star'),bin=1)

    def test_gallery_selection_defocus_and_raw_binning(self):
        review,rows,read = export_subset(**self.sample,offset=1,probe=True,gallery=True)
        self.assertEqual((review['project'],review['job']), ('Project 1',self.job))
        self.assertEqual((review['fields'],review['count'],review['bin']), (3,5,2))
        self.assertEqual((rows[0]['df1_A'],rows[0]['df2_A']), (15001,16001))
        self.assertEqual([x['source_index'] for x in rows],[1,2,3])
        gallery = Gallery()
        entry = gallery.register(self.sample,review,rows,read)
        self.assertTrue(gallery.thumbnail(entry['rows'][0]['image'].split('/')[-1][:-4]).startswith(b'\xff\xd8'))
        second = export_subset(**self.sample,offset=1,probe=True,gallery=True,
                               selection=rows,replace=[1],exclude=[1,2,3])
        self.assertEqual([x['source_index'] for x in second[1]],[1,4,3])
        subset = [second[1][i] for i in (0,2)]
        dest = self.base/'data'
        m = export_subset(**dict(self.sample,limit=2),offset=1,selection=subset,folder=dest)
        self.assertEqual(json.loads((dest/'manifest.json').read_text()),m)
        cs_bridge.validate_manifest(m,self.project.name)
        self.assertEqual(m['bridge'],'relion')
        self.assertEqual([row['file'] for row in m['images']],[self.files[1],self.files[3]])
        for slot, ix in enumerate([1,3]):
            arr = self.arrays[ix,:352,:410].reshape(176,2,205,2).mean((1,3),dtype='f4')
            np.testing.assert_array_equal(read(slot*2),arr)
            np.testing.assert_array_equal(np.load(dest/m['images'][slot]['raw']),arr)
        self.star.write_text(self.star.read_text()+'# updated optics\n')
        with self.assertRaisesRegex(ValueError,'selection changed'):
            export_subset(**self.sample,offset=1,selection=rows,probe=True)

    def test_failed_gallery_slot_blocked_across_shuffle_until_retry(self):
        review,rows,read = export_subset(**self.sample,probe=True,gallery=True)
        gallery = Gallery()
        first = gallery.register(self.sample,review,rows,read)
        key = first['rows'][1]['image'].split('/')[-1][:-4]
        with patch.object(relion_bridge,'_image',side_effect=cs_bridge.UnusableImage('constant')):
            with self.assertRaisesRegex(ValueError,'Could not read'):
                gallery.thumbnail(key)
        def selected(page):
            return gallery.resolve(dict(token=page['token'],slots=[0,1,2]),self.sample)[0]
        def replace(index):
            more = export_subset(**self.sample,probe=True,gallery=True,selection=rows,replace=[index])
            return gallery.register(self.sample,*more,previous=gallery.get(first['token']),replace=[index])
        second = replace(2)
        for page in (first,second):
            with self.assertRaisesRegex(ValueError,'source index 1'):
                selected(page)
        self.assertNotEqual(selected(replace(1))[1]['uid'],rows[1]['uid'])
        self.assertTrue(gallery.thumbnail(key))
        self.assertEqual(selected(second)[1],rows[1])

    def test_gallery_rechecks_only_images_actually_retained(self):
        args = dict(self.sample, probe=True, gallery=True)
        _, rows, _ = export_subset(**args)
        all_images = dict(args, limit=len(self.files))
        _, full, _ = export_subset(**all_images)
        self.assertTrue(rows[1]['image_revision'])
        replacement = self.project/'replacement.mrc'
        replacement.write_bytes((self.project/self.files[2]).read_bytes())
        replacement.replace(self.project/self.files[1])
        dest = self.base/'data'
        with self.assertRaisesRegex(ValueError, 'mic 1.mrc changed since preview'):
            export_subset(**self.sample, selection=rows, folder=dest)
        self.assertFalse(dest.exists())
        with self.assertRaisesRegex(ValueError, 'changed since preview'):
            export_subset(**args, selection=rows, replace=[2])
        # There are no spare images here, so slot 1 would keep its old thumbnail.
        with self.assertRaisesRegex(ValueError, 'changed since preview'):
            export_subset(**all_images, selection=full, replace=[1])
        _, shuffled, _ = export_subset(**args, selection=rows, replace=[1])
        self.assertNotEqual(shuffled[1]['uid'], rows[1]['uid'])
        exported = export_subset(**self.sample, selection=shuffled, folder=dest)
        self.assertEqual([r['uid'] for r in exported['images']], [r['uid'] for r in shuffled])

    def test_batch_threads_order_and_stable_identifiers(self):
        m, read = open_source(**self.source,bin=3)
        cs_bridge.validate_manifest(m,self.project.name)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for arr, raw in zip(pool.map(read,range(len(self.files))), self.arrays):
                np.testing.assert_array_equal(arr,raw[:351].reshape(117,3,137,3).mean((1,3),dtype='f4'))
        self.table(names=self.files[::-1])
        rev, _ = open_source(**self.source,bin=3,limit=3)
        self.assertEqual(rev['images'][0]['uid'],m['images'][-1]['uid'])
        self.assertNotEqual(rev['star_sha256'],m['star_sha256'])
        self.assertEqual(len(rev['images']),3)

    def test_filament_export(self):
        m = export_subset(**dict(self.sample,diameter=22),mode='filament',spacing_A=11,
                          folder=self.base/'sample')
        self.assertEqual(m['review']['mode'],'filament')
        self.assertEqual(m['review']['spacing_A'],11)
        self.assertEqual(m['bin'],2)
        with self.assertRaises(ValueError):
            export_subset(**self.sample,mode='filament',spacing_A=1,probe=True)

    def test_unnamed_legacy_star_and_mrc_sampling(self):
        for fields, values in [([],[]), (['rlnMagnification','rlnDetectorPixelSize'],[50000,5])]:
            write_star(self.star,[('', ['rlnMicrographName'] + fields, [[self.files[0]]+values])])
            review = export_subset(**self.sample,probe=True)
            self.assertEqual((review['native_psize_A'],review['fields']),(1,1))

    def test_indexed_stack_and_unindexed_movie(self):
        with mrcfile.new(self.project/'raw.mrcs',data=self.arrays) as f:
            f.set_image_stack()
            f.voxel_size = 1
        self.table(names=['000003@raw.mrcs','000001@raw.mrcs'])
        m, read = open_source(**self.source,bin=1)
        self.assertEqual(m['images'][0]['file'],'000003@raw.mrcs')
        self.assertEqual(m['images'][0]['idx'],2)
        np.testing.assert_array_equal(read(0),self.arrays[2])
        warning = extraction_warning(m['images'])
        self.assertIn('indexed stacks', warning)
        self.assertNotIn('same particle stack', warning)
        self.assertIn(warning, export_subset(**self.sample, probe=True)['warnings'])
        self.table(names=['raw.mrcs'])
        with self.assertRaisesRegex(ValueError,'indexed stack'):
            open_source(**self.source,bin=1)

    def test_extraction_warning_compares_native_output_paths(self):
        def check(*files):
            return extraction_warning([dict(file=name) for name in files])

        self.assertEqual(check(), '')
        self.assertEqual(check('MotionCorr/job002/a/mic.mrc', 'MotionCorr/job003/b/mic.mrc',
                               'MotionCorr/job003/a/mic.v2.mrc', 'data/mic.mrc',
                               'MotionCorr/job02/a/mic.mrc', 'other/job001/a/job004/mic.mrc'), '')
        self.assertIn('same particle stack', check('job002/a/mic.v2.mrc',
                                                  'run/MotionCorr/job1234/a/mic.v2.mrcs'))
        self.assertIn('same particle stack', check('frames/mic.mrc',
                                                  'MotionCorr/job003_copy/frames/mic.mrc'))
        both = check('000001@stack.mrcs', 'a.mrc', 'MotionCorr/job999/a.mrc')
        self.assertIn('indexed stacks', both)
        self.assertIn('rows 2 and 3', both)

    def test_extraction_warning_covers_full_job_before_sampling(self):
        name = self.files[0].replace('job002', 'job003')
        other = self.project/name
        other.parent.mkdir(parents=True)
        other.write_bytes((self.project/self.files[0]).read_bytes())
        self.table(names=self.files+[name])
        review, _, _ = export_subset(**self.sample, probe=True, gallery=True)
        self.assertEqual(review['fields'],3)
        self.assertIn('rows 1 and 6', ' '.join(review['warnings']))
        self.assertEqual(export_subset(**self.sample, probe=True)['warnings'], review['warnings'])
        m, _ = open_source(**self.source, bin=2)
        self.assertEqual(review['warnings'], [extraction_warning(m['images'])])
        self.assertEqual(extraction_warning(m['images'][:5]), '')

    def test_sampling_required_for_every_micrograph(self):
        second = self.project/self.files[1]
        with mrcfile.open(second,'r+') as f:
            f.voxel_size = 0
        # A complete optics table supplies sampling even for a blank MRC header.
        _, read = open_source(**self.source,bin=1)
        np.testing.assert_array_equal(read(1),self.arrays[1])
        write_star(self.star,[('micrographs',['rlnMicrographName'],[[name] for name in self.files])])
        _, read = open_source(**self.source,bin=1)
        with self.assertRaisesRegex(ValueError,'pixel size'):
            read(1)

    def test_bad_optics_group_and_duplicate_alias(self):
        write_star(self.star,[('optics',['rlnOpticsGroup','rlnMicrographPixelSize'],[(1,1)]),
                              ('micrographs',['rlnMicrographName','rlnOpticsGroup'],[(self.files[0],2)])])
        with self.assertRaisesRegex(ValueError,'Unknown RELION optics'):
            open_source(**self.source,bin=1)
        self.table(names=[self.files[0],str(self.project/self.files[0])])
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            open_source(**self.source,bin=1)

    def test_job_aliases_share_uids_and_preserve_star_names(self):
        original, _ = open_source(**self.source, bin=1)
        alias = self.project/'MotionCorr/Aligned'
        alias.symlink_to('job002', target_is_directory=True)
        names = [name.replace('job002', 'Aligned') for name in self.files]
        self.table(names=names)
        with patch.object(relion_bridge, '_inside', wraps=relion_bridge._inside) as inside:
            manifest, read = open_source(**self.source, bin=1)
            # Check once for the whole table and again at the first header read.
            checks = [args for args, _ in inside.call_args_list if args[1] == Path(names[0]).parent]
            self.assertEqual(len(checks), 2)
        self.assertEqual([r['uid'] for r in original['images']], [r['uid'] for r in manifest['images']])
        self.assertEqual([r['file'] for r in manifest['images']], names)
        np.testing.assert_array_equal(read(2), self.arrays[2])

        self.table(names=[self.files[0], str(self.project/names[0])])
        with self.assertRaisesRegex(ValueError, 'Duplicate micrograph'):
            export_subset(**dict(self.sample, limit=1), probe=True)
        alias.unlink()
        (alias.parent/'job003/frames').mkdir(parents=True)
        alias.symlink_to('job003', target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'alias changed'):
            read(1)

    def test_per_file_aliases_bind_the_plane_and_keep_the_original_name(self):
        original,_ = open_source(**self.source,bin=1)
        alias = self.project/'linked.mrc'
        alias.symlink_to(self.files[1])
        self.table([alias.name,self.files[0]])
        m,read = open_source(**self.source,bin=1)
        self.assertEqual(m['images'][0]['file'],alias.name)
        self.assertEqual(m['images'][0]['uid'],original['images'][1]['uid'])
        np.testing.assert_array_equal(read(0), self.arrays[1])
        alias.unlink()
        alias.symlink_to(self.files[2])
        with self.assertRaisesRegex(ValueError,'alias changed'):
            read(0)
        with self.assertRaisesRegex(ValueError,'alias changed'):
            relion_bridge.verify_images(self.project,m['images'])
        for link in (alias,self.project/'hardlink.mrc'):
            if link!=alias:
                link.hardlink_to(self.project/self.files[2])
            self.table([link.name,self.files[2]])
            with self.assertRaisesRegex(ValueError,'Duplicate micrograph'):
                open_source(**self.source,bin=1)

    def test_stack_plane_identity_persists_after_project_move(self):
        with mrcfile.new(self.project/'raw.mrcs',data=self.arrays) as f:
            f.set_image_stack()
            f.voxel_size = 1
        (self.project/'alias.mrcs').symlink_to('raw.mrcs')
        self.table(['1@alias.mrcs','000002@raw.mrcs'])
        m,_ = open_source(**self.source,bin=1)
        moved = self.project.rename(self.root/'moved')
        relion_bridge.verify_images(moved,m['images'])
        current,read = open_source(**dict(self.source,project=moved.name),bin=1)
        self.assertEqual(m['images'], current['images'])
        np.testing.assert_array_equal(read(1),self.arrays[1])

    def test_sampling_checks_all_star_rows_even_for_a_small_sample(self):
        # A job with mixed sampling must fail before fitting to a subset.
        write_star(self.star, [
            ('optics', ['rlnOpticsGroup', 'rlnMicrographPixelSize'], [(1, 1), (2, 2)]),
            ('micrographs', ['rlnMicrographName', 'rlnOpticsGroup'],
             [(name, 2 if i == 4 else 1) for i, name in enumerate(self.files)])])
        with patch.object(relion_bridge, '_image', wraps=relion_bridge._image) as image:
            with self.assertRaisesRegex(ValueError, 'common pixel size.*Row 5'):
                export_subset(**self.sample, probe=True, gallery=True)
            self.assertEqual(image.call_count, 1)
        with self.assertRaisesRegex(ValueError, 'common pixel size.*Row 5'):
            open_source(**self.source, bin=1, limit=3)

    def test_undersampled_mismatched_or_missing_input(self):
        with self.assertRaisesRegex(ValueError,'diameter'):
            export_subset(**dict(self.sample,diameter=1),probe=True)
        self.table(sizes=(1,2))
        with self.assertRaisesRegex(ValueError,'common pixel size'):
            open_source(**self.source,bin=1)
        self.table(sizes=(2,2))
        with self.assertRaisesRegex(ValueError,'Pixel size mismatch'):
            open_source(**self.source,bin=1)
        self.table(names=[self.files[0],self.files[0]])
        with self.assertRaisesRegex(ValueError,'Duplicate micrograph'):
            open_source(**self.source,bin=1)
        self.table()
        (self.project/self.files[1]).unlink()
        dest = self.base/'data'
        with self.assertRaisesRegex(ValueError,'Cannot open'):
            export_subset(**self.sample,folder=dest)
        self.assertFalse(dest.exists())

    def test_reader_validates_every_mrc(self):
        second = self.project/self.files[1]
        with mrcfile.new(second,data=self.arrays[1,:,:300],overwrite=True) as out:
            out.voxel_size = 1
        _, read = open_source(**self.source,bin=2)
        with self.assertRaisesRegex(ValueError,'dimensions'):
            read(1)
        with mrcfile.new(second,data=self.arrays[1],overwrite=True) as out:
            out.voxel_size = 2
        _, read = open_source(**self.source,bin=2)
        with self.assertRaisesRegex(ValueError,'Pixel size'):
            read(1)
        with mrcfile.new(second,data=self.arrays[1].astype(np.complex64),overwrite=True):
            pass
        _, read = open_source(**self.source,bin=2)
        with self.assertRaisesRegex(ValueError,'Unsupported MRC data type for mic 1.mrc'):
            read(1)
        second.write_bytes(b'truncated')
        _, read = open_source(**self.source,bin=2)
        with self.assertRaisesRegex(ValueError,'Cannot read MRC.*mic 1.mrc'):
            read(1)

    def test_replaced_image_same_size_and_mtime_keeps_uid_but_blocks_reads(self):
        manifest, read = open_source(**self.source, bin=2)
        image = self.project/self.files[1]
        original = image.stat()
        replacement = self.project/'replacement.mrc'
        replacement.write_bytes((self.project/self.files[2]).read_bytes())
        os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
        replacement.replace(image)
        self.assertEqual(image.stat().st_size, original.st_size)
        self.assertEqual(image.stat().st_mtime_ns, original.st_mtime_ns)
        with self.assertRaisesRegex(ValueError,'mic 1.mrc changed'):
            read(1)
        with self.assertRaisesRegex(ValueError,'mic 1.mrc changed'):
            relion_bridge.verify_images(self.project, manifest['images'])
        fresh, read = open_source(**self.source, bin=2)
        self.assertEqual(manifest['images'][1]['uid'], fresh['images'][1]['uid'])
        self.assertNotEqual(manifest, fresh)
        np.testing.assert_array_equal(read(1), read(2))

    def test_edit_during_binning_is_detected_on_the_open_file(self):
        _, read = open_source(**self.source, bin=2)
        original = cs_bridge._bin_raw
        def edit(plane, factor):
            result = original(plane, factor)
            image = self.project/self.files[1]
            os.utime(image, ns=(image.stat().st_atime_ns, image.stat().st_mtime_ns + 10**9))
            return result
        with patch.object(cs_bridge, '_bin_raw', edit), self.assertRaisesRegex(ValueError, 'mic 1.mrc changed'):
            read(1)

    def test_project_star_and_image_confinement(self):
        (self.root/'outside').symlink_to(self.base)
        self.assertNotIn('outside',discover(self.root)['directories'])
        for path in ('..','outside','/','../Lab'):
            with self.subTest(path=path), self.assertRaises(ValueError):
                discover(self.root,path)
        external = self.root/'other.star'
        external.write_bytes(self.star.read_bytes())
        (self.project/'bad.star').symlink_to(external)
        self.assertNotIn('bad.star',[x['job'] for x in discover(self.root,self.project.name)['jobs']])
        for name in ('../other.star','bad.star',str(self.star.resolve())):
            with self.subTest(job=name), self.assertRaises(ValueError):
                open_source(**dict(self.source,job=name),bin=1)
        _, read = open_source(**self.source,bin=1)
        plane = self.project/self.files[0]
        plane.rename(self.root/'outside.mrc')
        plane.symlink_to(self.root/'outside.mrc')
        with self.assertRaisesRegex(ValueError,'outside'):
            read(0)
        for name in ('../outside.mrc', str(self.root/'outside.mrc')):
            self.table(names=[name])
            with self.assertRaises(ValueError):
                open_source(**self.source,bin=1)
