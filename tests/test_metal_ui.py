# SPDX-License-Identifier: AGPL-3.0-only
"""Local production controls on synthetic hub data, independent of Apple hardware."""
import os
from pathlib import Path
import unittest


@unittest.skipUnless(os.getenv('LIVE_PICKER_TEST_BROWSER'), 'Requires Playwright and Chrome')
class MetalUITests(unittest.TestCase):
    def setUp(self):
        from playwright.sync_api import sync_playwright
        self.status = dict(state='preparing', message='Preparing in the background.')
        model = dict(version=1, model_id='abc', input='raw', diameter=150, ranking='J',
                     positives=3, negatives=0, fields=1)
        self.sample = dict(name='demo', project='demo', job='CtfFind/job001', bridge='relion',
                           source_available=True, yolo=model, yolo_available=True, diameter_A=150,
                           yolo_export_threshold=.1, neural_engine=self.status)
        self.hub = dict(sample=self.sample, samples=['demo'], mps=True, runs=[], relion='demo')
        self.launches = []
        self.errors = []
        pw = sync_playwright().start()
        self.addCleanup(pw.stop)
        browser = pw.chromium.launch(channel=os.environ['LIVE_PICKER_TEST_BROWSER'])
        self.addCleanup(browser.close)
        self.page = browser.new_page()
        self.page.set_default_timeout(5000)
        self.page.on('pageerror',lambda error:self.errors.append(str(error)))
        self.page.route('**/*',self.respond)
        self.page.goto('http://picker.invalid/')
        self.option = self.page.locator('#run-neural-engine')

    def respond(self,route):
        if route.request.url=='http://picker.invalid/':
            return route.fulfill(path=Path(__file__).resolve().parents[1]/'source'/'sample_hub.html',
                                 content_type='text/html')
        if route.request.url!='http://picker.invalid/api/hub':
            return route.abort()
        if route.request.method=='POST':
            body = route.request.post_data_json
            if body['action']=='relion_jobs':
                return route.fulfill(json=dict(jobs=[]))
            if body['action']=='launch':
                self.launches.append(body)
        route.fulfill(json=self.hub)

    def launch(self):
        self.page.click('#launch')
        self.page.wait_for_selector('#launch-dialog',state='hidden')
        self.assertFalse(self.errors)
        return self.launches[-1]

    def test_preparation_updates_open_dialog_and_respects_opt_out(self):
        page = self.page
        page.click('#new-yolo-run')
        self.assertTrue(self.option.is_checked())
        self.assertIn('Preparing',page.inner_text('#neural-engine-note'))
        page.fill('#run-threshold','0.23')
        self.status.update(state='ready',message='Ready.')
        page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")
        page.wait_for_function("document.querySelector('#neural-engine-note').textContent.includes('Ready.')")
        page.check('#run-ranking')
        self.assertTrue(self.option.is_disabled())
        self.assertFalse(self.option.is_checked())
        page.uncheck('#run-ranking')
        self.assertTrue(self.option.is_checked())
        payload=self.launch()
        self.assertIs(payload['neural_engine'],True)
        self.assertEqual(payload['threshold'],.23)
        page.click('#new-yolo-run')
        self.option.uncheck()
        page.check('#run-ranking')
        page.uncheck('#run-ranking')
        self.assertIs(self.launch()['neural_engine'],False)
        page.click('#new-yolo-run')
        page.check('#run-ranking')
        payload = self.launch()
        self.assertIs(payload['neural_engine'],False)
        self.assertEqual(payload['ranking'],'combined')

    def test_fallback_run_and_unrelated_models(self):
        page = self.page
        self.status.update(state='unavailable',message='Metal required.')
        self.hub['runs']=[dict(name='test',status='completed',encoder='yolo',input='raw',threshold=.1,
                               gpu_labels=['Apple GPU · Metal (MPS)'], inference_label='Apple GPU · Metal (MPS)',
                               inference_note='Metal required.')]
        page.reload()
        page.click('#new-yolo-run')
        self.assertTrue(self.option.is_disabled())
        self.assertIn('Metal required.',page.inner_text('#neural-engine-note'))
        self.assertIs(self.launch()['neural_engine'],False)
        self.assertEqual(page.inner_text('#runs').count('Apple GPU'),1)
        self.assertIn('Metal required.',page.inner_text('#runs'))
        self.status.update(state='ready',message='Ready.')
        self.sample['yolo'].update(species=[dict(name='a',diameter_A=150),dict(name='b',diameter_A=250)],
                                   species_counts=[2,1])
        page.reload()
        page.click('#new-yolo-run')
        self.assertTrue(self.option.is_hidden())
        self.assertNotIn('neural_engine',self.launch())

    def test_skipped_images_warning_is_independent_on_refresh(self):
        page = self.page
        run = dict(name='test',status='completed',encoder='yolo',input='raw',threshold=.1,
                   total=3,done=3,picks=10,skip_warning='Skipped 1 constant image at index 2.',
                   inspect_warning='Inspect picks is unavailable.')
        self.hub['runs'] = [run]
        page.reload()
        page.wait_for_selector('#runs .skip-warning')
        self.assertEqual(page.inner_text('#runs .skip-warning'),run['skip_warning'])
        self.assertTrue(page.is_visible('#runs .inspect-warning'))
        del run['skip_warning']
        page.click('#refresh')
        page.wait_for_selector('#runs .skip-warning',state='hidden')
        self.assertEqual(page.inner_text('#runs .inspect-warning'),run['inspect_warning'])
        self.assertFalse(self.errors)

    def test_failed_gallery_images_retry_replace_and_submit_only_checked_slots(self):
        from io import BytesIO
        from PIL import Image
        jpeg = BytesIO()
        Image.new('L',(12,12)).save(jpeg,'JPEG')
        page = self.page
        self.hub.update(sample=None,samples=[],relion=None,connected=True,probe=True,gallery=True)
        attempts, prepared = [], []
        def respond(route):
            if route.request.method!='POST':
                return route.fallback()
            body = route.request.post_data_json
            if body['action']=='gallery':
                ids = [0,3,2] if body.get('replace')==[1] else [0,1,2]
                rows = [dict(uid=str(i),source_index=i,image=f'/api/gallery/{i}.jpg') for i in ids]
                return route.fulfill(json=dict(project='P1',job='J1:exposures',training=1,count=6,
                    native_psize_A=1,bin=1,gallery=dict(token='page',rows=rows)))
            if body['action']=='prepare':
                prepared.append(body)
            route.fulfill(json=self.hub)
        def preview(route):
            name = route.request.url.split('/')[-1]
            attempts.append(name)
            if name in ('1.jpg','2.jpg') or (name=='0.jpg' and attempts.count(name)==1):
                return route.fulfill(status=400,body='unavailable')
            return route.fulfill(content_type='image/jpeg',body=jpeg.getvalue())
        page.route('**/api/hub',respond)
        page.route('**/api/gallery/*',preview)
        page.reload()
        for field,value in [('project','P1'),('job','J1'),('field-count','3'),('diameter-A','100')]:
            page.fill('#'+field,value)
        page.click('#preview-images')
        page.wait_for_function("document.querySelectorAll('#micrograph-grid img[data-failed]').length===3")
        self.assertEqual(page.locator('.include-image:checked').count(),0)
        self.assertTrue(page.is_disabled('#gallery-load'))
        self.assertTrue(page.is_disabled('#prepare'))
        page.click('[data-slot="0"] .micrograph-image')
        page.wait_for_selector('[data-slot="0"] img[data-loaded]')
        self.assertTrue(page.is_checked('[data-slot="0"] .include-image'))
        self.assertTrue(page.is_enabled('#gallery-load'))
        page.click('[data-slot="1"] .replace-image')
        page.wait_for_selector('[data-index="3"] img[data-loaded]')
        self.assertTrue(page.is_disabled('[data-slot="2"] .include-image'))
        page.click('#gallery-load')
        page.wait_for_selector('#micrographs',state='hidden')
        self.assertEqual(prepared[0]['gallery']['slots'],[0,1])
        self.assertEqual((prepared[0]['fields'],prepared[0]['training']),(2,1))
        self.assertFalse(self.errors)

    def test_other_devices_preserve_existing_launch(self):
        del self.sample['neural_engine']
        self.hub.update(mps=False,cuda=True)
        self.page.reload()
        self.page.click('#new-yolo-run')
        self.assertTrue(self.option.is_hidden())
        self.assertNotIn('neural_engine',self.launch())
