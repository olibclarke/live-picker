# SPDX-License-Identifier: AGPL-3.0-only
"""Optional headless browser checks with synthetic micrographs and delayed HTTP replies."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import numpy as np

from teach_session import Source, TeachingRoom


@unittest.skipUnless(os.getenv('LIVE_PICKER_TEST_BROWSER'), 'Requires Playwright and Chrome')
class BrowserTests(unittest.TestCase):
    def setUp(self):
        from playwright.sync_api import sync_playwright
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        available = patch('teach_yolo.availability',return_value=(True,''))
        available.start()
        self.addCleanup(available.stop)
        data = np.random.default_rng(123).standard_normal((256,256),dtype=np.float32)
        fields = {i:dict(id=i,title=f'Image {i}',training=i<2,width=256,height=256,uid=str(i))
                  for i in range(3)}
        self.room = TeachingRoom(studies=False)
        self.room.register(Source('demo','Demo',1.,20.,fields,[],'demo',Path(tmp.name)/'marks.json',
                                  lambda i:data+i,None,None,default_input='raw'))
        browser = sync_playwright().start()
        self.addCleanup(browser.stop)
        chrome = browser.chromium.launch(channel=os.environ['LIVE_PICKER_TEST_BROWSER'])
        self.addCleanup(chrome.close)
        self.page = page = chrome.new_page(viewport=dict(width=1440,height=960))
        self.hold = True
        self.edits,self.scores,self.images,self.errors = [],[],[],[]
        page.set_default_timeout(5000)
        page.on('pageerror',lambda e:self.errors.append(str(e)))
        page.route('**/*',self.respond)
        page.goto('http://picker.invalid/teach?sample=demo')
        page.wait_for_function('window.teachReady')

    def respond(self,route):
        url = urlsplit(route.request.url)
        if url.netloc!='picker.invalid':
            return route.abort()
        if url.path=='/teach':
            html = Path(__file__).resolve().parents[1]/'source'/'teach_review.html'
            return route.fulfill(path=html,content_type='text/html')
        if url.path=='/api/teach/edit':
            self.edits.append(route)
            if self.hold:
                return
            return route.fulfill(json=self.room.post(url.path,route.request.post_data_json))
        if url.path=='/api/teach/score':
            body = route.request.post_data_json
            self.scores.append(body)
            return route.fulfill(json=dict(body,picks=[],ms=1,info=dict(model_id='stub',steps=160)))
        if url.path.startswith('/api/teach'):
            data,mime = self.room.read(url.path,parse_qs(url.query))
            if mime=='image/png':
                self.images.append(url.query)
                return route.fulfill(body=data,content_type=mime)
            return route.fulfill(json=data)
        return route.fulfill(json={})

    def click(self,x):
        rect = self.page.locator('#canvas').bounding_box()
        self.page.mouse.click(rect['x']+rect['width']/2+x,rect['y']+rect['height']/2)

    def test_measure_on_test_image_without_labelling_it(self):
        page = self.page
        self.hold = False
        self.click(0)
        page.wait_for_function("!document.querySelector('#undo').disabled")
        page.select_option('#field','2')
        page.wait_for_function("!document.querySelector('#field-role').hidden")
        session = self.room.current
        marks = session.marks.copy()
        self.assertEqual([m['field'] for m in marks],[0])
        for button in ('positive','negative','undo'):
            self.assertTrue(page.is_disabled('#'+button))
        self.assertTrue(page.is_enabled('#measure'))
        self.assertTrue(page.is_enabled('#diameter'))
        page.click('#measure')
        box = page.locator('#canvas').bounding_box()
        x,y = box['x']+box['width']/2,box['y']+box['height']/2
        page.mouse.move(x-45,y)
        page.mouse.down()
        page.mouse.move(x+45,y,steps=5)
        page.mouse.up()
        measured = float(page.input_value('#diameter'))
        self.assertGreater(measured,20)
        self.assertTrue(page.is_enabled('#apply-diameter'))
        self.assertEqual(len(self.edits),1)
        page.keyboard.press('Escape')
        self.assertEqual(page.input_value('#diameter'),'20')
        self.assertEqual(len(self.edits),1)
        page.fill('#diameter','1')
        self.assertTrue(page.is_disabled('#apply-diameter'))
        page.fill('#diameter',str(measured))
        page.keyboard.press('Enter')
        page.wait_for_function("window.lastEdit?.op==='diameter'")
        self.assertEqual(page.input_value('#field'),'2')
        self.assertEqual(session.source.diameter,measured)
        self.assertEqual(session.marks,marks)
        self.assertEqual(len(self.edits),2)
        page.click('#undo')
        page.wait_for_function("document.querySelector('#diameter').value==='20'")
        self.assertTrue(page.is_disabled('#undo'))
        page.click('#redo')
        page.wait_for_function("window.lastEdit?.op==='redo'")
        page.click('#measure')
        page.click('#default-diameter')
        self.assertEqual(page.input_value('#diameter'),'20')
        page.click('#cancel-diameter')
        self.assertEqual(float(page.input_value('#diameter')),measured)
        page.select_option('#field','0')
        page.wait_for_function("document.querySelector('#field-role').hidden")
        self.assertEqual(float(page.input_value('#diameter')),measured)
        self.assertEqual(session.marks,marks)
        self.assertEqual(self.errors,[])

    def test_navigation_while_saving(self):
        page = self.page
        for x in (-110,0,110):
            self.click(x)
        page.click('#next')
        page.wait_for_function("document.querySelector('#field').value==='1'")
        self.click(0)
        page.wait_for_function("document.querySelector('#status').textContent.includes('4 edits')")
        self.assertEqual(page.inner_text('#n-positive'),'4')
        self.assertEqual(len(self.edits),1)
        self.assertEqual(self.scores,[])
        self.assertTrue(page.is_disabled('#export'))
        self.assertTrue(page.is_disabled('#undo'))
        self.hold = False
        first = self.edits[0]
        first.fulfill(json=self.room.post('/api/teach/edit',first.request.post_data_json))
        page.wait_for_function("!document.querySelector('#export').disabled")
        session = self.room.current
        self.assertEqual([m['field'] for m in session.marks],[0,0,0,1])
        self.assertEqual([(s['version'],s['field']) for s in self.scores],[(session.version,1)])
        self.assertEqual(self.errors,[])

    def test_contrast_uses_current_and_prefetched_planes(self):
        page = self.page
        page.wait_for_function("performance.getEntriesByType('resource').some(r=>r.name.includes('prefetch=1'))")
        def change(gain):
            page.locator('#contrast').evaluate(
                "(e,gain)=>{e.value=gain; e.dispatchEvent(new Event('input'))}",gain)
            page.wait_for_function("document.querySelector('#display-controls').dataset.pending==='false'")
            page.evaluate("new Promise(done=>requestAnimationFrame(()=>requestAnimationFrame(done)))")
        before = page.locator('#canvas').screenshot()
        change(2)
        self.assertNotEqual(before,page.locator('#canvas').screenshot())
        page.click('#next')
        page.wait_for_function("document.querySelector('#field').value==='1'")
        change(.5)
        for i in (0,1):
            self.assertEqual(sum(parse_qs(q)['field']==[str(i)] for q in self.images),1)
        self.assertEqual(self.errors,[])

    def test_lost_reply_discards_dependent_edits_and_reloads_saved_revision(self):
        self.click(-110)
        self.click(110)
        self.page.wait_for_function("document.querySelector('#status').textContent.includes('2 edits')")
        first = self.edits[0]
        self.room.post('/api/teach/edit',first.request.post_data_json)
        first.abort()
        self.page.wait_for_function("document.querySelector('#message').textContent.includes('Save interrupted')")
        self.assertEqual(self.page.inner_text('#n-positive'),'1')
        self.assertEqual(len(self.edits),1)
        self.assertEqual(self.errors,[])

    def test_late_navigation_cannot_unlock_unverified_edits(self):
        page = self.page
        states,images = [],[]
        page.route('**/api/teach/state?*',states.append)
        page.route('**/api/teach/image?*field=2*',images.append)
        with page.expect_request('**/api/teach/edit'):
            self.click(0)
        with page.expect_request('**/api/teach/image?*field=2*'):
            page.select_option('#field','2')
        with page.expect_request('**/api/teach/state?*'):
            self.edits[0].abort()
        with page.expect_response('**/api/teach/image?*field=2*'):
            self.respond(images[0])
        states[0].abort()
        page.wait_for_function("document.querySelector('#message').textContent.includes('Reload before continuing')")
        self.assertTrue(page.locator('#workspace').evaluate('el=>el.inert'))
        self.assertEqual(page.input_value('#field'),'0')
        self.assertEqual(self.errors,[])
