# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise both model transfer handlers over private socket pairs."""
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
import socket
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
from urllib.parse import urlencode

from filament_session import FilamentSession
import model_http
from sample_app import SampleHandler
from teach_app import Handler
from teach_session import TeachingSession


class ModelTransferHTTP(unittest.TestCase):
    def setUp(self):
        self.worker = self.enterContext(ThreadPoolExecutor(1))
        self.http = self.enterContext(ThreadPoolExecutor(1))
        self.library = Mock()
        self.key = '1a'*32
        self.payload = bytes(range(256))*2048
        self.row = dict(name='Saved model',id=self.key)
        self.library.export_model.return_value = self.payload
        self.library.import_model.return_value = dict(model=self.row,model_library=[self.row],
                                                       duplicate=False,renamed=False)
        self.export = dict(mode='particle',sample='Specimen + α',version=71,model_id=self.key)
        self.particle = SimpleNamespace(source=SimpleNamespace(name=self.export['sample']),
                                        version=71,library=self.library)
        self.particle.check = TeachingSession.check.__get__(self.particle)
        self.sample = object()
        self.hub = SimpleNamespace(sample=self.sample,filaments=None,busy=False,training=lambda:False)
        self.room = SimpleNamespace(owner=self.sample,current=self.particle)
        self.server = SimpleNamespace(server_port=18182,pool=self.worker,teaching=self.room)

    def post(self,handler,request=None,*,file=None,extra='',status=200,**headers):
        sending = file is not None
        req = self.export if request is None else request
        if sending:
            path = model_http.IMPORT+'?'+urlencode({k:v for k,v in req.items() if k!='model_id'})
            data = file
        else:
            path = model_http.EXPORT
            data = json.dumps(req).encode()
        h = {'Origin':'http://127.0.0.1:18182',
             'Content-Type':'application/octet-stream' if sending else 'application/json'}
        h.update(headers)
        client,peer = socket.socketpair()
        with client,peer:
            client.settimeout(5)
            peer.settimeout(5)
            conn = HTTPConnection('127.0.0.1',self.server.server_port)
            conn.sock = client
            serving = self.http.submit(handler,peer,('127.0.0.1',0),self.server)
            conn.request('POST',path+extra,data,h)
            client.shutdown(socket.SHUT_WR)
            with conn.getresponse() as response:
                body = response.read()
                serving.result(timeout=5)
                self.assertEqual(response.status,status,body[:200])
                self.assertEqual(response.headers['Cache-Control'],'no-store')
                if sending or status!=200:
                    self.assertEqual(response.headers.get_content_type(),'application/json')
                    result = json.loads(body)
                    if status!=200:
                        self.assertEqual(set(result),{'error'})
                    return result
                self.assertEqual(response.headers.get_content_type(),'application/octet-stream')
                self.assertEqual(response.headers.get_content_disposition(),'attachment')
                self.assertTrue(response.headers.get_filename().endswith('.safetensors'))
                self.assertEqual(body,self.payload)

    def roundtrip(self,handler,req):
        self.post(handler,req)
        self.library.export_model.assert_called_once_with(req['mode'],self.key)
        result = self.post(handler,req,file=self.payload)
        self.library.import_model.assert_called_once_with(req['mode'],self.payload)
        self.assertEqual(result,self.library.import_model.return_value)
        self.library.reset_mock()

    def test_particle_transfer_connected_and_standalone(self):
        self.roundtrip(Handler,self.export)
        self.server.hub = self.hub
        self.roundtrip(SampleHandler,self.export)
        self.assertIs(self.room.current,self.particle)
        self.assertEqual(self.particle.version,71)

    def test_active_filament_or_comparison_view(self):
        self.server.hub = self.hub
        session = SimpleNamespace(version=72,config=dict(sample='Helix'),fit_methods=['yolo'],
                                  busy=False,library=self.library)
        session.check = FilamentSession.check.__get__(session)
        self.hub.filaments = session
        req = dict(self.export,mode='filament',version=72,sample='Helix')
        self.roundtrip(SampleHandler,req)
        self.post(SampleHandler,self.export,status=400)
        self.post(SampleHandler,dict(req,sample='Other'),file=b'abc',status=400)
        session.busy = True
        self.post(SampleHandler,req,status=400)
        session.busy = False
        self.assertFalse(self.library.mock_calls)
        self.server.filaments = session
        self.hub.filaments = None
        session.config = {}
        self.roundtrip(SampleHandler,dict(req,sample=''))

    def test_stale_requests_do_not_switch_samples_or_touch_library(self):
        self.server.hub = self.hub
        for change in (dict(sample='Other'),dict(version=70),dict(version=True),
                       dict(mode='filament'),dict(mode='other')):
            for file in (None,b'abc'):
                self.post(SampleHandler,dict(self.export,**change),file=file,status=400)
        self.hub.busy = True
        self.post(SampleHandler,status=400)
        self.hub.busy = False
        self.hub.sample = object()
        self.post(SampleHandler,file=b'abc',status=400)
        self.assertIs(self.room.current,self.particle)
        self.assertFalse(self.library.mock_calls)

    def test_origin_format_size_and_file_boundaries(self):
        for handler in (Handler,SampleHandler):
            for file in (None,b'123'):
                self.post(handler,file=file,Origin='http://localhost:18182',status=403)
                self.post(handler,file=file,status=415,**{'Content-Type':'text/plain'})
                self.post(handler,file=file,status=413,**{'Content-Length':str(model_http.MAX_MODEL_BYTES+1)})
            self.post(handler,file=b'',status=400)
            self.post(handler,file=b'abc',extra='&mode=particle',status=400)
            self.post(handler,file=b'abc',status=400,**{'Content-Length':'4'})
            self.post(handler,dict(self.export,model_id='../bad'),status=400)
        self.assertFalse(self.library.mock_calls)

    def test_safe_transfer_errors(self):
        self.library.import_model.side_effect = ValueError('Incorrect model type.')
        error = self.post(Handler,file=b'abc',status=400)
        self.assertEqual(error,dict(error='Incorrect model type.'))
        self.library.export_model.side_effect = OSError('private/path')
        self.assertNotIn('private/path',self.post(Handler,status=500)['error'])
