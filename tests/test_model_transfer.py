# SPDX-License-Identifier: AGPL-3.0-only
"""SafeTensors exchange between independent picker installations."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import filament_yolo as filament
from model_library import ModelLibrary, MAX_MODEL_BYTES
from teach_yolo import state_id, weights_id


def parts(data):
    end = 8+int.from_bytes(data[:8],'little')
    return json.loads(data[8:end]),data[end:]


def repack(header, body):
    blob = json.dumps(header,sort_keys=True,separators=(',',':')).encode()
    blob += b' '*(-len(blob)%8)
    return len(blob).to_bytes(8,'little')+blob+body


class ModelTransferTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.source = ModelLibrary(self.root/'left'/'.models')
        self.target = ModelLibrary(self.root/'right'/'.models')
        self.enterContext(patch.object(filament,'weight_path',return_value=self.root/'absent.npz'))
        self.net = filament.create('cpu')
        self.meta = dict(source='unpublished_sample',input_kind='denoised',diameter_A=55.25)
        self.row = self.source.save('filament','Protein β',self.net,**self.meta)
        self.data = self.source.export_model('filament',self.row['id'])

    def test_independent_roots_and_metadata_allowlist(self):
        header,_ = parts(self.data)
        meta = header.pop('__metadata__')
        self.assertEqual(set(header), set(self.net.state_dict()))
        self.assertEqual(set(meta),{'id','format','name','input','mode','recipe','diameter_A','checksum'})
        self.assertNotIn(b'unpublished_sample',self.data)
        self.assertNotIn(str(self.root).encode(),self.data)
        self.source.root.rename(self.root/'offline')
        result = self.target.import_model('filament',self.data)
        row = result['model']
        self.assertEqual(row['source'],'Imported')
        self.assertFalse(result['duplicate'] or result['renamed'])
        for k in ('name','id','mode','recipe','input','diameter_A'):
            self.assertEqual(row[k],self.row[k])
        self.assertEqual(result['model_library'],[row])
        restored = self.target.load('filament',row['id'],filament.create('cpu'))
        self.assertEqual(state_id(restored),state_id(self.net))
        self.assertEqual(self.target.export_model('filament',row['id']),self.data)
        self.target.rename('filament',row['id'],'Local label')
        again = self.target.import_model('filament',self.data)
        self.assertTrue(again['duplicate'])
        self.assertEqual(again['model']['name'],'Local label')
        self.assertEqual(len(again['model_library']),1)

    def test_optional_official_reader(self):
        try:
            from safetensors import safe_open
        except ImportError:
            self.skipTest('Third-party reader is optional')
        path = self.root/'test.safetensors'
        path.write_bytes(self.data)
        with safe_open(str(path),framework='pt',device='cpu') as f:
            self.assertEqual(f.metadata()['id'],self.row['id'])
            self.assertEqual(weights_id({k:f.get_tensor(k) for k in f.keys()}),self.row['id'])

    def test_legacy_and_projected_particle_exchange(self):
        self.enterContext(patch('teach_yolo.make_empty',side_effect=lambda device:torch.nn.Linear(2,3)))
        net = torch.nn.Linear(2,3)
        legacy_id = state_id(net)
        for projected in (False,True):
            if projected:
                net.register_buffer('rejection_projection',torch.linspace(-1.,1.,65*449,dtype=torch.float32).reshape(65,449))
            row = self.source.save('particle','Projected' if projected else 'Original',net,**self.meta)
            self.assertEqual(row['id'] != legacy_id,projected)
            data = self.source.export_model('particle',row['id'])
            header,body = parts(data)
            self.assertEqual('rejection_projection' in header,projected)
            result = self.target.import_model('particle',data)
            self.assertEqual(result['model']['id'],row['id'])
            self.assertTrue(self.target.import_model('particle',data)['duplicate'])
            self.assertEqual(self.target.export_model('particle',row['id']),data)
        spec = header['rejection_projection']
        self.assertEqual((spec['dtype'],spec['shape']),('F32',[65,449]))
        for update in (dict(shape=[448]),dict(shape=[1,449]),dict(dtype='I32')):
            bad = repack({**header,'rejection_projection':{**spec,**update}},body)
            self.assertRaisesRegex(ValueError,'architecture',self.target.import_model,'particle',bad)
        offset = spec['data_offsets'][0]
        bad = body[:offset]+np.float32(np.inf).tobytes()+body[offset+4:]
        self.assertRaisesRegex(ValueError,'Nonfinite',self.target.import_model,'particle',repack(header,bad))
        filament_header,body = parts(self.data)
        bad = repack({**filament_header,'rejection_projection':spec},body)
        self.assertRaisesRegex(ValueError,'particle model',self.target.import_model,'filament',bad)

    def test_non_destructive_name_collisions(self):
        title = 'R'*64
        key = self.row['id']
        self.source.rename('filament',key,title)
        self.target.save('filament',title.lower(),filament.create('cpu',seed=12),**self.meta)
        self.target.save('filament','R'*60+' (2)',filament.create('cpu',seed=19),**self.meta)
        result = self.target.import_model('filament',self.source.export_model('filament',key))
        self.assertTrue(result['renamed'])
        self.assertEqual(result['model']['name'],'R'*60+' (3)')
        self.assertEqual(len(result['model_library']),3)

    def test_rejects_malformed_files_without_writes(self):
        raw = self.data
        self.assertRaisesRegex(ValueError,'filament',self.target.import_model,'particle',raw)
        bad = [b'',b'not a model',raw[:90],raw[:-8],raw+b'trailing',b'0'*(MAX_MODEL_BYTES+1),
               raw[:-1]+bytes([raw[-1]^1]),raw.replace(b'denoised',b'original',1),
               (2**63).to_bytes(8,'little')+raw[8:]]
        h,body = parts(raw)
        key = next(k for k in h if k!='__metadata__')
        for update in (dict(shape=[2**60]),dict(dtype='I8'),dict(data_offsets=[-1,2])):
            bad.append(repack({**h,key:{**h[key],**update}},body))
        bad.append(repack({**h,'unexpected':{}},body))
        bad.append(repack({**h,'__metadata__':None},body))
        for change in (dict(name='two\nlines'),dict(source='unexpected'),dict(diameter_A='nan'),
                       dict(input='movie'),dict(recipe='old'),dict(format='future'),dict(id='../path')):
            meta = {**h['__metadata__'],**change}
            del meta['checksum']
            meta['checksum']=sha256(json.dumps(meta,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            bad.append(repack({**h,'__metadata__':meta},body))
        for i,invalid in enumerate(bad):
            with self.subTest(i=i):
                self.assertRaises(ValueError,self.target.import_model,'filament',invalid)
                self.assertFalse(self.target.root.exists())

    def test_nonfinite_weight_never_installed(self):
        header,body = parts(self.data)
        key = next(k for k in header if k!='__metadata__' and header[k]['dtype']=='F32')
        offset = header[key]['data_offsets'][0]
        bad = body[:offset]+np.float32(np.nan).tobytes()+body[offset+4:]
        self.assertRaisesRegex(ValueError,'Nonfinite',self.target.import_model,'filament',repack(header,bad))
        self.assertFalse(self.target.root.exists())
