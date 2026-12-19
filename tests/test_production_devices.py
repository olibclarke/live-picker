# SPDX-License-Identifier: AGPL-3.0-only
"""CUDA and CryoSPARC numbering, missing hardware and launch-time validation."""
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import patch

import gpu_scheduler
import production_devices as gpu
from sample_hub import Hub
from teach_session import _YoloTask


def row(i, name, bus):
    return dict(id=i, name=name, bus_id=f"0000:{bus:02x}:00")


class DeviceTests(unittest.TestCase):
    def setUp(self):
        # CUDA mask puts worker GPU 2 first. Worker 1 is a display GPU, while
        # worker 3 is an excluded compute GPU identical to the allowed ones.
        self.cards = [gpu.Card(i,name,(0,bus,0,0)) for i,(name,bus) in enumerate(
            [('Compute',8),('Display',5),('Compute',1),('Compute',4)])]
        self.rows = [row(0,'Compute',1),row(1,'Display',5),row(2,'Compute',8),row(3,'Compute',4)]
        self.slots = [0,2]
        self.node = Obj(hostname=socket.gethostname(),config=Obj(type='node',gpus=self.rows,
                        resource_slots=Obj(GPU=self.slots)))
        self.client = Obj(get_targets=lambda:[self.node])
        self.info = object()
        self.enterContext(patch.object(gpu,'_visible',return_value=self.cards))
        self.connect = self.enterContext(patch.object(gpu.cs_bridge,'client',return_value=(self.client,'5.1')))
        root = self.enterContext(TemporaryDirectory())
        self.hub = Hub(Path(root),device='cuda',connected=True,instance_info=self.info)
        self.addCleanup(self.hub.jobs.shutdown)

    def test_order_and_revalidation(self):
        view = self.hub.handle({'action':'production_gpus'})
        self.assertEqual([g['id'] for g in view['gpus']], [0,2])
        self.assertIn('CS GPU 2',view['gpus'][0]['label'])
        self.assertNotIn('Display',str(view))
        self.connect.assert_called_once_with(self.info)
        def select(ids=None):
            return [c.device for c in gpu.select('cuda',True,self.info,ids)]
        self.assertEqual(select(),['cuda:0'])
        self.assertEqual(select([2,0]),['cuda:2','cuda:0'])
        for ids in ([1],[3],[2,3],[False],[0,0],[],['0'],2,[-1],{}):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                select(ids)
        self.slots.remove(2)
        self.assertEqual(select(),['cuda:2'])
        with self.assertRaisesRegex(ValueError,'permitted'):
            select([0,2])
        self.slots.clear()
        with self.assertRaises(ValueError):
            select()

    def test_interactive_selection_and_dual_source_permissions(self):
        self.slots.remove(2)  # first CUDA card is excluded, as is the display card
        self.assertEqual(self.hub.interactive_device(), 'cuda:2')
        self.slots.clear()
        with self.assertRaisesRegex(ValueError,'No permitted GPUs'):
            self.hub.interactive_device()
        self.hub.sample = Obj(manifest={'bridge':'relion'})
        self.connect.reset_mock()
        self.assertEqual(self.hub.interactive_device(self.hub.sample.manifest),'cuda:0')
        offered = self.hub.handle(dict(action='production_gpus'))['gpus']
        self.assertEqual([r['id'] for r in offered],[0,1,2,3])
        self.connect.assert_not_called()

    def test_resume_uses_physical_key_and_refuses_replaced_gpu(self):
        self.cards[:] = [gpu.Card(c.id,c.name,c.pci,uuid=f'test-{c.id}') for c in self.cards]
        saved = [c.key for c in gpu.select('cuda',True,self.info,[0,2])]
        self.cards[:] = [gpu.Card(i,c.name,c.pci,uuid=c.uuid)
                         for i,c in enumerate([self.cards[2],self.cards[1],self.cards[0]])]
        self.assertEqual([c.id for c in gpu.select('cuda',True,self.info,saved=saved)], [2,0])
        self.cards[0]=gpu.Card(0,self.cards[0].name,self.cards[0].pci,uuid='replacement')
        for device,keys in [('cuda',saved),('cpu',saved),('cuda',[]),('cuda',[saved[0]]*2)]:
            with self.subTest(device=device,keys=keys), self.assertRaisesRegex(ValueError,'Resume'):
                gpu.select(device,True,self.info,saved=keys)

    def test_unverified_registration_is_never_a_fallback_to_cuda_zero(self):
        for targets in ([], [self.node,self.node], [dict(hostname='other.invalid',config=self.node.config)]):
            with self.assertRaises(ValueError):
                gpu._restricted(self.cards,targets)
        self.connect.side_effect = RuntimeError('private SDK info')
        with self.assertRaisesRegex(ValueError,'permissions') as caught:
            gpu.select('cuda',True,self.info)
        self.assertNotIn('private',str(caught.exception))
        self.assertEqual(gpu.select('cuda',False,None,[3]),self.cards[3:])
        self.assertEqual(gpu.select('cpu',True,None),[])
        with self.assertRaises(ValueError):
            gpu.select('cpu',True,None,[0])

    def test_ambiguous_pci_or_changed_card(self):
        self.rows[2]['bus_id'] = self.rows[1]['bus_id']
        with self.assertRaises(ValueError):
            gpu.select('cuda',True,self.info)
        self.rows[2]['bus_id'] = '0000:08:00'
        self.rows[2]['name'] = 'Other'
        with self.assertRaises(ValueError):
            gpu.select('cuda',True,self.info)

    def test_worker_must_be_locally_trusted(self):
        self.node.worker_bin_path='/untrusted/bin/cryosparcw'
        self.node.config.gpus=[dict(id=r['id'],name=r['name']) for r in self.rows]
        with (patch.dict(gpu.os.environ,LIVE_PICKER_CS_WORKER='/trusted/bin/cryosparcw'),
              patch.object(gpu.subprocess,'run') as run):
            with self.assertRaisesRegex(ValueError,'LIVE_PICKER_CS_WORKER'):
                gpu.select('cuda',True,self.info)
            run.assert_not_called()
            self.node.worker_bin_path='/trusted/bin/cryosparcw'
            run.return_value.stdout=gpu.json.dumps(dict(gpu_info=self.rows))
            self.assertEqual([c.slot for c in gpu.inventory('cuda',True,self.info)],[2,0])
            self.assertNotIn('CUDA_VISIBLE_DEVICES',run.call_args.kwargs['env'])

    def test_without_worker_only_fully_enabled_model_groups(self):
        self.node.config.gpus=[dict(id=r['id'],name=r['name']) for r in self.rows]
        with (patch.object(gpu,'_worker_rows',return_value=None),
              patch.object(gpu.subprocess,'run',return_value=Obj(stdout='Compute\nCompute\nDisplay\nCompute\n')) as run):
            with self.assertRaisesRegex(ValueError,'LIVE_PICKER_CS_WORKER'):
                gpu.select('cuda',True,self.info)
            self.slots.append(3)
            self.assertEqual([c.id for c in gpu.inventory('cuda',True,self.info)],[0,2,3])
            run.return_value.stdout+='Compute\n'
            with self.assertRaises(ValueError):
                gpu.select('cuda',True,self.info)

    def test_interactive_slot_and_current_device_follow_the_approved_gpu(self):
        self.slots.remove(2)
        device = self.hub.interactive_device()
        def score(*args,**kwargs):
            binding.return_value.__enter__.assert_called_once()
            binding.return_value.__exit__.assert_not_called()
            if gpu.os.environ.get('LIVE_PICKER_GPU_QUEUE'):
                self.assertIsNone(gpu_scheduler.status()['active'])
                self.assertEqual(gpu_scheduler.status(directory=Path(queue)/'cuda-2')['active'],'interactive')
        worker = Obj(device=device,score=score)
        task = _YoloTask(worker,(None,None,0,20,None),1,0,{},[],[],{})
        for queue in ('',self.enterContext(TemporaryDirectory())):
            with (patch.dict(gpu.os.environ,LIVE_PICKER_GPU_QUEUE=queue),
                  patch.object(gpu.torch.cuda,'device') as binding,
                  patch.object(gpu.torch.cuda,'is_initialized',return_value=False)):
                task.run()
                binding.assert_called_once_with(gpu.torch.device('cuda:2'))
                binding.return_value.__exit__.assert_called_once()

    def test_separate_queues_retain_interactive_priority_on_zero(self):
        with (TemporaryDirectory() as tmp, patch.dict(gpu.os.environ,LIVE_PICKER_GPU_QUEUE=tmp),
              patch.object(gpu.torch.cuda,'device'),patch.object(gpu.torch.cuda,'is_initialized',return_value=False)):
            with gpu_scheduler.slot('production',device='cuda:1'):
                self.assertEqual(gpu_scheduler.status(directory=Path(tmp)/'cuda-1')['active'],'production')
                self.assertIsNone(gpu_scheduler.status()['active'])
            with gpu_scheduler.slot('production',device='cuda:0'):
                self.assertEqual(gpu_scheduler.status()['active'],'production')
