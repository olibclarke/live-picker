# SPDX-License-Identifier: AGPL-3.0-only
"""Resolve interactive and production devices against current local permissions."""
from collections import Counter
import ctypes
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess

import torch

import cs_bridge


@dataclass(frozen=True)
class MetalDevice:
    """One local MPS device. Its UI id is never a CUDA or CryoSPARC slot."""
    id: int = 0
    name: str = 'Apple GPU'
    label: str = 'Apple GPU · Metal (MPS)'
    device: str = 'mps'

    @property
    def key(self):
        return sha256(json.dumps(('mps', socket.gethostname())).encode()).hexdigest()


@dataclass(frozen=True)
class Card:
    id: int  # Visible CUDA ordinal, never a scheduler or nvidia-smi index
    name: str
    pci: tuple
    slot: int | None = None
    uuid: str | None = None

    @property
    def device(self):
        return f'cuda:{self.id}'

    @property
    def label(self):
        number = f'CS GPU {self.slot}' if self.slot is not None else f'CUDA {self.id}'
        return f"{number} · {self.name.removeprefix('NVIDIA ')}"

    @property
    def key(self):
        # Never bind a checkpoint to a CUDA ordinal or expose a hardware UUID
        # in the web UI. Old drivers may have only host-local PCI identity.
        physical = self.uuid or (socket.gethostname(), self.pci, _model(self.name))
        return sha256(json.dumps(physical).encode()).hexdigest()


def _pci(text):
    m = re.fullmatch(r'([\da-f]{1,8}):([\da-f]{1,2}):([\da-f]{1,2})(?:\.([0-7]))?',
                     str(text).strip().lower())
    if not m:
        raise ValueError('Invalid GPU PCI address.')
    return tuple(int(part, 16) for part in m.groups() if part is not None)


def _model(name):
    return ' '.join(str(name).lower().split()).removeprefix('nvidia ')


def _visible():
    """Query the same CUDA driver, mask and device order used by PyTorch."""
    driver = ctypes.CDLL('libcuda.so.1')
    def check(status):
        if status:
            raise ValueError('CUDA device discovery failed.')
    count = ctypes.c_int()
    check(driver.cuInit(0))
    check(driver.cuDeviceGetCount(ctypes.byref(count)))
    if count.value != torch.cuda.device_count():
        raise ValueError('CUDA visibility changed. Restart the picker.')
    cards = []
    get_uuid = getattr(driver, 'cuDeviceGetUuid_v2', None) or getattr(driver, 'cuDeviceGetUuid', None)
    for i in range(count.value):
        device = ctypes.c_int()
        bus = ctypes.create_string_buffer(32)
        name = ctypes.create_string_buffer(256)
        check(driver.cuDeviceGet(ctypes.byref(device), i))
        check(driver.cuDeviceGetPCIBusId(bus, len(bus), device))
        check(driver.cuDeviceGetName(name, len(name), device))
        uuid = None
        if get_uuid:
            out = ctypes.create_string_buffer(16)
            check(get_uuid(out, device))
            uuid = out.raw.hex()
        cards.append(Card(i, name.value.decode(), _pci(bus.value.decode()), uuid=uuid))
    if len({c.pci for c in cards}) != len(cards) or len({c.key for c in cards}) != len(cards):
        raise ValueError('GPU devices share a PCI address. Use distinct physical GPUs.')
    return cards


def _field(obj, key):
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _worker_rows(target):
    # A server-supplied path is data, never an executable. The operator must
    # trust the local tool independently via their PATH or explicit setting.
    tool = os.environ.get('LIVE_PICKER_CS_WORKER') or shutil.which('cryosparcw')
    if not tool:
        return None
    registered = _field(target, 'worker_bin_path')
    if (not Path(tool).is_absolute() or not registered or
            Path(tool).resolve() != Path(registered).resolve()):
        raise ValueError('Check LIVE_PICKER_CS_WORKER against the registered local CryoSPARC worker.')
    env = {k:v for k,v in os.environ.items() if k in ('PATH','HOME','LANG','LC_ALL','LD_LIBRARY_PATH')}
    result = subprocess.run([tool,'info','--format','json','--gpu'], env=env, timeout=15,
                            capture_output=True, text=True, check=True)
    return json.loads(result.stdout)['gpu_info']


def _indexed(rows):
    result = {}
    for row in rows:
        i = _field(row,'id')
        if type(i) is not int or i < 0 or i in result or not _field(row,'name'):
            raise ValueError('Invalid CryoSPARC GPU registration.')
        result[i] = row
    return result


def _whole_models(cards, registered, slots):
    """With no bus IDs, only allow fully registered, fully enabled model groups."""
    result = subprocess.run(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],
                            capture_output=True, text=True, timeout=8, check=True)
    physical = Counter(_model(name) for name in result.stdout.splitlines() if name.strip())
    known = Counter(_model(_field(row,'name')) for row in registered.values())
    enabled = Counter(_model(_field(registered[i],'name')) for i in slots)
    if physical == known:
        safe = [c for c in cards if physical[_model(c.name)] == enabled[_model(c.name)] > 0]
        if safe:
            return safe
    raise ValueError('Cannot verify the enabled GPUs. Set LIVE_PICKER_CS_WORKER to the local cryosparcw path.')


def _restricted(cards, targets):
    hosts = {n.lower().rstrip('.') for n in (socket.gethostname(),socket.getfqdn()) if n}
    hosts |= {n.split('.')[0] for n in hosts}
    local = [t for t in targets if _field(_field(t,'config'),'type')=='node'
             and str(_field(t,'hostname') or '').lower().rstrip('.') in hosts]
    if len(local)!=1:
        raise ValueError('GPU picking requires exactly one local CryoSPARC worker matching this hostname.')
    config = _field(local[0],'config')
    slots = _field(_field(config,'resource_slots'),'GPU')
    registered = _indexed(_field(config,'gpus') or ())
    if (not isinstance(slots,(list,tuple)) or any(type(i) is not int or i not in registered for i in slots)
            or len(set(slots))!=len(slots)):
        raise ValueError('Invalid local CryoSPARC GPU slots.')
    if not slots:
        return []
    info = registered
    if not all(_field(info[i],'bus_id') for i in slots):
        rows = _worker_rows(local[0])
        if rows is None:
            return _whole_models(cards, registered, slots)
        info = _indexed(rows)
    permitted = []
    for i in slots:
        row = info.get(i)
        name = _model(_field(registered[i],'name'))
        if not row or _model(_field(row,'name'))!=name:
            raise ValueError('GPU hardware differs from the CryoSPARC registration.')
        bus = _pci(_field(row,'bus_id'))
        # Some CryoSPARC releases omit the PCI function. Check all slots,
        # including excluded ones, before trusting a shortened address.
        if sum(_pci(_field(r,'bus_id'))[:len(bus)]==bus for r in info.values())!=1:
            raise ValueError('Ambiguous CryoSPARC PCI address.')
        matches = [c for c in cards if c.pci[:len(bus)]==bus]
        if not matches:
            continue  # Outside CUDA_VISIBLE_DEVICES
        if len(matches)!=1 or _model(matches[0].name)!=name:
            raise ValueError('Cannot verify GPU identity against CryoSPARC.')
        c = matches[0]
        permitted.append(Card(c.id,c.name,c.pci,i,c.uuid))
    return sorted(permitted,key=lambda c:c.id)


def inventory(device, connected, instance_info):
    if torch.device(device).type == 'mps':
        from teach_yolo import device_error
        if connected:
            raise ValueError('CryoSPARC GPU runs require a registered CUDA worker.')
        if reason := device_error(device):
            raise ValueError(reason)
        return [MetalDevice()]
    if torch.device(device).type != 'cuda':
        return []
    try:
        cards = _visible()
    except (OSError,RuntimeError,AttributeError):
        raise ValueError('Could not verify CUDA devices on this workstation.') from None
    if connected:
        try:
            client,_ = cs_bridge.client(instance_info)
            targets = client.get_targets()
        except Exception:
            raise ValueError('Could not read CryoSPARC worker GPU slots. Check the connection and permissions.') from None
        try:
            cards = _restricted(cards, targets)
        except (TypeError,KeyError,OSError,subprocess.SubprocessError,json.JSONDecodeError):
            raise ValueError('Could not verify local CryoSPARC GPU identities. Check the worker configuration.') from None
    if not cards:
        raise ValueError('No permitted GPUs are visible. Check the worker GPU slots and CUDA_VISIBLE_DEVICES.')
    return cards


def choices(device, connected, instance_info):
    cards = inventory(device, connected, instance_info)
    return dict(gpus=[dict(id=c.id,name=c.name,label=c.label,key=c.key) for c in cards],
                message=('This picker uses the CPU.' if not cards else
                         'Only GPUs enabled on the local CryoSPARC worker are listed.' if connected else ''))


def validate(ids):
    if (not isinstance(ids,list) or not ids or any(type(i) is not int or i<0 for i in ids)
            or len(set(ids))!=len(ids)):
        raise ValueError('Select distinct GPUs from the available devices.')


def select(device, connected, instance_info, ids=None, *, saved=None):
    cards = inventory(device, connected, instance_info)
    if saved is not None:
        by_key = {c.key:c for c in cards}
        if (not isinstance(saved,list) or any(not isinstance(k,str) or k not in by_key for k in saved)
                or len(saved)!=len(set(saved)) or (not saved and cards)):
            raise ValueError('A saved device is no longer permitted or available. Choose devices again in Resume.')
        return [by_key[k] for k in saved]
    if ids is None:
        return cards[:1]
    validate(ids)
    by_id = {c.id:c for c in cards}
    if not all(i in by_id for i in ids):
        raise ValueError('A selected GPU is no longer permitted. Check GPU selection and try again.')
    return [by_id[i] for i in ids]
