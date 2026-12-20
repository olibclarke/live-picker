# SPDX-License-Identifier: AGPL-3.0-only
"""Core ML export for the local, single-species YOLO11n worker.

Keep the graph in the worker. Each new checkpoint gets its own complete package,
including freshly folded batch normalization parameters and a new weight file.
"""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MethodType

import numpy as np
import torch
from torch import nn

import teach_yolo

BATCH = 8


def _attention(layer, x):
    """Equivalent to Ultralytics Attention.forward for the fixed YOLO11n block."""
    b, c, h, w = x.shape
    qkv = layer.qkv(x)
    q, k, v = qkv.view(b, 2, 128, h*w).split((32, 32, 64), dim=2)
    p = ((q.transpose(-2, -1) @ k) * layer.scale).softmax(-1)
    attended = (v @ p.transpose(-2, -1)).view(b, c, h, w)
    # Core ML can scramble the batch dimension of the strided v.reshape
    # feeding the depthwise convolution. Slice each head's value channels.
    values = torch.cat((qkv[:, 64:128], qkv[:, 192:256]), dim=1)
    return layer.proj(attended + layer.pe(values))


class _Detector(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        attn = net.model[10].m[0].attn
        if (attn.num_heads, attn.key_dim, attn.head_dim) != (2, 32, 64) or teach_yolo.SIDE != 320:
            raise ValueError('Unexpected YOLO11n architecture for Core ML.')
        attn.forward = MethodType(_attention, attn)

    def forward(self, x):
        return self.net(x)[0]


def _convert(net):
    import coremltools as ct

    module = _Detector(net).eval()
    tiles = torch.zeros(BATCH, 3, 320, 320)
    # Execution order differs from module declaration order in the detector head.
    order = []
    hooks = [m.register_forward_hook(lambda m, args, out, name=k: order.append(name))
             for k, m in net.named_modules() if isinstance(m, nn.Conv2d)]
    try:
        module(tiles)  # Materialize the head's anchors before tracing.
    finally:
        for hook in hooks:
            hook.remove()
    graph = torch.jit.trace(module, tiles, check_trace=False, strict=False)
    model = ct.convert(graph, convert_to='mlprogram', compute_precision=ct.precision.FLOAT16,
                       minimum_deployment_target=ct.target.macOS14, skip_model_load=True,
                       inputs=[ct.TensorType(name='tiles', shape=tiles.shape)],
                       outputs=[ct.TensorType(name='out')])
    return model, order


def _fold(state, key, eps):
    weight = state[key + '.weight']
    bias = state.get(key + '.bias')
    bn = key.removesuffix('.conv') + '.bn'
    if key.endswith('.conv') and bn in eps:
        if bias is not None:
            raise ValueError('Unexpected bias before batch normalization.')
        scale = state[bn+'.weight'] / np.sqrt(state[bn+'.running_var'] + eps[bn])
        weight = weight * scale[:, None, None, None]
        bias = scale * (-state[bn+'.running_mean']) + state[bn+'.bias']
    return {'weight': weight, 'bias': bias} if bias is not None else {'weight': weight}


class _Template:
    """Use the converter's own FP16 blob format only after an exact round trip."""
    def __init__(self, model, order, net):
        from coremltools.libmilstoragepython import _BlobStorageReader

        self.spec = model.get_spec()
        main = self.spec.mlProgram.functions['main']
        ops = main.block_specializations[main.opset].operations
        self.constants = {o.outputs[0].name: o.attributes['val'] for o in ops if o.type == 'const'}
        self.eps = {k: np.float32(m.eps) for k, m in net.named_modules() if isinstance(m, nn.BatchNorm2d)}
        self.bindings = {}
        for key, op in zip(order, (o for o in ops if o.type == 'conv'), strict=True):
            self.bindings[key] = {k: op.inputs[k].arguments[0].name
                                  for k in ('weight', 'bias') if k in op.inputs}
        # Reject deduplicated parameters. Equal values can diverge on the next fit.
        dynamic = {v for pair in self.bindings.values() for v in pair.values()}
        uses = Counter(arg.name for op in ops for src in op.inputs.values() for arg in src.arguments)
        if len(self.bindings) != 88 or len(dynamic) != 175 or any(uses[k] != 1 for k in dynamic):
            raise ValueError('Core ML graph has shared or missing parameters.')
        self.blobs = sorted((v.blobFileValue.offset, k) for k, v in self.constants.items()
                            if v.HasField('blobFileValue'))
        # The only external constants outside the convolutions are the anchor grid
        # and strides for the fixed 320-pixel tiles.
        original = Path(model.weights_dir) / 'weight.bin'
        reader = _BlobStorageReader(str(original))
        self.static = {k: reader.read_fp16_data(off).copy() for off, k in self.blobs if k not in dynamic}
        if len(self.static) != 2:
            raise ValueError('Unexpected static Core ML weights.')
        with TemporaryDirectory() as tmp:
            self._write(net.state_dict(), tmp)
            if (self.spec != model.get_spec() or
                    (Path(tmp)/'weight.bin').read_bytes() != original.read_bytes()):
                raise ValueError('Core ML template differs from the converted model.')

    def _write(self, state, folder):
        from coremltools.libmilstoragepython import _BlobStorageWriter

        arrays = {k: v.detach().numpy() for k, v in state.items()}
        blobs = self.static.copy()
        for key, binding in self.bindings.items():
            params = _fold(arrays, key, self.eps)
            if params.keys() != binding.keys():
                raise ValueError('Unexpected folded parameters.')
            for param, name in binding.items():
                value = self.constants[name]
                data = np.ascontiguousarray(params[param], dtype=np.float16)
                if not np.isfinite(data).all():
                    raise ValueError('Nonfinite Core ML weights.')
                if value.HasField('blobFileValue'):
                    blobs[name] = data.reshape(-1).view(np.uint16)
                else:
                    value.immediateValue.tensor.bytes.values = data.tobytes()
        writer = _BlobStorageWriter(str(Path(folder)/'weight.bin'))
        for offset, name in self.blobs:
            if writer.write_fp16_data(blobs[name]) != offset:
                raise ValueError('Unexpected Core ML weight layout.')
        del writer  # Close the file before saving the package.

    def save(self, state, path):
        import coremltools as ct

        with TemporaryDirectory(dir=path.parent) as tmp:
            self._write(state, tmp)
            ct.utils.save_spec(self.spec, str(path), weights_dir=tmp)


class Exporter:
    """One per worker. No Core ML dependency until the first export."""
    def __init__(self):
        self._template = None
        self._layout = None

    @staticmethod
    def _signature(state):
        return {k: (v.shape, v.dtype, v.device.type) for k, v in state.items()}

    def save(self, state_dict, path: Path):
        path = Path(path)
        if path.suffix != '.mlpackage' or path.exists():
            raise ValueError('Choose a new Core ML package path.')
        net = None
        if self._layout is None:
            net = teach_yolo.make_empty('cpu')
            self._layout = self._signature(net.state_dict())
        if self._signature(state_dict) != self._layout:
            raise ValueError('Core ML requires the standard single-species YOLO11n weights on CPU.')
        # Stage both paths separately. A converter version with a different blob
        # format can always use a complete conversion without reusing partial files.
        with TemporaryDirectory(dir=path.parent) as tmp:
            if self._template is not None:
                candidate = Path(tmp)/'updated.mlpackage'
                try:
                    self._template.save(state_dict, candidate)
                except Exception:
                    self._template = None
                else:
                    candidate.rename(path)
                    return
            if net is None:
                net = teach_yolo.make_empty('cpu')
            net.load_state_dict(state_dict, strict=True)
            model, order = _convert(net)
            candidate = Path(tmp)/'fresh.mlpackage'
            model.save(str(candidate))
            try:
                self._template = _Template(model, order, net)
            except Exception:
                # The fast path uses optional, version-specific Core ML helpers.
                self._template = None
            candidate.rename(path)
