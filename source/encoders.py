# SPDX-License-Identifier: AGPL-3.0-only
"""Interchangeable, centre-aligned encoders for live picking and label-budget trials.

Inputs use real_picker.binned_input. All logits are NHWC on the same stride-8
picker grid. Encoder caches are reusable until their backbone weights change.
"""
from pathlib import Path
import math
from model import ROOT
import torch
from model import load

ENCODERS = ("cnn", "dinov2", "dinov3")


class CNN:
    """A changing CNN must re-encode images each time its weights change."""
    def __init__(self, device):
        self.device = device

    def restore(self, path):
        self.model = load(path, self.device).to(memory_format=torch.channels_last).requires_grad_(False)

    def describe(self):
        return dict(architecture="Picker", frozen=False, cache_bytes=0)

    def cache(self, images):
        return images[1:]

    @torch.no_grad()
    def encode(self, images):
        return self.model.encoder(images).permute(0, 2, 3, 1)

    @torch.no_grad()
    def predict_batch(self, images):
        return self.model(images)[:, :1].permute(0, 2, 3, 1)

    predict = predict_batch


def make_encoder(name, *, weights=None, device="cpu"):
    device = torch.device(device)
    if name == "cnn":
        return CNN(device)
    if name not in ENCODERS:
        raise ValueError(f"Unknown picker encoder {name}")
    return FrozenEncoder(name, Path(weights or ROOT/"weights"), device)


# Public timm releases. Pin both the architecture and exact tensor bytes.
SPECS = {
    "dinov2": ("vit_small_patch14_dinov2.lvd142m", "4610ca143709d58a633b6397a74412c2c3842454",
               "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081", (5, 11), 14),
    "dinov3": ("convnext_tiny.dinov3_lvd1689m", "39c7bb32f83c11bbb13cb23058f8852a4dac88ed",
               "a7637753a2e85d709d1a5474e13382d39e7bc581a35868b477585c970f36847f", (1, 2, 3), 32),
}


def align_features(maps, padded_hw, output_hw):
    """Sample feature maps at picker pixel centres, without stretching padded edges."""
    from torch.nn import functional as F
    from model import STRIDE
    h, w = output_hw
    ref = maps[0]
    y, x = [2*(torch.arange(n, device=ref.device, dtype=ref.dtype)+.5)*STRIDE/size-1
            for n, size in zip((h,w), padded_hw)]
    gy, gx = torch.meshgrid(y, x, indexing="ij")
    grid = torch.stack((gx, gy), dim=-1).expand(len(ref), -1, -1, -1)
    aligned = [F.grid_sample(t, grid, align_corners=False, padding_mode="border") for t in maps]
    return torch.cat(aligned, 1).permute(0,2,3,1).contiguous()


def ridge_head(features, labels, penalty=.1):
    """Ridge regression on soft centre heatmaps with an unpenalised intercept.

    Gather only labelled training cells. Multiple views share the same original
    frame. Weight by label mass so repeating a view cannot change regularisation.
    """
    target, positive, negative = labels[0]
    weight = positive*(1+3*target)+.35*negative
    active = weight > 0
    if labels.shape != (1,3,*features.shape[1:3]) or not positive.any() or not math.isfinite(penalty) or penalty <= 0:
        raise ValueError("Need a marked training centre, aligned grids and positive regularisation")
    count, _, _, dim = features.shape
    design = features[:,active].reshape(-1,dim)
    y = target[active].repeat(count)
    w = weight[active].repeat(count)
    return solve_head(design, y, w, penalty)


def solve_head(design, y, w, penalty=.1):
    w = w / w.sum()
    xbar = w @ design
    ybar = w @ y
    design = design - xbar
    weighted = design.T * w
    gram = weighted @ design
    gram.diagonal().add_(penalty)
    rhs = weighted @ (y-ybar)
    beta = torch.linalg.solve(gram, rhs)
    return beta, ybar-xbar@beta


class FrozenEncoder:
    """A fixed timm backbone, training-field scaler and replaceable linear head."""
    def __init__(self, name, weights, device):
        from hashlib import sha256
        model, self.revision, self.digest, self.layers, self.multiple = SPECS[name]
        path = weights/(model+".safetensors")
        if sha256(path.read_bytes()).hexdigest() != self.digest:
            raise ValueError(f"Wrong checkpoint for {model}")
        import timm
        from safetensors.torch import load_file
        self.device, self.name, self.timm_version = device, name, timm.__version__
        options = {"dynamic_img_size": True} if name == "dinov2" else {}
        net = timm.create_model(model, pretrained=False, num_classes=0, **options)
        net.load_state_dict(load_file(str(path)), strict=True)
        self.model = net.eval().requires_grad_(False).to(device)
        self.rgb_mean = torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
        self.rgb_std = torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
        self.cache_bytes = 0

    def describe(self):
        return dict(architecture=SPECS[self.name][0], revision=self.revision, sha256=self.digest,
                    layers=self.layers, frozen=True, timm=self.timm_version,
                    cache_bytes=self.cache_bytes, views=4, penalty=.1)

    @torch.no_grad()
    def encode(self, images):
        from torch.nn import functional as F
        h, w = images.shape[-2:]
        if images.ndim != 4 or images.shape[1] != 1 or h%2 or w%2:
            raise ValueError("Expected even, binned grayscale input")
        # Same bandpass and polarity as the CNN. Restore picker sampling to
        # give a ~500 Å particle about seven ViT tokens across.
        gray = F.interpolate(images, scale_factor=4, mode="bilinear", align_corners=False)
        gray = F.pad(gray, (0, -4*w%self.multiple, 0, -4*h%self.multiple), mode="replicate")
        rgb = ((gray*.15+.5).clamp(0,1)-self.rgb_mean)/self.rgb_std
        maps = self.model.forward_intermediates(rgb, indices=list(self.layers),
                                                norm=False, intermediates_only=True)
        return align_features(maps, rgb.shape[-2:], (h//2, w//2))

    def standardize(self, ft, retain=None, key=None):
        normalized = (ft-self.mean)/self.scale
        if retain is not None:
            retain(key, normalized)
        return normalized.clamp_(-5,5)

    @torch.no_grad()
    def cache(self, images, *, retain=None):
        """Training views are inverse-rotated to the original frame. No test-time augmentation."""
        first = images[:1]
        ft = self.encode(first)
        std, self.mean = torch.std_mean(ft, dim=(0,1,2), correction=0)
        self.scale = std.clamp_min(1e-5)
        train = ft.new_empty((4,*ft.shape[1:]))
        train[0] = self.standardize(ft[0],retain,(0,0))
        for k in (1,2,3):
            view = self.encode(torch.rot90(first,k,(2,3)))
            train[k] = self.standardize(torch.rot90(view[0],-k,(0,1)),retain,(0,k))
        other = ft.new_empty((len(images)-1,*ft.shape[1:]))
        for i, image in enumerate(images[1:]):
            other[i] = self.standardize(self.encode(image[None])[0],retain,(i+1,0))
        self.cache_bytes = (train.numel()+other.numel())*train.element_size()
        return train, other

    @torch.no_grad()
    def fit(self, cache, labels):
        self.beta, self.bias = ridge_head(cache[0], labels)

    def logits(self, features):
        # Convert a soft regression score to a monotone centre logit for
        # sub-cell centroiding. The sigmoid is not a calibrated probability.
        return (8*(features @ self.beta+self.bias-.5)).unsqueeze(-1)

    @torch.no_grad()
    def predict(self, cache):
        return self.logits(cache[1])

    @torch.no_grad()
    def predict_batch(self, images):
        # Bound peak memory for long production runs irrespective of IO batch size.
        return torch.cat([self.logits(self.standardize(self.encode(im[None]))) for im in images])

    def save(self, path):
        import numpy as np
        with open(path,"wb") as stream:
            np.savez(stream, version=1, encoder=self.name, sha256=self.digest,
                     **{k:getattr(self,k).cpu().numpy() for k in ("mean","scale","beta","bias")})

    def restore(self, path):
        import numpy as np
        with np.load(path, allow_pickle=False) as state:
            if (state["version"] != 1 or state["encoder"] != self.name
                    or state["sha256"] != self.digest):
                raise ValueError("Incompatible frozen encoder head")
            arrays = {k:state[k] for k in ("mean","scale","beta","bias")}
            shape = arrays["mean"].shape
            info = getattr(self.model,"feature_info",None)
            if (len(shape)!=1 or not shape[0] or (info and shape[0]!=sum(info[i]["num_chs"] for i in self.layers))
                    or any(x.shape != (() if k=="bias" else shape) or x.dtype!=np.float32
                           or not np.isfinite(x).all() for k,x in arrays.items())
                    or np.any(arrays["scale"]<=0)):
                raise ValueError("Invalid frozen head tensors")
            for k, array in arrays.items():
                setattr(self,k,torch.as_tensor(array,device=self.device))


def available_encoders(weights=None):
    """Cheap status check. Strict digest and state loading happen on selection."""
    from importlib.util import find_spec
    root = Path(weights or ROOT/"weights")
    if not all(find_spec(m) for m in ("timm","torchvision","safetensors")):
        return ["cnn"]
    return ["cnn"]+[key for key,(model,*_) in SPECS.items()
                    if (root/(model+".safetensors")).is_file()]


class Inference(torch.nn.Module):
    """Use the common batch interface with the existing streaming batch runner."""
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.backbone = encoder.model

    def forward(self, images):
        return self.encoder.predict_batch(images).permute(0,3,1,2)


def load_inference(name, path, device, weights=None):
    encoder = make_encoder(name, device=device, weights=weights)
    encoder.restore(path)
    return Inference(encoder).eval()


class FrozenReview:
    """Cache the review set once, lazily adding rotated views of labelled fields."""
    def __init__(self, encoder, images):
        self.encoder = encoder
        self.images = images
        info = getattr(encoder.model,"feature_info",None)
        self.target_dims = ([info[i]["num_chs"] for i in encoder.layers]
                            if encoder.name=="dinov3" and info else None)
        self.outliers, self.extra_bytes = {}, 0
        self.prototype_key = self.prototypes = None
        self.train, self.other = encoder.cache(torch.cat(images).to(encoder.device),
                                               retain=self._retain if self.target_dims else None)
        self.views = {0:self.train}

    def _retain(self, key, normalized):
        # The picker clips before scoring. The gallery interpolates before
        # clipping. Keep just the overflow entries, never a second dense cache.
        if not self.target_dims:
            return
        flat = normalized.reshape(-1)
        ids = (flat.abs()>5).nonzero(as_tuple=True)[0]
        self.extra_bytes += ids.numel()*(4+flat.element_size())
        if self.extra_bytes > 64*2**20:
            self.target_dims = None
            self.outliers.clear()
            return
        self.outliers[key] = ids.int(), flat[ids]

    def rotations(self, index):
        if type(index) is not int or not 0<=index<len(self.images):
            raise ValueError("Invalid training field")
        if index not in self.views:
            ft = self.other[index-1]
            rotated = ft.new_empty((4,*ft.shape))
            rotated[0] = ft
            image = self.images[index].to(self.encoder.device)
            for k in (1,2,3):
                features = self.encoder.encode(torch.rot90(image,k,(2,3)))
                rotated[k] = self.encoder.standardize(torch.rot90(features[0],-k,(0,1)),
                                                      self._retain if self.target_dims else None,(index,k))
            self.views[index] = rotated
        return self.views[index]

    def _describe(self, field, k, grid, points, px, diameter):
        from target_similarity import describe
        if not self.target_dims:
            raise ValueError("Target sorting is unavailable for this feature cache")
        ids, values = self.outliers[field,k]
        if ids.numel():
            grid = grid.clone(memory_format=torch.contiguous_format)
            grid.view(-1).index_copy_(0,ids.long(),values)
        # Per-channel affine standardisation commutes with interpolation.
        # Clipping is applied inside describe, after interpolation.
        xy = [((x+.5)*px,(y+.5)*px) for x,y in points]
        return torch.cat([describe(grid[None],xy[i:i+128],px,diameter,self.target_dims,0.,1.)
                          for i in range(0,len(xy),128)])

    @torch.no_grad()
    def target_scores(self, field, points, exemplars, px, diameter):
        """Cosine to the closest positive or quarter-turn, using existing picks."""
        from target_similarity import cosine
        if not self.target_dims or not exemplars or not 0<=field<len(self.images):
            raise ValueError("Fit DINOv3 with training centres to use target sorting")
        if not points:
            return []
        key = px, diameter, tuple(exemplars)
        if key != self.prototype_key:
            by_field = {}
            for i,x,y in exemplars:
                by_field.setdefault(i,[]).append((x,y))
            vectors = [self._describe(i,k,grid,coords,px,diameter)
                       for i,coords in by_field.items() for k,grid in enumerate(self.rotations(i))]
            self.prototypes = torch.cat(vectors)
            self.prototype_key = key
        grid = self.train[0] if not field else self.other[field-1]
        candidates = self._describe(field,0,grid,points,px,diameter)
        result = torch.cat([cosine(block,self.prototypes) for block in candidates.split(128)])
        if not torch.isfinite(result).all():
            raise ValueError("Nonfinite target similarity")
        return result.clamp(-1,1).tolist()

    @torch.no_grad()
    def fit(self, examples):
        from copy import copy
        # Only the small head is copied. The fixed backbone and scaler can be shared.
        if (not examples or any(y.shape != (1,3,*self.train.shape[1:3]) for y in examples.values())
                or not any(y[0,1].any() for y in examples.values())):
            raise ValueError("Mark a centre on at least one training field")
        head = copy(self.encoder)
        if list(examples) == [0]:
            head.fit((self.train,self.other),examples[0])
        else:
            rows, targets, weights = [], [], []
            for i,y in examples.items():
                t,pos,neg = y[0]
                w = pos*(1+3*t)+.35*neg
                active = w>0
                features = self.rotations(i)
                rows.append(features[:,active].flatten(0,1))
                targets.append(t[active].repeat(4))
                weights.append(w[active].repeat(4))
            head.beta,head.bias = solve_head(torch.cat(rows),torch.cat(targets),torch.cat(weights))
        if not torch.isfinite(head.beta).all() or not torch.isfinite(head.bias):
            raise ValueError("Nonfinite head fit")
        return head

    def restore(self, path):
        from copy import copy
        head = copy(self.encoder)
        head.restore(path)
        if not all(torch.allclose(getattr(head,k),getattr(self.encoder,k),atol=1e-5,rtol=1e-4)
                   for k in ("mean","scale")):
            raise ValueError("Frozen feature cache and saved normalisation disagree")
        return head

    @torch.no_grad()
    def scores(self, head):
        return torch.cat([head.logits(self.train[:1]),head.logits(self.other)])
