# SPDX-License-Identifier: AGPL-3.0-only
"""Freeze and replay Engine A independently of the teaching session.

The target image size determines the rounded correlation grid. Save the
filtered source pixels under each circular aperture, including interpolation
support, rather than kernels sampled on a single target grid. Clipping crops
at real image edges preserves the matcher's original reflection convention.
"""
from hashlib import sha256
import json
import math
import os
from tempfile import NamedTemporaryFile

import numpy as np

from teach_templates import TemplateEngine, _combine, _geometry, _prepared, _templates


RECIPE = 'teach-dense-ncc-v1'


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def identity(src, kind, labels, worker):
    # A connected sample's identity already includes the actual image bytes.
    # The same marks and settings after undo identify the same template set.
    key = [RECIPE, src.identity, kind, labels, src.diameter, src.pixel,
           worker.highpass, worker.angles, worker.resolution]
    return sha256(_json(key).encode()).hexdigest()


def _digest(positions, patches):
    digest = sha256()
    for a in (positions, *patches):
        digest.update(_json(a.shape).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def snapshot(session, folder, *, version, input_kind, model_id, highpass):
    """Seal the last previewed template set on the teaching worker."""
    from teach_session import stroke_templates

    src = session.source
    preview = session.preview_template
    if (not preview or type(version) is not int or version != session.version
            or input_kind != session.model_input or input_kind != preview['input']
            or version != preview['version'] or highpass is not preview['highpass']
            or model_id != preview['model_id']):
        raise ValueError('Review the current templates, input and background setting before launch.')
    scorer = 'A-filtered' if highpass else 'A'
    engine = session.engines.get(scorer)
    labels = session.label_digest('A')
    if engine is None or identity(src, input_kind, labels, engine) != model_id:
        raise ValueError('The template settings or annotations changed. Preview again.')

    sampled = stroke_templates(session.strokes, session.marks, src.diameter)
    examples = session.marks + sampled
    if not any(m['kind']=='positive' for m in examples):
        raise ValueError('At least one positive template is required')
    # Work on one prepared field at a time. No test field is read or stored.
    support = math.ceil(.65*src.diameter)+2
    patches, positions = [], []
    for field in sorted({m['field'] for m in examples}):
        session.field(field, training=True)
        image = session.images.get(field)
        if image is None:
            raise ValueError('Preview the templates again to reload their source images.')
        prepared = _prepared(image,src.diameter,engine.resolution,highpass)
        for m in examples:
            if m['field'] != field:
                continue
            x,y = m['x'],m['y']
            i,j = int(x),int(y)
            left,top = max(0,i-support),max(0,j-support)
            patches.append(prepared[top:j+support+1,left:i+support+1].copy())
            positions.append([x,y,left,top,int(m['kind']=='positive')])
    positions = np.array(positions,dtype=np.float64)
    meta = dict(preview,identity=src.identity,labels_sha256=labels,recipe=RECIPE,
                diameter_px=src.diameter,psize_A=src.pixel,resolution=engine.resolution,
                bank_sha256=_digest(positions,patches))
    with NamedTemporaryFile(dir=folder) as tmp:
        np.savez(tmp, *patches, positions=positions, metadata=_json(meta))
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name,folder/'model.npz')
    return meta


def load(folder, meta, device):
    """Load the frozen crops once and sample rotations once per target shape."""
    from teach_session import peaks

    with np.load(folder/'model.npz',allow_pickle=False) as archive:
        if ('metadata' not in archive or archive['metadata'].item()!=_json(meta)
                or meta.get('recipe')!=RECIPE or meta.get('input') not in ('raw','denoised')
                or type(meta.get('highpass')) is not bool):
            raise ValueError('Template checkpoint differs from the batch settings.')
        n = meta['positives']+meta['negatives']+meta['stroke_templates']
        if (meta['positives']<1 or len(archive.files)!=n+2 or
                set(archive.files)!={'metadata','positions',*(f'arr_{i}' for i in range(n))}):
            raise ValueError('Unexpected number of template crops.')
        positions = archive['positions']
        patches = [archive[f'arr_{i}'] for i in range(n)]
    if (positions.shape!=(n,5) or positions.dtype!=np.float64 or not np.isfinite(positions).all()
            or not np.isin(positions[:,4],[0,1]).all() or positions[:,4].sum()!=meta['positives']
            or any(a.ndim!=2 or a.dtype!=np.float32 or not a.size or not np.isfinite(a).all()
                   for a in patches) or _digest(positions,patches)!=meta['bank_sha256']):
        raise ValueError('Invalid or changed template bank.')
    d = meta['diameter_px']
    if d<2 or meta['psize_A']<=0 or d*meta['psize_A']!=meta['diameter']:
        raise ValueError('Invalid template sampling.')
    engine = TemplateEngine(device,angles=meta['angles'],resolution=meta['resolution'],
                            highpass=meta['highpass'])

    def predict(a, threshold):
        if (not isinstance(a,np.ndarray) or a.ndim!=2 or a.dtype!=np.float32 or
                not a.size or not np.isfinite(a).all() or not a.std() or d>4*max(a.shape)):
            raise ValueError('Expected a finite nonconstant float32 micrograph at the template scale.')
        if type(threshold) not in (int,float) or not 0<=threshold<=1:
            raise ValueError('Invalid template cutoff')
        shape,dx,dy,w = _geometry(a.shape,d,engine.resolution)
        target = engine._field(_prepared(a,d,engine.resolution,engine.highpass),shape,w)

        def responses():
            # Cache only rotation banks. The target spectrum and responses
            # belong to this call and never enter the interactive image cache.
            for (x,y,left,top,pos),patch in zip(positions,patches):
                kernels = engine._cached(a.shape,(patch,),lambda:
                    _templates(patch,x,y,dx,dy,w,engine.angles,origin=(left,top)))
                yield 'positive' if pos else 'negative', engine._correlate(target,kernels)

        heat = _combine(responses(),shape,a.shape)
        # Keep only positive maxima. Like Teach B, convert the half-pixel
        # display convention back to the pixel indices expected by _row.
        return [dict(x=p['x']-.5,y=p['y']-.5,score=p['score'])
                for p in peaks(heat,d) if p['score']>=threshold]

    return predict
