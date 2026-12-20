# SPDX-License-Identifier: AGPL-3.0-only
"""Freeze a reviewed YOLO state and replay it without fitting or loading a .pt file."""
import json
from hashlib import sha256
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np
import torch


_COUNTS = ('positives', 'negatives', 'strokes', 'fields')
_JUNK = ('junk_fields', 'junk_pixels')
_TRANSFER = {'start_model', 'preview_only'}
_RANKING = {'ranking', 'feature_model_id', 'rank_sha256'}
_JOINT = {'species', 'species_counts', 'species_id'}
_HEADER = {'version', 'identity', 'labels_sha256', 'model_id', 'recipe', 'input',
           'diameter', 'diameter_px', 'psize_A', *_COUNTS}


def selected_species(model, species):
    """Require an explicit, trained class for joint exports. Zero is a valid index."""
    rows = model.get('species')
    if not rows:
        if species is not None:
            raise ValueError('This detector has only one species.')
        return None
    from teach_species import validate_species
    counts = model.get('species_counts')
    if (validate_species(rows) != rows or not isinstance(counts, list)
            or len(counts) != len(rows) or any(type(c) is not int or c < 0 for c in counts)
            or sum(counts) != model.get('positives')):
        raise ValueError('Inconsistent species in the reviewed YOLO model.')
    if type(species) is not int or not 0 <= species < len(rows) or not counts[species]:
        raise ValueError('Choose a species with at least one positive training label.')
    return rows[species]


def _metadata(meta, recipe=None):
    import teach_yolo
    if not isinstance(meta, dict):
        raise ValueError('Invalid YOLO checkpoint settings.')
    header = _HEADER
    if 'mixed' in meta:
        if type(meta['mixed']) is not bool or 'species' in meta:
            raise ValueError('Invalid inference precision.')
        header = header | {'mixed'}
    expected_recipe = teach_yolo.RECIPE
    if 'species' in meta:
        import species_joint
        expected_recipe = species_joint.RECIPE
        header = header | _JOINT
        row = selected_species(meta, meta.get('species_id'))
        if (not row or row['diameter_A'] != meta.get('diameter')
                or _TRANSFER.intersection(meta) or _RANKING.intersection(meta)):
            raise ValueError('Invalid joint YOLO checkpoint settings.')
    if 'ranking' in meta:
        header = header | _RANKING
        if (meta['ranking'] not in ('J','JP','JPC') or
                any(not isinstance(meta.get(k),str) or not re.fullmatch('[0-9a-f]{64}',meta[k])
                    for k in ('feature_model_id','rank_sha256')) or
                meta['feature_model_id'] not in (meta.get('model_id'),meta.get('start_model'))):
            raise ValueError('Invalid YOLO ranking settings.')
    if 'start_model' in meta:
        header = header | _TRANSFER
        if (not isinstance(meta['start_model'], str) or not re.fullmatch('[0-9a-f]{64}',meta['start_model'])
                or type(meta.get('preview_only')) is not bool):
            raise ValueError('Invalid YOLO starting model.')
    unchanged = meta.get('preview_only',False)
    if (set(meta) not in (header, header.union(_JUNK)) or meta['recipe'] != expected_recipe
            or (recipe is not None and recipe != expected_recipe)
            or meta['input'] not in ('raw', 'denoised') or type(meta['version']) is not int
            or any(type(meta[k]) is not int or meta[k] < 0 for k in _COUNTS)
            or any(type(meta.get(k,0)) is not int or meta.get(k,0)<0 for k in _JUNK)
            or meta.get('junk_fields',0)>meta['fields']
            or bool(meta.get('junk_fields')) != bool(meta.get('junk_pixels'))
            or (unchanged and (meta['model_id'] != meta['start_model'] or meta['positives']
                               or meta.get('junk_fields')))
            or (not unchanged and (not meta['positives'] or not meta['fields']))
            or any(type(meta[k]) not in (int, float) or not math.isfinite(meta[k]) or meta[k] <= 0
                   for k in ('diameter', 'diameter_px', 'psize_A'))
            or (meta['diameter_px'] != meta['diameter']/meta['psize_A'] if 'species' in meta
                else meta['diameter_px'] * meta['psize_A'] != meta['diameter'])):
        raise ValueError('Invalid YOLO checkpoint settings.')
    return json.dumps(meta, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _cached(session, model_id):
    engine = session.engines.get('C')
    if engine is not None and isinstance(model_id, str):
        return engine.get_model(model_id)
    return None


def reviewed_model(session, *, version, input_kind, model_id, species=None):
    """Resolve only the detector actually previewed for this revision."""
    import teach_yolo

    src = session.source
    preview = session.preview_yolo
    if (not preview or type(version) is not int or version != session.version
            or version != preview['version'] or model_id != preview['model_id']
            or input_kind not in src.sources or input_kind != session.model_input
            or input_kind != preview['input'] or src.diameter * src.pixel != preview['diameter']):
        raise ValueError('Review the current YOLO model, input and particle size before launch.')
    labels = session.label_digest('C')
    net = _cached(session, model_id)
    row = selected_species(preview,species)
    recipe = teach_yolo.RECIPE
    if row:
        import species_joint
        recipe = species_joint.RECIPE
        if (session.species != preview['species']
                or getattr(net,'names',None) != {i:r['name'] for i,r in enumerate(session.species)}):
            raise ValueError('Review the current species and weights before launch.')
    if net is None or not any(
            kind == input_kind and engine == 'C' and diameter == src.diameter
            and key == labels and info.get('model_id') == model_id and info.get('trained')
            and info.get('recipe') == recipe
            for (kind, engine, _, diameter, key), (_, info) in session.scores.items()):
        raise ValueError('Score YOLO again to preview the current annotations and weights.')
    if teach_yolo.state_id(net) != model_id:
        raise ValueError('YOLO weights changed since the preview.')
    meta = dict(version=version, identity=src.identity, labels_sha256=labels,
                model_id=model_id, recipe=recipe, input=input_kind,
                diameter=preview['diameter'], diameter_px=src.diameter, psize_A=src.pixel,
                **{k: preview[k] for k in _COUNTS})
    if row:
        meta.update(species_id=species, species=[r.copy() for r in preview['species']],
                    species_counts=preview['species_counts'].copy(),
                    diameter=row['diameter_A'], diameter_px=row['diameter_A']/src.pixel)
    if not row and preview.get('mixed'):
        meta['mixed']=True
    if preview.get('junk_fields'):
        meta.update({k:preview[k] for k in _JUNK})
    if preview.get('start_model'):
        meta.update({k:preview[k] for k in _TRANSFER})
    _metadata(meta)
    return net,meta


def _rank_hash(arrays):
    digest=sha256()
    for key, a in sorted(arrays.items()):
        digest.update(json.dumps([key,a.shape,a.dtype.str]).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def _arrays(net, prefix=''):
    return {prefix+k: v.detach().cpu().contiguous().numpy() for k, v in net.state_dict().items()}


def preview_ranking(preview, ranking):
    """Return the reviewed factors only for an explicit combined export."""
    if ranking == 'yolo':
        return None
    if ranking != 'combined':
        raise ValueError('Choose combined scoring or YOLO only.')
    if not preview.get('ranking'):
        raise ValueError('Review combined scoring in Train & preview before launching this run.')
    return preview['ranking']


def snapshot(session, folder, *, version, input_kind, model_id, ranking='yolo', species=None):
    """Commit the previewed weights including scalar batch normalization counters."""
    import teach_yolo
    net,meta = reviewed_model(session,version=version,input_kind=input_kind,model_id=model_id,species=species)
    preview = session.preview_yolo
    factors = preview_ranking(preview, ranking)
    weights = _arrays(net)
    if factors:
        ranker = session.engines['C'].get_ranker(model_id,preview['ranking_id'])
        if ranker is None or ranker.active!=factors:
            raise ValueError('Refresh the ranking for this model before launch.')
        params = ranker.state_dict()
        feature_id = teach_yolo.state_id(ranker.net)
        if feature_id!=model_id:
            # Pretraining descriptors belong to the original frozen weights.
            # Save those too so resume never needs the model library.
            weights.update(_arrays(ranker.net,'feature.'))
        weights.update({'rank.'+k:v for k,v in params.items()})
        meta.update(ranking=ranker.active,feature_model_id=feature_id,rank_sha256=_rank_hash(params))
    settings = _metadata(meta)
    with NamedTemporaryFile(dir=folder) as tmp:
        np.savez(tmp, metadata=settings, **weights)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, Path(folder)/'model.npz')
    return meta


def training_picks(session, model, manifest):
    """Positive centres from the reviewed fit, independent of the inference target."""
    if (session.version != model['version'] or session.source.identity != model['identity']
            or session.label_digest('C') != model['labels_sha256']):
        raise ValueError('Training labels changed since the reviewed YOLO fit.')
    species = model.get('species_id')
    expected = model['positives'] if species is None else model['species_counts'][species]
    lookup = {image['uid']: i for i, image in enumerate(manifest['images'])}
    factor = manifest['bin']
    rows, xy = [], []
    for mark in session.marks:
        if mark['kind'] != 'positive' or (species is not None and mark.get('species', 0) != species):
            continue
        field = session.field(mark['field'], training=True)
        index = lookup.get(field['uid'])
        if index is None:
            raise ValueError('Training micrograph missing from the original sample.')
        image = manifest['images'][index]
        x, y = mark['x'], mark['y']
        if (image['shape'] != [field['height'], field['width']]
                or not 0 <= x < field['width'] or not 0 <= y < field['height']):
            raise ValueError('Training centre does not match the original micrograph grid.')
        # Invert teach_import._centre on the full detector, including partial
        # bins. Clicks in the outer half pixel belong to the first pixel.
        h, w = image['native_shape']
        xy.append([max(0., x*factor-.5)/w, max(0., y*factor-.5)/h])
        rows.append(index)
    if len(rows) != expected:
        raise ValueError('Training centre count differs from the reviewed YOLO fit.')
    return dict(manifest=manifest, rows=rows, xy=xy) if rows else None


def _restore(archive, keys, device, model_id, prefix='', *, species=None):
    import teach_yolo
    from model_library import restore_optional_projection
    if species:
        import species_joint
        net = species_joint.make_empty(device,[row['name'] for row in species])
    else:
        net = teach_yolo.make_empty(device)
        restore_optional_projection(net, keys)
    expected = net.state_dict()
    if keys != set(expected):
        raise ValueError('Unexpected YOLO weight names.')
    weights = {}
    for name, tensor in expected.items():
        a = archive[prefix+name]
        if (a.shape != tuple(tensor.shape) or a.dtype != torch.empty((), dtype=tensor.dtype).numpy().dtype
                or not np.isfinite(a).all()):
            raise ValueError(f'Invalid YOLO weight array {name}.')
        weights[name] = torch.from_numpy(a)
    net.load_state_dict(weights, strict=True)
    net.eval().requires_grad_(False)
    if teach_yolo.state_id(net) != model_id:
        raise ValueError('YOLO weights differ from the reviewed model.')
    return net


def validate_score_gap(value, *, joint=True):
    """None keeps independent class picks. Zero still requires a unique winner."""
    if value is None:
        return None
    if not joint:
        raise ValueError('A minimum score gap is only available for multispecies YOLO.')
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError('Choose a minimum score gap between 0 and 1.')
    return float(value)


def validate_score_gap_power(value, model, min_score_gap=None):
    """Keep signed gaps for inspection, including ties and competing species."""
    if type(value) is not bool:
        raise ValueError('Choose whether to write the species score gap as local power.')
    if not value:
        return False
    if min_score_gap is not None:
        raise ValueError('Disable the minimum score gap to export signed gaps as local power.')
    species = model.get('species') if isinstance(model, dict) else None
    counts = model.get('species_counts') if isinstance(model, dict) else None
    if (not isinstance(species, list) or not isinstance(counts, list)
            or len(counts) != len(species)
            or any(type(n) is not int or n < 0 for n in counts)
            or sum(n > 0 for n in counts) < 2):
        raise ValueError('Score gap as local power requires at least two trained species.')
    return True


def memory_plan(meta, items, devices, batch_size, readers):
    """Bound host staging independently of device count and input file size."""
    import teach_yolo as y
    item = items[0]
    shape = item['shape']
    if meta.get('species'):
        import species_joint
        _,scale = species_joint._geometry([s['diameter_A']/meta['psize_A'] for s in meta['species']])
        grid = species_joint.grid_shape(shape,scale)
    else:
        grid,_ = y.geometry(shape,meta['diameter_px'])
    for device in devices or ['cpu']:
        y.check_grid([grid],device,training=False)
    # The reader may hold a full native MRC and a resampling buffer. Current
    # and upcoming batches can each retain a binned and a resized plane.
    host = y._host_free()
    # On Apple silicon, Metal and the image reader share system memory.
    dedicated = devices and all(torch.device(d).type == 'cuda' for d in devices)
    workspace = 0 if dedicated else y.grid_bytes([grid],training=False)
    scratch = 8 * max(math.prod(item['native_shape']),math.prod(grid))
    plane = 4 * (math.prod(shape)+math.prod(grid))
    count = max(1,len(devices))
    batch_size = max(count,batch_size)
    def estimate(prefetch):
        fields = min(len(items),batch_size*(2 if prefetch else 1))
        return workspace + min(fields,readers)*scratch + fields*plane
    if host is None or estimate(True) <= .8*host:
        return batch_size,readers,True
    # Keep all selected GPUs, grid dimensions and pick order. Under memory
    # pressure give up parallel I/O first and then disable read-ahead.
    readers = 1
    batch_size = count
    prefetch = estimate(True) <= .8*host
    y.check_memory(estimate(prefetch),host,'host')
    return batch_size,readers,prefetch


def load(folder, meta, device, *, min_score_gap=None, score_gap_power=False, bind_coreml=None):
    """Restore only numeric tensors from the snapshot, using the known detector architecture."""
    import teach_yolo

    settings = _metadata(meta)
    diameter = meta['diameter_px']
    species = meta.get('species')
    gap = validate_score_gap(min_score_gap, joint=bool(species))
    score_gap_power = validate_score_gap_power(score_gap_power, meta, gap)
    if species:
        import species_joint
        diameters = tuple(row['diameter_A']/meta['psize_A'] for row in species)
        species_id = meta['species_id']
        trained = tuple(i for i, count in enumerate(meta['species_counts']) if count)
    ranker = None
    with np.load(Path(folder)/'model.npz', allow_pickle=False) as archive:
        header = archive.get('metadata')
        if header is None or header.shape != () or header.dtype.kind != 'U' or header.item() != settings:
            raise ValueError('YOLO checkpoint does not match the batch settings.')
        if len(set(archive.files))!=len(archive.files):
            raise ValueError('Duplicate YOLO weights.')
        keys=set(archive.files)-{'metadata'}
        ranked='ranking' in meta
        extra={k for k in keys if k.startswith(('rank.','feature.'))} if ranked else set()
        net=_restore(archive,keys-extra,device,meta['model_id'],species=species)
        if ranked:
            import teach_ranking
            params={k[5:]:archive[k] for k in extra if k.startswith('rank.')}
            if _rank_hash(params)!=meta['rank_sha256']:
                raise ValueError('Ranking parameters differ from the preview.')
            features={k[8:] for k in extra if k.startswith('feature.')}
            if bool(features)!=(meta['feature_model_id']!=meta['model_id']):
                raise ValueError('Inconsistent YOLO feature extractor.')
            frozen=_restore(archive,features,device,meta['feature_model_id'],'feature.') if features else net
            ranker=teach_ranking.from_state(frozen,params,diameter)
            if ranker.active!=meta['ranking']:
                raise ValueError('Unexpected ranking factors.')

    mixed = meta.get('mixed', False)
    forward = {}
    if bind_coreml is not None:
        if (torch.device(device).type != 'mps' or mixed or species or ranker is not None
                or hasattr(net, 'rejection_projection')):
            raise ValueError('This detector needs its original PyTorch inference path.')
        # Bind only after the entire frozen checkpoint has passed validation.
        forward['tile_predictor'] = bind_coreml(meta['model_id'], net)

    def native_points(selected):
        # Teach uses continuous corner coordinates. The native batch writer
        # expects zero-based pixel indices and adds half a pixel before binning.
        return [dict(p,x=p['x']-.5,y=p['y']-.5) for p in selected]

    def prepare_image(a):
        shape, _ = teach_yolo.geometry(a.shape, diameter)
        return teach_yolo._resized(a, shape)

    def predict_deferred(a, threshold, resized, *, exposure_uid):
        nms = teach_yolo.predict(net, a, diameter, min_score=threshold, mixed=mixed,
                                 resized=resized, defer_nms=True, **forward)
        return lambda: native_points(nms())

    @torch.inference_mode()
    def predict(a, threshold):
        # The shared YOLO preprocessing checks pixel values and dtype.
        if not isinstance(a, np.ndarray) or a.ndim != 2:
            raise ValueError('Expected a 2D micrograph.')
        if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
            raise ValueError('Invalid YOLO cutoff.')
        # Discard weak candidates before suppression. The cutoff always
        # uses detector confidence, including for combined exports.
        if species:
            if threshold < species_joint.PREVIEW_FLOOR:
                raise ValueError('Use a joint YOLO cutoff of at least 0.01.')
            # Keep the shared training grid even when exporting just one class.
            rows = species_joint.predict(net, a, diameters, min_score=threshold,
                                         selected_species=species_id,
                                         gap_species=trained if score_gap_power or gap is not None else None)
            if score_gap_power:
                # Retain the signed float64 difference, even for a losing or
                # tied class. Only the selected class confidence gates export.
                return [dict(x=float(x)-.5, y=float(y)-.5, score=float(score), score_gap=float(delta))
                        for x, y, score, delta in rows]
            if gap is not None:
                rows = rows[(rows[:, 3] > 0) & (rows[:, 3] >= gap), :3]
            return [dict(x=float(x)-.5,y=float(y)-.5,score=float(score)) for x,y,score in rows]
        selected=teach_yolo.predict(net,a,diameter,min_score=threshold,mixed=mixed,**forward)
        if ranker:
            selected=ranker.apply(a,selected)
        return native_points(selected)

    # Joint decoding and combined ranking still need their original passes.
    if not species and ranker is None:
        predict.prepare_image = prepare_image
        predict.predict_deferred = predict_deferred
    predict.combined = bool(ranker)
    predict.score_gap_power = score_gap_power
    return predict
