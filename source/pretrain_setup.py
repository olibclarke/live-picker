# SPDX-License-Identifier: AGPL-3.0-only
"""Pretrain from a curated particle output and open an independent interactive sample."""
from hashlib import sha256
import json
import math
import secrets
from time import monotonic

import cs_bridge as cs
from model_library import ModelLibrary
import pretrain_source
import rank_calibration
from sample_model import write_json
import teach_yolo


def _parameters(hub, request):
    params = hub.sample_options(request)
    if (request.get('pretrain') is not True or params['mode']!='particle' or not params['references']
            or params['match_training'] or request.get('seed') or 'gallery' in request):
        raise ValueError('Choose reference picks and reserve a fresh single-particle sample.')
    if request.get('alignment','stored') not in ('stored','2D','3D'):
        raise ValueError('Choose stored positions, 2D shifts or 3D shifts.')
    ok,reason = teach_yolo.availability(hub.device)
    if not ok:
        raise ValueError(reason)
    return params


def plan(hub, request, *, on_skip=None):
    """Resolve groups and lock the review rows using metadata only."""
    params = _parameters(hub,request)
    # The particle output belongs solely to pretraining. Never load its labels
    # into the interactive sample or treat missing particles as rejections.
    interactive = dict(params,references=None)
    try:
        review,rows,_ = cs.export_subset(**interactive,folder=None,probe=True,gallery=True)
        ids = [r['uid'] for r in rows]
        summary,fields = pretrain_source.prepare(dict(params,job=review['job'],bin=review['bin'],
            exclude_uids=ids,alignment=request.get('alignment','stored')),on_skip=on_skip)
    except (ValueError,RuntimeError,OSError):
        raise
    except Exception as exc:
        raise ValueError('Check the micrograph and particle jobs and your CryoSPARC access.') from exc
    if (summary['denoised']!=review['denoised'] or
        not math.isclose(summary['diameter_px'],params['diameter']/(review['native_psize_A']*review['bin']),
                         rel_tol=1e-6)):
        raise ValueError('Pretraining and review need the same image type and pixel size.')
    review.update(references=summary['references'],pretrain=summary)
    # Invalidate a checked plan when the assignments, geometry or counts change.
    key = json.dumps([ids,summary,params['training']],allow_nan=False,sort_keys=True)
    review['plan_id'] = sha256(key.encode()).hexdigest()
    interactive.update(job=review['job'],selection=rows)
    return review,fields,interactive


class _Cancelled(Exception):
    pass


class Pretraining:
    """One non-publishing job in the current user's hub."""
    def __init__(self,hub,request):
        from sample_hub import name_of
        _parameters(hub,request)
        self.hub,self.request = hub,request
        self.name = name_of(request['name'])
        if (hub.root/self.name).exists():
            raise ValueError('Choose a fresh sample name.')
        self.id = secrets.token_hex(16)
        self.title = f"Pretraining YOLO · {request['project']} / {request['job']} · {self.name}"
        self.start = monotonic()
        self.cancelled = False
        self.phase = 'Checking sources'
        self.counts = {}
        self.calibration = None

    def status(self):
        return dict(id=self.id,name=self.name,phase=self.phase,seconds=monotonic()-self.start,
                    stopping=self.cancelled,**self.counts)

    def cancel(self):
        if self.phase=='Saving model':
            raise ValueError('The model is already being saved.')
        self.cancelled = True

    def check(self):
        if self.cancelled:
            raise _Cancelled

    def progress(self,done,positives,steps):
        with self.hub.lock:
            self.check()
            self.counts.update(done=done,positives=positives,steps=steps)

    def skipped(self,summary):
        with self.hub.lock:
            self.check()
            self.counts.update(total=summary['fields']-summary['skipped_fields'],
                               target=summary['positives']-summary['skipped_positives'],
                               skipped_fields=summary['skipped_fields'],
                               skipped_positives=summary['skipped_positives'])

    def run(self):
        try:
            review,self.fields,self.interactive = plan(self.hub,self.request,on_skip=self.skipped)
            if self.request.get('plan_id')!=review['plan_id']:
                raise ValueError('The pretraining selection changed. Check the source again.')
            self.summary = review['pretrain']
            # install stages and validates the exact held-out UIDs before
            # attach starts training. The staged sample is private until saved.
            with self.hub.lock:
                self.check()
                self.phase = 'Checking reserved images'
            return self.hub.install(self.request,pretrained=self)
        except _Cancelled:
            return 'Pretraining cancelled. No sample or model was saved.'
        finally:
            self.fields = self.net = self.calibration = None
            with self.hub.lock:
                self.hub.pretraining = None

    def export(self,folder):
        self.check()
        def reserved(done,total):
            with self.hub.lock:
                self.check()
                self.counts.update(done=done,total=total)
        try:
            manifest = cs.export_subset(**self.interactive,folder=folder,progress=reserved)
        except cs.UnusableImage as exc:
            row = self.interactive['selection'][self.counts.get('done',0)]
            raise ValueError(f"Reserved source index {row['source_index']} is unusable. {exc} "
                             "Adjust the starting offset or sample size before pretraining.") from exc
        if (manifest['bin']!=self.summary['bin'] or
                manifest['sources'].get('denoised')!=self.summary['denoised'] or
                [r['uid'] for r in manifest['images']]!=[r['uid'] for r in self.interactive['selection']]):
            raise ValueError('The review source changed during pretraining. Check the source again.')
        return manifest

    def train(self,device):
        import teach_pretrain
        summary = self.summary
        with self.hub.lock:
            self.check()
            self.phase = 'Training'
            self.counts.update(total=summary['fields'],target=summary['positives'],done=0,positives=0,steps=0)
        subset = rank_calibration.Subset()
        def checked_fields():
            for field in self.fields:
                self.check()
                subset.add(*field)
                yield field
        self.net,self.fit = teach_pretrain.fit(checked_fields(),summary['diameter_px'],device,self.progress,
            total_fields=summary['fields'],total_positives=summary['positives'],
            skipped_counts=lambda: (summary['skipped_fields'],summary['skipped_positives']))
        summary.update(fields=self.fit['fields'],positives=self.fit['positives'])
        with self.hub.lock:
            self.check()
            self.phase = 'Calibrating particle ranking'
        self.calibration = subset.encode(self.net,summary['diameter_px'],self.check)

    def attach(self,sample):
        """Fit only after the reserved sample opens, then set undoable starting weights."""
        from teach_session import TeachingSession, hub_source
        self.train(sample.device)
        with self.hub.lock:
            self.check()
            self.phase = 'Saving model'
        library = ModelLibrary(self.hub.root/'.models')
        existing = library.list('particle')
        model_id = teach_yolo.state_id(self.net)
        info = dict(self.summary,model_id=model_id,fit=self.fit)
        if self.calibration is not None:
            info['ranking_sha256'] = rank_calibration.save(sample.real,info,self.calibration)
        model = next((m for m in existing if m['id']==model_id),None)
        if not model:
            names = {m['name'].casefold() for m in existing}
            base = self.name+' · pretrained'
            name = base
            i = 2
            while name.casefold() in names:
                name = base[:58]+' '+str(i)
                i += 1
            model = library.save('particle',name,self.net,source=self.name,
                input_kind=self.summary['input_kind'],diameter_A=sample.diameter)
        self.model_name = model['name']
        session = TeachingSession(hub_source(sample),sample.device,library=library)
        session.edit(dict(sample=self.name,version=session.version,op='start_model',model_id=model_id))
        write_json(sample.real/'pretrain.json',dict(info,seconds=monotonic()-self.start))

    def message(self):
        s = self.summary
        skipped = (f"Skipped {s['skipped_fields']:,} unusable micrographs and {s['skipped_positives']:,} picks. "
                   if s['skipped_fields'] else '')
        return (f"Saved {self.model_name} from {s['positives']:,} picks on {s['fields']:,} micrographs. "
                f"{skipped}Open Train & preview to fine-tune on the reserved sample.")
