# SPDX-License-Identifier: AGPL-3.0-only
"""Coordinator for one private browser picker and its independent production worker."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from functools import partial
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
from threading import Event, Lock, RLock
from time import monotonic
from types import SimpleNamespace

import torch

import batch_runner
import gpu_scheduler
import production_devices
import neural_engine
import cs_bridge as cs
from sample_gallery import Gallery
import encoders
from app import valid_threshold
from model import ROOT, load
from real_picker import read_json
from sample_model import Sample, local_plane, write_json, RECIPE


TEACH_MODELS = {'unet':'U-Net', 'template':'templates', 'yolo':'YOLO'}
YOLO_EXPORT_THRESHOLD = .10  # Preserve low scores for filtering in Inspect Particle Picks.


class Paused(Exception):
    pass


class EncoderUnavailable(ValueError):
    pass


def name_of(value):
    if not isinstance(value,str) or not re.fullmatch('[A-Za-z0-9_-]{1,48}',value):
        raise ValueError('Use 1–48 letters, digits, underscores or hyphens for the name')
    return value


def source(value):
    if not isinstance(value,str) or not re.fullmatch(r'[Jj][1-9][0-9]*(?::[A-Za-z0-9_.-]+)?',value):
        raise ValueError('Supply a job such as J9 or J9:exposures')
    return 'J'+value[1:]


def checksum(path):
    h = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576),b''):
            h.update(block)
    return h.hexdigest()


def is_relion(sample):
    return sample is not None and sample.manifest.get('bridge')=='relion'


def freeze_training(stage, cfg, record, labels):
    """Keep only the original exposure metadata needed to reuse these labels."""
    if not labels:
        return
    original = labels['manifest']
    manifest = {k:original[k] for k in ('version','project','job','group','bin')}
    denoised = original.get('sources',{}).get('denoised') if cfg.get('denoised') else None
    if denoised:
        manifest['sources'] = {'denoised':denoised}
    if original.get('source_revisions'):
        endpoints = {original['job']+':'+original['group'],denoised}
        manifest['source_revisions'] = {k:v for k,v in original['source_revisions'].items() if k in endpoints}
    if 'events' in labels:
        used = {event['uid'] for event in labels['events']}
        count = sum(len(event['xy']) for event in labels['events'])
    else:
        used = {original['images'][i]['uid'] for i in labels['rows']}
        count = len(labels['rows'])
    keys = ('uid','file','idx','native_shape','native_psize_A','shape','psize_A')
    if denoised:
        keys += ('denoised_input',)
    manifest['images'] = [{k:item[k] for k in keys if k in item} for item in original['images'] if item['uid'] in used]
    cs.validate_manifest(manifest,cfg['project'])
    if 'rows' in labels:
        index = {item['uid']:i for i,item in enumerate(manifest['images'])}
        labels['rows'] = [index[original['images'][i]['uid']] for i in labels['rows']]
    path = stage/'training.json'
    write_json(path,dict(labels,manifest=manifest))
    cfg['training_sha256'] = checksum(path)
    record['training_picks'] = count


def frozen_training(folder, cfg):
    # Older runs and unmodified saved models have no sample-specific labels.
    if 'training_sha256' not in cfg:
        return None
    data = (folder/'training.json').read_bytes()
    if sha256(data).hexdigest()!=cfg['training_sha256']:
        raise ValueError('Saved training picks changed since this run was created.')
    return json.loads(data)


def run_title(sample, folder, cfg):
    """Identify each export by its frozen species even after a sample is edited."""
    pieces = ['Live picker',sample.real.name]
    model = cfg.get('teach',{})
    if 'species_id' in model:
        pieces.append(model['species'][model['species_id']]['name'])
    return ' · '.join([*pieces,folder.name])


def score_gap(req):
    """None keeps independent picks. Zero still requires an outright winner."""
    if req.get('min_score_gap') is None:
        return None
    from yolo_production import validate_score_gap
    return validate_score_gap(req['min_score_gap'],
                              joint=req.get('encoder')=='yolo' and req.get('species') is not None)


def use_gap_power(sample, req, model):
    """Defer species exclusion to Inspect. Never discard contenders on this route."""
    value = req.get('score_gap_power',False)
    if value is False:
        return False
    if req.get('encoder')!='yolo' or is_relion(sample):
        raise ValueError('Score gap in Local Power requires a multispecies CryoSPARC run.')
    from yolo_production import validate_score_gap_power
    return validate_score_gap_power(value,model,req.get('min_score_gap'))


def filament_axes(sample,settings):
    if is_relion(sample):
        return {}
    from filament_native import axis_config
    return axis_config(settings)


def overlap_profile(sample):
    """Only use a model explicitly installed for the current specimen and sampling."""
    location=sample.real/'isolation'/'profile.json'
    if not location.is_file():
        return None
    meta=read_json(location)
    if (meta['project']!=sample.manifest['project'] or meta['training_uid']!=sample.rows[0]['uid']
            or meta['input']!=sample.config['input'] or not math.isclose(meta['psize'],sample.psize,rel_tol=1e-5)
            or meta['denoised']!=sample.manifest['sources'].get('denoised')
            or meta['diameter']!=sample.diameter):
        raise ValueError('Isolation model was trained on a different specimen or grid')
    return meta


def verify_profile(directory,digest):
    if checksum(directory/'profile.json')!=digest:
        raise ValueError('Changed isolation profile')
    meta=read_json(directory/'profile.json')
    names={f'{kind}-{i}.npz' for kind in ('head','context') for i in range(418,423)}
    if set(meta['files'])!=names or any(checksum(directory/name)!=meta['files'][name] for name in names):
        raise ValueError('Changed isolation model or readout')


def descriptor(folder, manifest, diameter, training, seed, fields, encoder='cnn'):
    fields = min(fields,len(manifest['images']))
    if not 1<=training<=fields<=cs.MAX_SAMPLE_IMAGES:
        raise ValueError('Check the number of available images and training fields')
    cs.positive(diameter,'diameter in Å')
    cfg = dict(diameter_A=diameter,training=training,fields=fields,seed=seed,
               input='denoised' if manifest.get('sources',{}).get('denoised') else 'raw')
    # The original sample identity includes the exact bytes of the descriptor.
    if encoder!='cnn':
        cfg['encoder'] = encoder
    if manifest.get('review',{}).get('mode')=='filament':
        cfg.update(mode='filament',spacing_A=manifest['review']['spacing_A'])
    write_json(folder/'sample.json',cfg)


def open_sample(folder,device,steps,weights,*,progress=None):
    config = read_json(folder/'sample.json')
    if config.get('mode')!='filament':
        sample = Sample(folder,device,steps,encoder_weights=weights,progress=progress)
        sample.device = device
        return sample
    import filament_production
    data = folder/'data'
    m = read_json(data/'manifest.json')
    cs.validate_manifest(m,m['project'])
    rows = m['images'][:config['fields']]
    digest = sha256((folder/'sample.json').read_bytes()+(data/'manifest.json').read_bytes())
    # A filament session owns its own fit, history and image cache. It never
    # initializes the single-particle encoder or its review journal.
    s = SimpleNamespace(real=folder,data=data,config=config,manifest=m,rows=rows,n=len(rows),device=device,
         identity=['filament-sample-v1',digest.hexdigest()],encoder='filament',
         diameter=config['diameter_A'],psize=rows[0]['psize_A'],review_available=False)
    s.session = filament_production.setup(s,folder/'filaments',input_kind=config['input'],
                                        diameter=s.diameter,spacing=config['spacing_A'],device=device,progress=progress)
    # Display the original CryoSPARC row without changing saved fit identities.
    s.session.source_fields = [dict(filename=Path(r['file']).name,**{
        key:r[key] for key in ('source_index','df1_A','df2_A') if key in r}) for r in rows]
    return s


def filament_view(f):
    cur=f.current
    return dict(version=f.version,model_id=f.model['key'],input=f.config['input'],method=cur['method'],
                min_length_A=cur['min_length_A'],join=cur['join'].copy(),
                threshold=cur['threshold'],trained_count=sum(t['kind']=='keep' for t in cur['trained']),
                pending=f.pending,start_model=cur.get('start_model'),busy=f.busy)


class Hub:
    def __init__(self,root,*,device='cpu',steps=320,connected=False,instance_info=None,batch_size=4,
                 encoder_weights=None,relion_root=None):
        self.root = root
        self.root.mkdir(exist_ok=True,parents=True,mode=0o700)
        self.device,self.steps,self.connected = device,steps,connected
        self.neural_engine = neural_engine.local_engine(root, device, connected)
        self.batch_size,self.info = batch_size,instance_info
        self.relion_root = Path(relion_root).expanduser().resolve() if relion_root else None
        if self.relion_root and (not self.relion_root.is_dir() or not self.relion_root.name):
            raise ValueError('Choose an existing RELION project or parent directory.')
        self.encoder_weights = (ROOT/'weights' if encoder_weights is None
                                else Path(encoder_weights).expanduser().resolve())
        self.web_url = None
        self.jobs = ThreadPoolExecutor(max_workers=1,thread_name_prefix='production')
        self.lock = RLock()
        self.paused = Event()
        self.gallery = Gallery()
        self.defocus_lock = Lock()
        self.sample = self.busy = self.result = self.error = None
        self.loading = None
        self.pretraining = None
        self.teaching = None
        self.runs = {}

    @property
    def filaments(self):
        return getattr(self.sample,'session',None) if getattr(self.sample,'encoder',None)=='filament' else None

    def training(self):
        if self.filaments is not None:
            return self.filaments.busy
        return self.sample and self.sample.learning.busy

    def interactive_device(self, manifest=None):
        # Resolve for the incoming sample, even when switching bridges. This
        # must happen before Sample allocates scores or a saved fit is opened.
        cs_sample = self.connected and (manifest or {}).get('bridge')!='relion'
        cards = production_devices.select(self.device, cs_sample, self.info)
        return cards[0].device if cards else 'cpu'

    def defocus(self,name):
        """Optional display lookup for legacy samples. Never hold up annotation or scoring."""
        sample = self.sample
        if not self.connected or not sample or sample.real.name!=name or is_relion(sample):
            return {}
        with self.defocus_lock:
            if self.sample is not sample:
                return {}
            if not hasattr(sample,'defocus_by_uid'):
                try:
                    data = cs.review_defocus(sample.manifest,instance_info=self.info)
                except Exception:
                    # A moved job or unavailable instance must not block a local review.
                    return {}
                sample.defocus_by_uid = data
            return sample.defocus_by_uid if self.sample is sample else {}

    def names(self):
        return sorted(d.name for d in self.root.iterdir() if (d/'sample.json').is_file()
                      and re.fullmatch('[A-Za-z0-9_-]{1,48}',d.name))

    def check_encoder(self,name):
        available = encoders.available_encoders(self.encoder_weights)
        if name not in available:
            raise EncoderUnavailable(f"Encoder unavailable. Choose {', '.join(available)} or check --encoder-weights.")
        return name

    def url(self,project,workspace,job):
        if self.web_url and workspace and job:
            return f"{self.web_url.rstrip('/')}/browse/{project}-{workspace}-J*#job({project}-{job.split(':')[0]})"

    @staticmethod
    def sample_counts(options,local=False):
        n,training = options['fields'],options['training']
        if type(n)!=int or type(training)!=int or not 1<=training<=n<=cs.MAX_SAMPLE_IMAGES:
            raise ValueError(f'Choose 1–{cs.MAX_SAMPLE_IMAGES} images and at least one training image.')
        if not local and n>32 and options.get('large_sample') is not True:
            raise ValueError('Select “Allow more than 32 images” to load a larger sample.')
        return n,training

    def sample_options(self,options):
        if options.get('bridge')=='relion':
            if not self.relion_root:
                raise ValueError('Start the picker with a RELION project directory.')
            if any(options.get(k) for k in ('denoised','pretrain','seed','masks','references','match_training')):
                raise ValueError('CryoSPARC options cannot be applied to a RELION job.')
            n,training = self.sample_counts(options)
            return dict(root=self.relion_root,project=options['project'],job=options['job'],
                        diameter=cs.positive(options['diameter_A'],'diameter'),limit=n,training=training,
                        mode=options.get('mode','particle'),spacing_A=options.get('spacing_A'),
                        offset=options.get('offset',0))
        if not self.connected:
            raise ValueError('Start the server with --cryosparc')
        n,training = self.sample_counts(options)
        offset = options.get('offset',0)
        if type(offset)!=int or offset<0:
            raise ValueError('Invalid starting offset')
        auto = options.get('auto_denoised',False)
        mode = options.get('mode','particle')
        if mode not in ('particle','filament'):
            raise ValueError('Choose single particles or filaments.')
        if type(auto) is not bool:
            raise ValueError('Choose whether to use available denoised images.')
        auto_masks = options.get('auto_masks',mode=='particle')
        if type(auto_masks) is not bool:
            raise ValueError('Choose whether to use available junk masks.')
        extras = {k:source(options[k]) if options.get(k) else None for k in ('denoised','masks','references')}
        match_training = options.get('match_training',False)
        if type(match_training) is not bool or (match_training and (not extras['references'] or mode!='particle')):
            raise ValueError('Choose a particle reference job to find training images with picks.')
        if options.get('seed') and not extras['references']:
            raise ValueError('Enter a reference job to seed centres.')
        return dict(project=cs.ident(options['project'],'P'),job=source(options['job']),
                    diameter=cs.positive(options['diameter_A'],'diameter'),limit=n,offset=offset,
                    mode=mode,spacing_A=options.get('spacing_A'),match_training=match_training,
                    instance_info=self.info,auto_denoised=auto,auto_masks=auto_masks and mode=='particle',
                    training=training,encoder=self.check_encoder(options.get('encoder','cnn')),**extras)

    def cryosparc_sample(self,options,folder=None,*,preview=False,resolved=None):
        if options.get('pretrain'):
            if preview or folder is not None:
                raise ValueError('Pretraining reserves the interactive sample automatically.')
            from pretrain_setup import plan
            review, *_ = plan(self,options)
            review['job_url'] = self.url(review['project'],review['workspace'],review['job'])
            return review
        previous = replace = None
        extra = {}
        if preview and ('token' in options or 'replace' in options):
            previous,replace = self.gallery.redraw(options.get('token'),options.get('replace'))
            params = dict(previous.options)
            extra.update(selection=previous.rows,replace=replace,exclude=previous.seen)
        else:
            params = self.sample_options(options)
        if preview:
            extra['gallery'] = True
        elif 'gallery' in options:
            if resolved is None:
                resolved = self.gallery.resolve(options['gallery'],params)
            extra['selection'] = resolved[0]
        if folder is not None and self.loading is not None:
            extra['progress'] = partial(self.load_progress,'loaded')
        try:
            if 'root' in params:
                from relion_bridge import export_subset
            else:
                export_subset = cs.export_subset
            data = export_subset(folder=folder,probe=folder is None,**params,**extra)
        except (ValueError,RuntimeError,OSError):
            raise
        except Exception as exc:
            if 'root' in params:
                raise ValueError("Could not load this RELION job. Check the micrograph STAR and image files.") from exc
            raise ValueError("Could not load this CryoSPARC output. Check project, job, completed outputs and access.") from exc
        if preview:
            data,rows,read = data
            data['gallery'] = self.gallery.register(params,data,rows,read,previous,replace)
        if folder is None and 'root' not in params:
            data['job_url'] = self.url(data['project'],data['workspace'],data['job'])
        if folder is None and data.get('mode')=='particle' and data.get('native_shape'):
            import teach_yolo as y
            shape = [n//data['bin'] for n in data['native_shape']]
            grid,_ = y.geometry(shape,params['diameter']/(data['native_psize_A']*data['bin']))
            gib = y.grid_bytes([grid]*data['training'],training=True)/2**30
            if gib >= 4:
                data.setdefault('warnings',[]).append(
                    f'YOLO may need about {gib:.1f} GiB if you label all training images. '
                    'Check the particle diameter and consider labelling fewer fields.')
        if resolved and self.gallery.outputs(data if folder is None else data['review'])!=resolved[1]:
            raise ValueError('The source changed. Preview the images again.')
        return data

    def install(self,options,local=None,resolved=None,*,pretrained=None):
        dest = self.root/name_of(options['name'])
        if dest.exists():
            raise ValueError('Choose a fresh sample name')
        encoder = self.check_encoder(options.get('encoder','cnn'))
        n,training = self.sample_counts(options,local=bool(local))
        with tempfile.TemporaryDirectory(dir=self.root,prefix='.setup-') as tmp:
            stage = Path(tmp)/dest.name
            stage.mkdir()
            data = stage/'data'
            if local:
                local = Path(local).resolve()
                manifest = read_json(local/'manifest.json')
                data.symlink_to(local,target_is_directory=True)
            elif pretrained:
                manifest = pretrained.export(data)
            else:
                manifest = self.cryosparc_sample(options,data,resolved=resolved)
            descriptor(stage,manifest,options['diameter_A'],training,options.get('seed') is True,n,encoder)
            if manifest.get('bridge')=='relion' and not local:
                from relion_bridge import project_dir
                resolved_project=project_dir(self.relion_root,manifest['project'])
                manifest['root_id']=sha256(str(self.relion_root).encode()).hexdigest()
                manifest['project_id']=sha256(str(resolved_project).encode()).hexdigest()
                write_json(data/'manifest.json',manifest)
            device = self.interactive_device(manifest)
            if manifest.get('review',{}).get('mode')!='filament':
                # One labelled field must fit. The training count is an upper
                # limit, so recheck the actual labelled set on each new fit.
                import teach_yolo as y
                first = manifest['images'][0]
                grid,_ = y.geometry(first['shape'],options['diameter_A']/first['psize_A'])
                y.check_grid([grid],device,training=True)
            s = open_sample(stage,device,self.steps,self.encoder_weights,
                            progress=partial(self.load_progress,'previews'))
            if pretrained:
                pretrained.attach(s)
            stage.rename(dest)
            if s.encoder=='filament':
                s = open_sample(dest,device,self.steps,self.encoder_weights)
            else:
                s.real,s.data,s.directory,s.path = dest,dest/'data',dest/'models',dest/'session.json'
        self.activate(s)
        if pretrained:
            return pretrained.message()
        if s.encoder=='filament':
            return f'Prepared {s.n} micrographs. Trace filaments on the first image and refit the model.'
        return f'Prepared {s.n} micrographs. Open Train & preview to mark particles and train YOLO.'

    def activate(self,s):
        runs = {}
        for path in sorted((s.real/'runs').glob('*/status.json')):
            record = read_json(path)
            if record['status'] in ('queued','running','verifying'):
                verifying = record['status']=='verifying'
                record.update(status='failed' if verifying else 'paused',
                              error=('Server stopped during save. Resume to check the RELION export.' if is_relion(s)
                                     else 'Server stopped during save. Check the job in CryoSPARC before retrying.')
                              if verifying else 'Server stopped. Resume from the last complete batch.')
                write_json(path,record)
            runs[path.parent.name] = record
        with self.lock:
            if is_relion(s):
                s.relion_warning=self.relion_warning(s)
            s.pretraining = (read_json(s.real/'pretrain.json') if (s.real/'pretrain.json').is_file() else None)
            write_json(self.root/'.active',s.real.name)
            if self.neural_engine:
                self.neural_engine.invalidate()
            self.sample,self.runs = s,runs
            self.device = s.device

    def open(self,name):
        folder = self.root/name_of(name)
        self.check_encoder(read_json(folder/'sample.json').get('encoder','cnn'))
        device = self.interactive_device(read_json(folder/'data'/'manifest.json'))
        self.activate(open_sample(folder,device,self.steps,self.encoder_weights,
                                  progress=partial(self.load_progress,'previews')))
        return 'Opened '+name

    def decorate(self,s,r):
        row = r.copy()
        row.setdefault('encoder','cnn')
        for name,key in (('job_url','cs_job'),('inspect_url','inspect_job')):
            url = self.url(s.manifest['project'],r.get('workspace'),r.get(key))
            if url:
                row[name] = url
        return row

    def teaching_session(self,s):
        if self.teaching is not None and self.teaching.owner is s:
            return self.teaching.current

    def status(self):
        with self.lock:
            s = self.sample
            view = None
            if s:
                m = s.manifest
                review = m.get('review',{})
                teach = self.teaching_session(s)
                view = dict(name=s.real.name,project=m['project'],job=m['job']+':'+m['group'],
                            unet=teach.preview_unet if teach else None,review_available=s.review_available,
                            template=teach.preview_template if teach else None,
                            workspace=review.get('workspace'),count=review.get('count'),can_inspect=review.get('can_inspect'),
                            job_url=self.url(m['project'],review.get('workspace'),m['job']),
                            encoder=s.encoder,mode=s.config.get('mode','particle'),
                            denoised=m.get('sources',{}).get('denoised'),diameter_A=s.diameter,fields=s.n)
                if self.filaments:
                    f=filament_view(self.filaments)
                    view.update(filament=f,spacing_A=s.config['spacing_A'],training=1,threshold=f['threshold'],
                                version=f['version'],trained=bool(f['trained_count']),model=f['method'],
                                strong=False,overlap=False,pending=f['pending'],reviewed=0,min_threshold=0.)
                else:
                    from teach_yolo import availability
                    available, reason = availability(self.device,start_model=teach.start_model if teach else None)
                    view['saved_training_picks'] = (sum(len(s.refs[i]) for i in s.training_fields)
                                                    if m.get('sources',{}).get('references') else 0)
                    view.update(yolo=teach.preview_yolo if teach else None,
                                yolo_export_threshold=YOLO_EXPORT_THRESHOLD,
                                pretraining=getattr(s,'pretraining',None),
                                yolo_available=available, yolo_reason=reason)
                    if self.neural_engine and view['yolo'] and not view['yolo'].get('species'):
                        view['neural_engine'] = self.neural_engine.status(view['yolo']['model_id'])
                    view.update(masks=m.get('sources',{}).get('mask'),
                                mask_usable=review.get('mask_usable'),mask_warnings=review.get('mask_warnings',[]))
                    view.update(overlap=bool(overlap_profile(s)),min_threshold=s.min_threshold,
                                strong=s.strong,strong_used=s.strong_used,
                                training=len(s.training_fields),trained=bool(s.key),version=s.version,
                                threshold=s.worker.threshold,model=f'Fit {s.rounds}' if s.key else 'Untrained',
                                reviewed=len(s.export(s.version)['picks']),pending=s.pending)
                if is_relion(s):
                    view.update(bridge='relion',job=m['job'],job_url=None,source_available=self.relion_enabled(s),
                                relion_warning=s.relion_warning)
            sources=self.connected or self.relion_root is not None
            return dict(connected=self.connected,probe=sources,filament_mode=sources,
                        cuda=torch.device(self.device).type=='cuda',
                        mps=torch.device(self.device).type=='mps',
                        relion=self.relion_root.name if self.relion_root else None,
                        can_pretrain=self.connected,
                        pretraining=self.pretraining.status() if self.pretraining else None,loading=self.loading,
                        auto_masks=self.connected,gallery=sources,max_sample_images=cs.MAX_SAMPLE_IMAGES,
                        web_url=self.web_url,samples=self.names(),sample=view,
                        encoders=encoders.available_encoders(self.encoder_weights),
                        busy=self.busy or ('Training model' if self.training() else None),
                        runs=[self.decorate(s,v) for v in reversed(list(self.runs.values()))],error=self.error,result=self.result)

    def load_progress(self,field,done,total):
        # Publish a new snapshot so a concurrent status response stays consistent.
        with self.lock:
            if self.loading is not None:
                self.loading = {**self.loading,field:done,'total':total}

    def submit(self,title,func,*args,loading=None):
        self.busy,self.error,self.result = title,None,None
        self.loading = loading
        def work():
            result = error = None
            try:
                result = func(*args)
            except Exception as exc:
                error = str(exc) or type(exc).__name__
            finally:
                with self.lock:
                    self.result,self.error,self.busy = result,error,None
                    self.loading = None
        self.jobs.submit(work)

    def update(self,folder,**changes):
        with self.lock:
            run = self.runs[folder.name]
            run.update(changes)
            write_json(folder/'status.json',run)

    def freeze(self,s,req,folder,job,denoised,workspace):
        teach = req.get('encoder') in TEACH_MODELS
        filament = req.get('encoder')=='filament'
        gap = score_gap(req)
        if teach or filament:
            score = req['threshold']
            if type(score) not in (int,float) or not 0<=score<=1 or score!=round(score,2):
                raise ValueError('Choose a score from 0 to 1 in steps of 0.01')
            if req.get('species') is not None and score<.01:
                raise ValueError('Use a joint YOLO cutoff of at least 0.01.')
        elif not valid_threshold(req['threshold'],s.min_threshold):
            raise ValueError(f'Choose a score from {s.min_threshold:.2f} to 0.99')
        else:
            self.check_encoder(s.encoder)
        limit = req.get('limit')
        if 'neural_engine' in req and type(req['neural_engine']) is not bool:
            raise ValueError('Invalid Neural Engine preference.')
        # Capture readiness at launch, before copying the frozen model to disk.
        status = (self.neural_engine.status(req['model_id'])
                  if self.neural_engine and req.get('encoder')=='yolo' and req.get('model_id') else None)
        if limit is not None and (type(limit)!=int or limit<1 or not (self.connected or is_relion(s))):
            raise ValueError('Use a positive image count for a limited run')
        profile=None if teach or filament else overlap_profile(s)
        score_overlap=bool(profile and denoised in (profile['denoised'],profile['denoised'].split(':')[0]))
        record = dict(name=folder.name,encoder=s.encoder,scored=True,overlap=score_overlap,weighted=not score_overlap,limit=limit,job=job,denoised=denoised,workspace=workspace,cs_job=None,
                      published=None,status='queued',done=0,total=0,picks=0,seconds=0,rate=0,error=None,
                      threshold=req['threshold'],version=req['version'],model=None if filament else f'Fit {s.rounds} · v{s.version}')
        if not filament and s.strong and not teach:
            record.update(strong=True,strong_used=s.strong_used)
        folder.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent,prefix='.freeze-') as tmp:
            stage = Path(tmp)/'run'
            stage.mkdir()
            if filament:
                import filament_production
                model = filament_production.snapshot(s.session,stage,version=req['version'],model_id=req['model_id'])
                axes = filament_axes(s,req)
                record.update(model='Filament '+model['method'],spacing_A=model['spacing'],weighted=False,
                              min_length_A=model['min_length_A'],join=model['join'],**axes,
                              tracks=0,**{k:model[k] for k in ('model_id','method','input','diameter','trained_count')})
            elif req.get('encoder')=='template':
                import template_production
                model = template_production.snapshot(self.teaching_session(s),stage,version=req['version'],
                        input_kind=req['input'],model_id=req['model_id'],highpass=req['highpass'])
                record.update(encoder='template',model='Templates · '+model['model_id'][:10],
                              **{k:model[k] for k in ('version','model_id','input','diameter','fields',
                                 'positives','negatives','strokes','stroke_templates','angles','highpass')})
            elif req.get('encoder')=='yolo':
                import yolo_production
                session = self.teaching_session(s)
                model = yolo_production.snapshot(session,stage,version=req['version'],
                                                input_kind=req['input'],model_id=req['model_id'],
                                                ranking=req.get('ranking','yolo'),species=req.get('species'))
                if 'species_id' in model:
                    idx = model['species_id']
                    record.update(species_id=idx,species_name=model['species'][idx]['name'],
                                  species_positives=model['species_counts'][idx])
                record.update(encoder='yolo',model='YOLO11n · '+model['model_id'][:10],
                              ranking=model.get('ranking'),
                              junk_fields=model.get('junk_fields',0),junk_pixels=model.get('junk_pixels',0),
                              **{k:model[k] for k in ('version','model_id','input','diameter','fields',
                                                     'positives','negatives','strokes')})
            elif teach:
                import teach_production
                model = teach_production.snapshot(self.teaching_session(s),stage,version=req['version'],
                                input_kind=req['input'],model_id=req['model_id'])
                count = model.get('expected_count')
                label = f'PU U-Net · {count} per image' if count is not None else 'U-Net'
                record.update(encoder='unet',model=label+' · '+model['model_id'][:10],pu_count=count,
                              **{k:model[k] for k in ('version','model_id','input','diameter','fields',
                                                     'positives','negatives','strokes','regions')})
            else:
                s.snapshot(stage/'model.npz')
                record.update(diameter=s.diameter,input=s.config['input'])
            if use_gap_power(s,req,model if teach else None):
                record.update(score_gap_power=True,weighted=False)
            isolation=None
            if score_overlap:
                isolation=checksum(s.real/'isolation'/'profile.json')
                verify_profile(s.real/'isolation',isolation)
                shutil.copytree(s.real/'isolation',stage/'isolation')
                verify_profile(stage/'isolation',isolation)
            cfg = dict(sample=s.identity,scored=True,isolation=isolation,limit=limit,version=record['version'],recipe=RECIPE,project=s.manifest['project'],
                       diameter=record['diameter'],bin=s.manifest['bin'],psize=s.psize,job=job,denoised=denoised,
                       threshold=req['threshold'],connected=self.connected,workspace=workspace,weighted=record['weighted'],
                       weights=checksum(stage/'model.npz'))
            if is_relion(s):
                create=req.get('create_relion') is True
                cfg.update(bridge='relion',connected=False,create_relion=create)
                record.update(bridge='relion',create_relion=create)
            elif filament:
                freeze_training(stage,cfg,record,filament_production.training_picks(s.session,model,s.manifest))
            elif req.get('encoder')=='yolo':
                freeze_training(stage,cfg,record,yolo_production.training_picks(session,model,s.manifest))
            if filament:
                cfg.update(encoder='filament',filament=model,**axes)
            elif teach:
                cfg.update(encoder=record['encoder'],teach=model)
                if status and not model.get('species'):
                    # Freeze the execution path with the reviewed model. A run started
                    # during preparation must stay on Metal, including after resume.
                    prefer = req.get('neural_engine', True)
                    use_coreml = prefer and not model.get('ranking') and not model.get('mixed') and status['state']=='ready'
                    cfg['neural_engine'] = use_coreml
                    record['prefer_neural_engine'] = prefer
                    if use_coreml:
                        record['inference_label'] = neural_engine.CORE
                    if prefer and not use_coreml and not model.get('ranking'):
                        record['inference_note'] = ('Core ML was still preparing at launch.'
                                                    if status['state']=='preparing' else status['message'])
                if gap is not None:
                    cfg['min_score_gap'] = record['min_score_gap'] = gap
                if record.get('score_gap_power'):
                    cfg['score_gap_power'] = True
            elif s.encoder!='cnn':
                cfg['encoder'] = s.encoder
            if not filament and s.strong and not teach:
                cfg.update(strong=True,strong_used=s.strong_used)
            write_json(stage/'config.json',cfg)
            record['config'] = checksum(stage/'config.json')
            write_json(stage/'status.json',record)
            stage.rename(folder)
        self.runs[folder.name] = record

    def batch(self,s,folder,requested=None):
        record = self.runs[folder.name]
        resources = ExitStack()
        try:
            cfg = read_json(folder/'config.json')
            encoder = cfg.get('encoder','cnn')
            gap_power = cfg.get('score_gap_power',False)
            if (encoder not in (s.encoder,*TEACH_MODELS) or cfg['sample']!=s.identity or checksum(folder/'config.json')!=record['config']
                    or cfg['recipe']!=RECIPE or checksum(folder/'model.npz')!=cfg['weights']):
                raise ValueError('Model or sample changed since this run was created')
            if gap_power is not record.get('score_gap_power',False):
                raise ValueError('Local Power settings changed since this run was created.')
            coreml = cfg.get('neural_engine', False)
            if coreml and (encoder!='yolo' or not self.neural_engine or self.neural_engine.issue
                           or self.connected or torch.device(self.device).type!='mps'):
                raise ValueError('This run started on the Neural Engine. Resume with Core ML enabled on the Mac or start a new run.')
            training = frozen_training(folder,cfg)
            kind = 'denoised' if cfg['denoised'] else 'raw'
            if encoder=='filament':
                model = cfg['filament']
                if (model['identity']!=s.session.identity or model['input']!=kind or model['psize_A']!=cfg['psize']
                        or model['diameter']!=cfg['diameter'] or cfg['version']!=model['version']
                        or model['spacing']!=s.config['spacing_A']):
                    raise ValueError('Filament model does not match this session, sampling or input.')
            elif encoder in TEACH_MODELS:
                model = cfg['teach']
                if (model['identity']!=s.identity[1] or model['input']!=kind or model['psize_A']!=cfg['psize']
                        or model['diameter']!=cfg['diameter'] or cfg['version']!=model['version']):
                    raise ValueError('The frozen Teach model does not match this sample, sampling or input.')
            else:
                self.check_encoder(encoder)
            if is_relion(s):
                if cfg.get('bridge')!='relion' or cfg['workspace'] or cfg['denoised'] or cfg['connected']:
                    raise ValueError('The run does not match the RELION sample.')
                manifest,read = self.relion_source(s,cfg['job'],cfg['diameter'],cfg.get('limit'))
                from relion_bridge import extraction_warning
                self.update(folder,relion_advice=extraction_warning(manifest['images']))
            elif cfg['connected']:
                if not self.connected:
                    raise ValueError('Reopen in CryoSPARC mode to resume this run')
                manifest,read = cs.open_source(cfg['project'],cfg['job'],bin=cfg['bin'],denoised=cfg['denoised'],
                                               diameter=cfg['diameter'],limit=cfg.get('limit'),instance_info=self.info)
            else:
                manifest = read_json(s.data/'manifest.json')
                def read(index):
                    return local_plane(s.data,manifest['images'][index],kind)
            cs.validate_manifest(manifest,cfg['project'])
            items = manifest['images']
            if (manifest['bin']!=cfg['bin'] or
                    any(not math.isclose(row['psize_A'],cfg['psize'],rel_tol=1e-5) for row in items)):
                raise ValueError('Production sampling differs from training. Use matching micrographs.')
            if cfg['connected'] and bool(manifest['sources'].get('denoised'))!=bool(cfg['denoised']):
                raise ValueError('Production input differs from the reviewed image type.')
            mp = folder/'manifest.json'
            if mp.exists():
                saved = read_json(mp)
                if saved!=manifest:
                    if is_relion(s):
                        # open_source already checked each resolved file. Explain
                        # changed images without another filesystem scan.
                        from relion_bridge import check_revision
                        for old, current in zip(saved['images'], items):
                            if old['uid'] == current['uid']:
                                check_revision(old, current['image_revision'])
                    raise ValueError('Production source changed. Start another run.')
                del saved
            elif (folder/'picks.commit.json').exists() or (folder/'picks.jsonl').exists():
                raise ValueError('The original source manifest is missing. Start a new run.')
            else:
                write_json(mp,manifest)
            axes = scorer = net = predict = replicas = None
            if encoder in ('filament','yolo'):
                if encoder=='filament':
                    import filament_production
                    axes = filament_axes(s,cfg)
                    if any(row['shape']!=model['shape'] for row in items):
                        raise ValueError('Select matching filament image dimensions.')
                    def restore(device):
                        return filament_production.load(folder,model,device,keep_curve=is_relion(s))
                else:
                    import yolo_production
                    def bind(mid, net):
                        return resources.enter_context(self.neural_engine.production(mid, net))
                    def restore(device):
                        return yolo_production.load(folder,model,device,
                            min_score_gap=cfg.get('min_score_gap'),score_gap_power=gap_power,
                            **({'bind_coreml':bind} if coreml else {}))
                # Re-query the local worker on every launch/resume, including
                # automatic single GPU. Never trust a cached or browser list.
                saved = record.get('gpu_keys') if requested is None else None
                if (requested is None and saved is None and
                        (record.get('gpu_ids') or record.get('gpu_labels') or
                         (record['done'] and torch.device(self.device).type in ('cuda','mps')))):
                    raise ValueError('This run predates GPU identity checks. Choose devices again in Resume.')
                cards = production_devices.select(self.device,self.connected and not is_relion(s),
                                                  self.info,requested or None,saved=saved)
                self.update(folder,gpu_ids=[c.id for c in cards] or None,
                            gpu_keys=[c.key for c in cards],gpu_labels=[c.label for c in cards])
                if cards:
                    replicas = []
                    for card in cards:
                        if self.paused.is_set():
                            raise Paused('Paused before loading the model')
                        with gpu_scheduler.slot(
                                'production', cancel=self.paused, device=card.device) as granted:
                            if not granted:
                                raise Paused('Paused before loading the model')
                            replica = restore(card.device)
                            replica.device = card.device
                            replicas.append(replica)
                else:
                    with gpu_scheduler.slot('production', cancel=self.paused) as granted:
                        if not granted:
                            raise Paused('Paused before loading the model')
                        predict = restore(self.device)
            else:
                with gpu_scheduler.slot('production', cancel=self.paused, device=self.device) as granted:
                    if not granted:
                        raise Paused('Paused before loading the model')
                    if encoder=='template':
                        import template_production
                        predict = template_production.load(folder,model,self.device)
                    elif encoder=='unet':
                        import teach_production
                        predict = teach_production.load(folder,model,self.device)
                    elif encoder=='cnn':
                        net = load(folder/'model.npz',self.device).to(memory_format=torch.channels_last)
                    else:
                        net = encoders.load_inference(encoder,folder/'model.npz',self.device,self.encoder_weights)
                    if cfg.get('isolation'):
                        from isolation import OverlapEnsemble
                        verify_profile(folder/'isolation',cfg['isolation'])
                        scorer=OverlapEnsemble(folder/'isolation',self.device)
            batch_size,readers,prefetch = self.batch_size,1,True
            if encoder=='yolo':
                if cfg['connected'] or is_relion(s):
                    readers = 2 if cfg['denoised'] else 4
                batch_size,readers,prefetch = yolo_production.memory_plan(
                    model,items,[c.device for c in cards],batch_size,readers)
            workspace = cfg['workspace']
            self.update(folder,total=len(items),status='running',**(axes or {}))
            if self.paused.is_set():
                raise Paused('Paused before inference')
            context = (cs.live_run(cfg['project'],workspace,manifest,instance_info=self.info,
                       scored=cfg.get('scored',False),overlap=scorer is not None,weighted=cfg.get('weighted',False),
                       filament=encoder=='filament',filament_axes=axes,score_gap_power=gap_power,training=training,
                       title=f"{run_title(s,folder,cfg)} · {cfg['job']}")
                       if workspace else nullcontext())
            with context as run:
                if run:
                    self.update(folder,cs_job=run.uid,density=bool(cfg.get('scored') and scorer is None
                                                                  and encoder!='filament' and not gap_power))
                    if cfg.get("strong"):
                        run.job.log(f"Strong corrections enabled with {cfg['strong_used']} training rejections.")
                    if scorer is not None:
                        run.job.log("Isolation ensemble SHA-256 "+cfg['isolation'])
                    run.job.log(self.model_log(cfg))
                    if record.get('gpu_labels'):
                        run.job.log("YOLO inference on " + ", ".join(record['gpu_labels']))
                start,base = monotonic(),record['seconds']
                initial = None
                skipped = {}
                def progress(done,total,picks,tracks=None):
                    nonlocal initial
                    elapsed = monotonic()-start
                    if initial is None:
                        initial,elapsed = done,0.
                    warning = {}
                    if len(skipped) != record.get('skipped', 0):
                        warning = dict(skipped=len(skipped),
                                       skip_warning=cs.skip_summary(skipped, items) if skipped else None)
                    self.update(folder,done=done,total=total,picks=picks,seconds=base+elapsed,**warning,
                                **({'tracks':tracks} if tracks is not None else {}),
                                rate=(done-initial)/elapsed if elapsed else 0)
                    if run:
                        run.progress(done,total,picks,elapsed)
                complete = batch_runner.run(folder,manifest,read,net,diameter=cfg['diameter'],
                        threshold=cfg['threshold'],paused=self.paused,progress=progress,batch_size=batch_size,prefetch=prefetch,
                        read_workers=readers,predict_planes=replicas,skipped=skipped,
                        overlap_scorer=scorer,predict_plane=predict,
                        spacing=model['spacing'] if encoder=='filament' else None,filament_axes=axes)
                if not complete:
                    raise Paused('Paused with the local checkpoint saved. Resume in the browser.')
                if run:
                    self.update(folder,status='verifying')
                    run.finish(folder/'picks.jsonl',cfg['diameter'])
                elif is_relion(s):
                    import relion_export
                    from relion_bridge import project_dir, verify_images
                    self.update(folder,status='verifying')
                    verify_images(project_dir(self.relion_root,manifest['project']),items)
                    output=relion_export.export(folder,manifest,folder/'relion')
                    self.update(folder,relion_output=output)
                    if cfg.get('create_relion'):
                        self.publish_relion(s,folder)
            self.update(folder,status='completed',published=record['cs_job'] if workspace else None,
                        can_inspect=bool(record['picks'] and workspace and getattr(run,'has_exposures',False)))
            if not record['picks'] and not is_relion(s):
                return (f"{folder.name} completed with no detections. "
                        "Start a new run with a lower cutoff or less restrictive filters.")
            if record.get('relion_job'):
                return f"Published {record['picks']:,} picks to {record['relion_job']['coordinates']}."
            if record.get('relion_error'):
                return f"{folder.name} completed. Check the RELION publication below."
            if encoder=='filament':
                return f"{folder.name} completed with {record['tracks']:,} filaments and {record['picks']:,} segments."
            return f"{folder.name} completed with {record['picks']:,} picks."
        except Paused as exc:
            self.update(folder,status='paused')
            return str(exc)
        except Exception as exc:
            self.update(folder,status='failed',error=str(exc))
            raise
        finally:
            resources.close()

    @staticmethod
    def model_log(cfg):
        kind = 'denoised' if cfg.get('denoised') else 'aligned'
        label = cfg.get('encoder','cnn')
        if label=='filament':
            model=cfg['filament']
            origin = (f"Fine-tuned from {model['start_model']}. " if model.get('start_model') else "")
            join=model.get('join',{})
            policy=("Joining ignores review rejections." if join.get('ignore_rejections') else
                    "Rejected paths block joins on matching images, including test images.")
            joining=(f"Join fragments on, maximum gap {join['max_gap']:g} filament widths, "
                     f"stiffness {join['stiffness']:g}. {policy} "
                     if join.get('enabled') else "Join fragments off. ")
            return (f"Filament {model['method']}, revision {model['version']}, {model['trained_count']} training traces "
                    f"on exposure {model['training_uid']}. Input {kind}, width {model['diameter']:g} Å, "
                    f"spacing {model['spacing']:g} Å, cutoff {cfg['threshold']:g}. Model SHA-256 {cfg['weights']}. "
                    f"{origin}{joining}Minimum filament length {model.get('min_length_A',0):g} Å. "
                    "Automatic predictions only, with centreline smoothing.")
        if label=='template':
            model = cfg['teach']
            label = (f"Teach templates {model['model_id']}, {model['positives']} centres, "
                     f"{model['negatives']} rejections, {model['stroke_templates']} brush templates "
                     f"from {model['strokes']} strokes on {model['fields']} training images. "
                     f"{model['angles']} rotations, background removal {'on' if model['highpass'] else 'off'}. "
                     "NCC is the maximum positive correlation after the rejection penalty")
        elif label=='yolo':
            model = cfg['teach']
            origin = (f" Fine-tuned from {model['start_model']}." if model.get('start_model') else "")
            masks = (f" Weak CryoSPARC junk negatives from {model['junk_fields']} training images."
                     if model.get('junk_fields') else "")
            training = ("Saved detector applied unchanged." if model.get('preview_only') else
                        f"{model['positives']} centres, {model['negatives']} rejections, {model['strokes']} strokes "
                        f"on {model['fields']} training images.{origin}{masks}")
            factors=model.get('ranking','')
            scoring='detector confidence'
            if factors:
                terms=', '.join(text for key,text in [('J','junk'),('P','target views'),('C','rejections')]
                                if key in factors)
                scoring=f"combined score adjusted for {terms}. The cutoff uses original YOLO confidence"
            label = (f"Teach YOLO11n {model['model_id']}, {training} NCC records {scoring}. "
                     "Local power records score-weighted density of nearby picks")
            if 'species_id' in model:
                idx = model['species_id']
                name = model['species'][idx]['name']
                label = (f"Joint YOLO11n · {name} only (class {idx+1} of {len(model['species'])}, "
                         f"{model['species_counts'][idx]} labelled centres). Model {model['model_id']}. "
                         f"Across all species, {training} NCC records confidence for {name}. ")
                gap = cfg.get('min_score_gap')
                if cfg.get('score_gap_power'):
                    label += ("Local Power encodes the signed score gap. All candidates passing the "
                              "confidence cutoff are retained for species filtering in Inspect Particle Picks")
                else:
                    label += "Local power uses score-weighted density within this species"
                    if gap is None:
                        label += ". Species scored independently"
                    else:
                        label += f". Exclusive species, minimum score gap {gap:g}. Ties are excluded"
                if cfg.get('score_gap_power') or gap is not None:
                    label += (". The strongest competing score includes other trained species at the same "
                              "centre and nearby peaks within 0.4 times the smaller diameter, before cutoffs")
        elif label=='unet':
            model = cfg['teach']
            label = (f"Teach U-Net {model['model_id']}, {model['positives']} centres, "
                     f"{model['negatives']} rejections, {model['strokes']} strokes, "
                     f"{model['regions']} complete regions on {model['fields']} training images")
            if 'expected_count' in model:
                label += f". Positive-unlabeled training with {model['expected_count']} expected particles per image"
        return (f"Frozen revision {cfg['version']}, {label}. Input {kind}, score ≥ {cfg['threshold']:.2f}, "
                f"diameter {cfg['diameter']:g} Å, {cfg['psize']:g} Å/px. Model SHA-256 {cfg['weights']}. "
                "The particles output contains model predictions only.")

    def approved(self,req):
        if not self.connected or req.get('confirm') is not True:
            raise ValueError('Explicit confirmation in a connected session is required for a CryoSPARC write')
        return cs.ident(req['workspace'],'W')

    def relion_enabled(self,s):
        return bool(self.relion_root and
                    s.manifest.get('root_id')==sha256(str(self.relion_root).encode()).hexdigest())

    def relion_project(self,s):
        from relion_bridge import project_dir
        if not self.relion_enabled(s):
            raise ValueError('Reopen the original RELION project directory.')
        directory=project_dir(self.relion_root,s.manifest['project'])
        if sha256(str(directory).encode()).hexdigest()!=s.manifest.get('project_id'):
            raise ValueError('The original RELION project could not be verified. Reload the sample from source.')
        return directory

    def relion_warning(self,s):
        if os.environ.get('LIVE_PICKER_SERVER_WORKER'):
            return 'Shared RELION access is read-only. Use personal mode to create jobs.'
        import relion_job
        try:
            return relion_job.unavailable(self.relion_project(s))
        except (ValueError,OSError) as exc:
            return str(exc)

    def check_relion_write(self,s,job):
        import relion_job
        reason=self.relion_warning(s)
        if reason:
            raise ValueError(reason)
        try:
            relion_job.input_star(self.relion_project(s),job)
        except ValueError as exc:
            raise ValueError(f'{exc} Uncheck the External job option to export STAR files privately.') from exc

    def publish_relion(self,s,folder):
        import relion_job
        try:
            reason=self.relion_warning(s)
            if reason:
                raise ValueError(reason)
            r=self.runs[folder.name]
            manifest=read_json(folder/'manifest.json')
            cfg=read_json(folder/'config.json')
            if (r['config']!=checksum(folder/'config.json') or cfg['sample']!=s.identity or
                    cfg['project']!=s.manifest['project'] or cfg['job']!=manifest['job'] or
                    cfg.get('bridge')!='relion' or manifest.get('bridge')!='relion'):
                raise ValueError('Run settings changed. Verify the original sample.')
            cs.validate_manifest(manifest,s.manifest['project'])
            result=relion_job.publish(folder,self.relion_project(s),manifest)
        except Exception as exc:
            # Inference and the portable STAR export are complete. Keep both
            # available even when the project is busy or has moved.
            self.update(folder,relion_error=str(exc) or type(exc).__name__)
            return 'Picks saved. Check the RELION publication below.'
        self.update(folder,relion_job=result,relion_error=None)
        return f"Published {r['picks']:,} picks to {result['coordinates']}."

    def relion_source(self,s,job,diameter,limit):
        if not self.relion_enabled(s):
            raise ValueError('Reopen the original RELION project directory to use this sample.')
        if s.manifest.get('project_id'):
            self.relion_project(s)
        from relion_bridge import open_source
        m,read = open_source(root=self.relion_root,project=s.manifest['project'],job=job,
                             diameter=diameter,bin=s.manifest['bin'],limit=limit)
        if job==s.manifest['job']:
            if m['star_sha256']!=s.manifest['star_sha256']:
                raise ValueError('The source STAR changed. Create a new sample to review the current images.')
            if any(m['images'][row['source_index']]['uid']!=row['uid'] for row in s.rows
                   if row['source_index']<len(m['images'])):
                raise ValueError('A RELION source alias changed. Create a new sample to review the current images.')
        return m,read

    def probe_run(self,s,req):
        if (not self.connected and not is_relion(s)) or req.get('sample')!=s.real.name:
            raise ValueError('Select this sample on a connected server.')
        limit=req.get('limit')
        if limit is not None and (type(limit) is not int or limit<1):
            raise ValueError('Choose a positive image limit or leave it blank.')
        encoder=req.get('encoder')
        score_gap(req)
        if encoder not in (s.encoder,*TEACH_MODELS) or (self.filaments and encoder!='filament'):
            raise ValueError('Select the current model.')
        model=self.status()['sample'].get(encoder) if encoder in TEACH_MODELS else s.config
        if not model or req.get('input')!=model['input'] or bool(req.get('denoised'))!=(model['input']=='denoised'):
            raise ValueError('Select the same input type as the trained model.')
        use_gap_power(s,req,model)
        diameter = model.get('diameter',s.diameter)
        if encoder=='yolo':
            import yolo_production
            row = yolo_production.selected_species(model,req.get('species'))
            if row:
                diameter = row['diameter_A']
        project=s.manifest['project']
        try:
            if is_relion(s):
                if req.get('create_relion') is True:
                    self.check_relion_write(s,req['job'])
                m,_=self.relion_source(s,req['job'],diameter,limit)
                eligible=False
            else:
                m,eligible=cs.open_source(project,source(req['job']),bin=s.manifest['bin'],
                  diameter=diameter,limit=limit,denoised=source(req['denoised']) if req.get('denoised') else None,
                  instance_info=self.info,probe=True)
        except (ValueError,RuntimeError,OSError):
            raise
        except Exception as exc:
            raise ValueError('Check the production job, exposure group and project access.') from exc
        items=m['images']
        shape,pixel=batch_runner._geometry(items,m['bin'])
        if not math.isclose(pixel,s.psize,rel_tol=1e-5):
            raise ValueError(f'Production sampling {pixel:g} Å/px differs from training at {s.psize:g} Å/px.')
        if self.filaments and list(shape)!=self.filaments.shape:
            raise ValueError('Select matching filament image dimensions.')
        if is_relion(s):
            from relion_bridge import extraction_warning
            warnings = list(filter(None,[extraction_warning(items)]))
        elif self.filaments and not eligible:
            raise ValueError('Select matching dimensions with CTF and microscope metadata for filament publication.')
        else:
            warnings=[] if eligible else ['Missing CTF or microscope metadata for Inspect Particle Picks.']
        return dict(project=project,job=m['job'] if is_relion(s) else m['job']+':'+m['group'],denoised=m['sources'].get('denoised'),
                    count=len(items),can_inspect=eligible,native_shape=items[0]['native_shape'],
                    native_psize_A=items[0]['native_psize_A'],bin=m['bin'],
                    warnings=warnings)

    def publish(self,s,folder,workspace,picks):
        details = {}
        axes = {}
        if folder:
            r=self.runs[folder.name]
            cfg=read_json(folder/'config.json')
            if checksum(folder/'config.json')!=r['config'] or cfg['sample']!=s.identity:
                raise ValueError('Saved run configuration changed')
            if checksum(folder/'picks.jsonl')!=read_json(folder/'picks.commit.json')['sha256']:
                raise ValueError('Saved picks changed')
            path,data = folder/'picks.jsonl',folder
            if cfg.get('encoder')=='filament':
                from filament_native import axis_config
                axes = axis_config(cfg)
            if cfg.get('score_gap_power',False) is not r.get('score_gap_power',False):
                raise ValueError('Saved Local Power settings changed.')
            details.update(log=self.model_log(cfg),training=frozen_training(folder,cfg),
                           weighted=cfg.get('weighted',False),filament=cfg.get('encoder')=='filament',
                           score_gap_power=cfg.get('score_gap_power',False),
                           created=lambda job,eligible:self.update(folder,workspace=workspace,
                               cs_job=job,has_exposures=eligible))
        else:
            path,data = s.real/f"review-{picks['version']}.json",s.data
            write_json(path,picks)
        job = cs.publish_picks(s.manifest['project'],workspace,data,path,publish=True,instance_info=self.info,
                               diameter=cfg['diameter'] if folder else s.diameter,
                               title=run_title(s,folder,cfg) if folder else 'Live picker · '+s.real.name+' · Reviewed',**details)
        if folder:
            self.update(folder,published=job,cs_job=job,workspace=workspace,can_inspect=bool(r.get('has_exposures')),
                        **axes,
                        density=bool(r.get('scored') and not r.get('overlap') and not r.get('score_gap_power')
                                     and r.get('encoder')!='filament'))
        return f"Published {s.manifest['project']}/{workspace}/{job}:particles"

    def inspect_picks(self,s,folder):
        r=self.runs[folder.name]
        def warn(message):
            self.update(folder,inspect_warning=message)
        def record(uid,status):
            self.update(folder,inspect_job=uid,inspect_status=status,can_inspect=False)
        uid=cs.start_inspector(s.manifest['project'],r['workspace'],r['published'],r['total'],r['picks'],
                              instance_info=self.info,created=record,scored=r.get('scored',False),
                              overlap=r.get('overlap',False),weighted=r.get('weighted',False),
                              **({'yolo':True,'on_warning':warn,'score_gap_power':r.get('score_gap_power',False)}
                                 if r.get('encoder')=='yolo' else {}),
                              **({'filament':True,'filament_power':r.get('filament_power'),
                                  'filament_ncc':r.get('filament_ncc','confidence')}
                                 if r.get('encoder')=='filament' else {}))
        return f"Inspect Particle Picks {uid} is ready."

    def handle(self,req):
        if not isinstance(req,dict):
            raise ValueError('Expected a JSON object')
        action = req['action']
        if action=='production_gpus':
            return production_devices.choices(self.device,self.connected and not is_relion(self.sample),self.info)
        if action=='projects':
            if not self.connected:
                raise ValueError('CryoSPARC is not connected.')
            return dict(projects=cs.list_projects(instance_info=self.info))
        if action=='relion_jobs':
            if not self.relion_root:
                raise ValueError('RELION is not enabled.')
            from relion_bridge import discover
            return discover(self.relion_root,req.get('project','.'))
        if req.get('bridge')=='relion' and req.get('pretrain'):
            raise ValueError('Pretraining from CryoSPARC picks requires a CryoSPARC sample.')
        with self.lock:
            s = self.sample
            if is_relion(s) and (action in ('publish','inspect','reviewed') or
                                 (action in ('probe_run','launch','resume') and (req.get('workspace') or req.get('denoised')))):
                raise ValueError('RELION samples use coordinate STAR files.')
            if action=='cancel_pretrain':
                task = self.pretraining
                if not task or task.id!=req.get('id'):
                    raise ValueError('This pretraining run is no longer active.')
                task.cancel()
                return self.status()
            if action in ('pause','resume','publish','inspect','publish_relion') and (not s or req.get('sample')!=s.real.name):
                raise ValueError('Active sample changed. Reload before continuing.')
            if action=='pause':
                run = self.runs[name_of(req['name'])]
                if run['status'] not in ('queued','running'):
                    raise ValueError('Run is no longer active')
                if run['workspace'] and req.get('confirm') is not True:
                    raise ValueError('Confirm ending the incomplete external job')
                self.paused.set()
                return self.status()
            if self.busy or self.training():
                raise ValueError('Wait for the current operation')
            if action in ('probe','probe_run','gallery'):
                try:
                    if action in ('probe','gallery'):
                        return self.cryosparc_sample(req,preview=action=='gallery')
                    if not s:
                        raise ValueError('Open a sample first')
                    return self.probe_run(s,req)
                except cs.OutputChoice as choice:
                    return dict(output_choice=choice.prompt)
            if action=='prepare' and req.get('pretrain'):
                from pretrain_setup import Pretraining
                task = Pretraining(self,req)
                self.pretraining = task
                self.submit(task.title,task.run)
            elif action=='prepare':
                # The active sample describes the previous dataset until installation succeeds.
                resolved = None
                if req.get('bridge')=='relion':
                    params=self.sample_options(req)
                    project,job=params['project'],params['job']
                else:
                    project,job = cs.ident(req['project'],'P'),source(req['job'])
                if 'gallery' in req:
                    resolved = self.gallery.resolve(req['gallery'],self.sample_options(req))
                    _,outputs = resolved
                    project,job,*_ = outputs
                if req.get('bridge')=='relion' and project=='.':
                    project=self.relion_root.name
                title = f"Preparing review images for {project} / {job} · Sample {name_of(req['name'])}"
                self.submit(title,self.install,req,None,resolved,
                            loading=dict(loaded=0,previews=0,total=None))
            elif action=='open':
                name = name_of(req['name'])
                manifest = read_json(self.root/name/'data'/'manifest.json')
                title = f"Opening {manifest['project']} / {manifest['job']}:{manifest['group']} · Sample {name}"
                # Reopening saved samples skips the source download entirely.
                self.submit(title,self.open,name,loading=dict(loaded=None,previews=0,total=None))
            elif not s:
                raise ValueError('Open a sample first')
            elif action=='publish_relion':
                folder=s.real/'runs'/name_of(req['name'])
                r=self.runs[folder.name]
                if (not is_relion(s) or req.get('confirm') is not True or r.get('relion_job')
                        or r['status']!='completed' or not r.get('relion_output')):
                    raise ValueError('Confirm publication of a complete RELION run.')
                reason=self.relion_warning(s)
                if reason:
                    raise ValueError(reason)
                self.submit('Creating RELION job',self.publish_relion,s,folder)
            elif action=='inspect':
                folder=s.real/'runs'/name_of(req['name'])
                r=self.runs[folder.name]
                if (not self.connected or req.get('confirm') is not True or r['status']!='completed'
                        or not r.get('can_inspect') or r.get('inspect_job') or not r.get('published')):
                    raise ValueError('Confirm a completed, published run with matching micrographs')
                self.submit('Opening Inspect Particle Picks',self.inspect_picks,s,folder)
            elif action in ('reviewed','publish'):
                workspace = self.approved(req)
                folder = picks = None
                if action=='reviewed':
                    if self.filaments:
                        raise ValueError('Use Run filaments to publish filament segments.')
                    picks = s.export(req['version'])
                    if not picks['picks']:
                        raise ValueError('No reviewed picks')
                else:
                    folder = s.real/'runs'/name_of(req['name'])
                    r = self.runs[folder.name]
                    if r['status']!='completed' or r['published']:
                        raise ValueError('Select a complete unpublished run')
                    if not r['picks']:
                        raise ValueError('No detections to publish. Start a new run with less restrictive filters.')
                    if r.get('cs_job'):
                        raise ValueError(f"Check {r['cs_job']} in CryoSPARC. A publication job was already created.")
                self.submit('Publishing picks',self.publish,s,folder,workspace,picks)
            elif action in ('launch','resume'):
                folder = s.real/'runs'/name_of(req['name'])
                if 'gpu_ids' in req:
                    production_devices.validate(req['gpu_ids'])
                    target = req.get('encoder') if action=='launch' else self.runs[folder.name].get('encoder')
                    if target not in ('yolo','filament') or torch.device(self.device).type not in ('cuda','mps'):
                        raise ValueError('GPU selection requires a GPU-enabled YOLO run.')
                if action=='launch':
                    view = self.status()['sample']
                    encoder = req.get('encoder',s.encoder)
                    gap = score_gap(req)
                    filters = {}
                    if encoder!='yolo' and req.get('score_gap_power',False) is not False:
                        raise ValueError('Score gap in Local Power requires a multispecies CryoSPARC run.')
                    if self.filaments:
                        from filament_join import settings as join_settings
                        from filament_session import minimum_length
                        model=view['filament']
                        if model['method']!='yolo':
                            raise ValueError('Fit YOLO on the field 1 traces before launching a new filament run.')
                        minimum = minimum_length(req.get('min_length_A',0.))
                        if minimum!=model['min_length_A']:
                            raise ValueError('Minimum length changed. Review the current filament selection.')
                        join = join_settings(req.get('join'))
                        if join!=join_settings(model['join']):
                            raise ValueError('Join settings changed. Review the current filament selection.')
                        filters = dict(min_length_A=minimum,join=join,**filament_axes(s,req))
                        if (encoder!='filament' or req.get('sample')!=s.real.name or model['pending']
                                or not model['trained_count'] or any(req.get(key)!=model[key] for key in
                                                        ('version','input','model_id','threshold'))):
                            raise ValueError('Refit and review the current filament model before launching.')
                        use_denoised = model['input']=='denoised'
                    elif encoder in TEACH_MODELS:
                        model = view[encoder]
                        if (not model or req.get('sample')!=s.real.name or
                                any(req.get(key)!=model[key] for key in ('version','input','model_id'))):
                            method = TEACH_MODELS[encoder]
                            raise ValueError(f'Open Train & preview and check the current {method} before starting.')
                        if encoder=='template':
                            if req.get('highpass') is not model['highpass']:
                                raise ValueError('Preview the selected template background setting before launching.')
                            filters = dict(highpass=model['highpass'])
                        elif encoder=='unet':
                            count = req.get('pu_count')
                            if count!=model['pu_count'] or (count is not None and type(count) is not int):
                                raise ValueError('Review the current U-Net training setting before launching.')
                            filters = dict(pu_count=count)
                        elif 'pu_count' in req or 'highpass' in req:
                            raise ValueError('Use the reviewed YOLO settings without U-Net or template options.')
                        if encoder=='yolo':
                            # A repeated launch must respect the frozen score mapping and cutoff.
                            saved = self.runs.get(folder.name,{})
                            if saved and 'neural_engine' in req and 'prefer_neural_engine' in saved:
                                filters['prefer_neural_engine'] = req['neural_engine']
                            if 'threshold' not in req:
                                req = dict(req,threshold=saved.get('threshold',YOLO_EXPORT_THRESHOLD))
                            import yolo_production
                            yolo_production.selected_species(model,req.get('species'))
                            filters['species_id']=req.get('species')
                            filters['min_score_gap']=gap
                            filters['score_gap_power']=use_gap_power(s,req,model) or None
                            filters['ranking']=yolo_production.preview_ranking(model,req.get('ranking','yolo'))
                            if saved and 'ranking' not in req:
                                filters['ranking']=saved.get('ranking')
                        use_denoised = model['input']=='denoised'
                    else:
                        if encoder!=s.encoder or req.get('version')!=s.version or not s.key:
                            raise ValueError('Review the active model before starting')
                        use_denoised = bool(view['denoised'])
                    job = req.get('job') or view['job']
                    if is_relion(s):
                        filters['create_relion']=req.get('create_relion') is True
                        if filters['create_relion']:
                            self.check_relion_write(s,job)
                        if not self.relion_enabled(s):
                            raise ValueError('Reopen the original RELION project directory.')
                    else:
                        job = source(job)
                    if not use_denoised and req.get('denoised'):
                        raise ValueError('This model requires original aligned images.')
                    denoised = source(req.get('denoised') or view['denoised']) if use_denoised else None
                    if not self.connected and not is_relion(s) and (job!=view['job'] or (use_denoised and denoised!=view['denoised'])):
                        raise ValueError('Local batches can only use the loaded sample')
                    workspace = self.approved(req) if req.get('workspace') else None
                    if not folder.exists():
                        self.freeze(s,req,folder,job,denoised,workspace)
                    elif any(self.runs[folder.name].get(k,'cnn' if k=='encoder' else None)!=v
                             for k,v in dict(job=job,limit=req.get('limit'),workspace=workspace,encoder=encoder,
                                model_id=req.get('model_id'),denoised=denoised,threshold=req['threshold'],
                                version=req['version'],**filters).items()):
                        raise ValueError('This name belongs to another revision or job. Choose a new name.')
                r = self.runs[folder.name]
                if r['status'] not in ('paused','failed','queued'):
                    raise ValueError('Choose an unfinished run')
                if r['workspace'] and (req.get('confirm') is not True or not self.connected):
                    raise ValueError('Confirm creation of a new linked job')
                self.paused.clear()
                # GPU selection is an execution setting. The frozen model, source,
                # checkpoint and score mapping stay unchanged across restarts.
                selected = req.get('gpu_ids')
                if req.get('resume_cpu') is True:
                    if action!='resume' or selected is not None or torch.device(self.device).type!='cpu':
                        raise ValueError('CPU recovery requires resuming on a CPU picker.')
                    selected = []
                self.update(folder,status='queued',error=None)
                self.submit('Picking · '+folder.name,self.batch,s,folder,selected)
            else:
                raise ValueError('Unknown operation')
        return self.status()
