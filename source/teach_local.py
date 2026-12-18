# SPDX-License-Identifier: AGPL-3.0-only
"""Local, read-only, aligned micrographs for the standalone picker."""
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import secrets
import subprocess
from threading import Lock

import numpy as np

from teach_session import Source

SUFFIXES = {'.mrc','.mrcs','.npy','.tif','.tiff'}


def files_in(folder):
    files = sorted((p for p in folder.iterdir() if p.suffix.lower() in SUFFIXES
                    and not p.name.startswith('.') and not p.is_symlink() and p.is_file()),
                   key=lambda p:p.name)
    if not files:
        raise ValueError('Choose a folder containing aligned MRC, MRCS, TIFF or NPY micrographs')
    if len({p.stem for p in files})!=len(files):
        raise ValueError('Each micrograph must have a unique filename stem')
    return files


@contextmanager
def plane_file(path):
    """One aligned plane per file. Read metadata without mapping a whole project into RAM."""
    ext = path.suffix.lower()
    if ext=='.npy':
        yield np.load(path,mmap_mode='r',allow_pickle=False),None
    elif ext in ('.tiff','.tif'):
        from PIL import Image
        with Image.open(path) as im:
            if im.n_frames!=1 or len(im.getbands())!=1:
                raise ValueError(f'{path.name} must be a single grayscale micrograph')
            yield im,None
    else:
        import mrcfile
        with mrcfile.mmap(path,mode='r',permissive=True) as file:
            h = file.header
            if (int(h.mapc),int(h.mapr),int(h.maps))!=(1,2,3):
                raise ValueError(f'Unsupported MRC axis order in {path.name}')
            x,y = float(file.voxel_size.x),float(file.voxel_size.y)
            pixel = x if math.isfinite(x) and x>0 and math.isclose(x,y,rel_tol=1e-4) else None
            a = file.data
            if a is not None and a.ndim==3 and a.shape[0]==1:
                a = a[0]
            yield a,pixel


def fingerprint(path):
    stat = path.stat()
    return stat.st_size,stat.st_mtime_ns


@dataclass(frozen=True)
class Frame:
    path: Path
    stamp: tuple
    shape: tuple
    pixel: float | None

    @classmethod
    def inspect(cls,path):
        stamp = fingerprint(path)
        try:
            with plane_file(path) as (a,pixel):
                if isinstance(a,np.ndarray):
                    if a.ndim!=2 or a.dtype.kind not in 'fiu':
                        raise ValueError('Expected one aligned micrograph per file')
                    shape = a.shape
                elif a is not None:
                    shape = a.height,a.width
                else:
                    raise ValueError('No image found')
        except (ValueError,OSError,IndexError,TypeError,OverflowError) as exc:
            raise ValueError(f'Cannot open {path.name}. {exc}') from exc
        return cls(path,stamp,shape,pixel)

    def identity(self):
        return [str(self.path),self.stamp,self.shape]

    def read(self,factor):
        if fingerprint(self.path)!=self.stamp:
            raise ValueError(f'{self.path.name} has changed. Reopen the folder.')
        with plane_file(self.path) as (pixels,_):
            a = np.asarray(pixels)
            h,w = (n//factor for n in self.shape)
            if factor>1:
                # Area means have pixel centres at (j + 0.5)*factor. Drop partial
                # bins on the bottom and right, with no shift or field stretching.
                binned = a[:h*factor,:w*factor].reshape(h,factor,w,factor)
                result = binned.mean(axis=(1,3),dtype=np.float32)
            else:
                result = np.array(a,dtype=np.float32,copy=True,order='C')
        if not np.isfinite(result).all() or not np.ptp(result):
            raise ValueError(f'Invalid or constant values in {self.path.name}')
        return result


def positive(value,what):
    if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
        raise ValueError(f'Enter a positive {what} in Å')
    return float(value)


def sampling(frames):
    size = frames[0].pixel
    if size and all(f.pixel and math.isclose(f.pixel,size,rel_tol=1e-4) for f in frames):
        return size
    return None


def local_source(folder,journals,diameter,pixel=None,training=1,denoised=None,*,inspected=None):
    folder = Path(folder).expanduser().resolve(strict=True)
    files = files_in(folder)
    if type(training) is not int or not 1<=training<=len(files):
        raise ValueError('Choose at least one training field, up to the total number of images')
    diameter = positive(diameter,'particle diameter')
    native = inspected or [Frame.inspect(p) for p in files]
    if inspected and ([f.path for f in native]!=files or any(fingerprint(f.path)!=f.stamp for f in native)):
        raise ValueError('The folder changed. Select it again to check the new files.')
    if pixel in (None,''):
        pixel = sampling(native)
        if pixel is None:
            raise ValueError('Missing or inconsistent sampling. Specify a common pixel size in Å/px.')
    pixel = positive(pixel,'pixel size')
    D = diameter/pixel
    if not 8<=D<.5*min(min(f.shape) for f in native):
        raise ValueError('Diameter must span at least 8 pixels and less than half the shorter image side')
    factor = math.ceil(D/36.)
    paired = []
    if denoised is not None:
        other = Path(denoised).expanduser().resolve(strict=True)
        if other==folder:
            raise ValueError('Use a separate folder for denoised images')
        by_stem = {p.stem:p for p in files_in(other)}
        for f in native:
            path = by_stem.get(f.path.stem)
            if not path:
                raise ValueError(f'Missing denoised counterpart for {f.path.name}')
            g = Frame.inspect(path)
            if f.shape!=g.shape or (g.pixel and
                                    not math.isclose(g.pixel,f.pixel or pixel,rel_tol=1e-4)):
                raise ValueError(f'Original and denoised grids differ for {f.path.name}')
            paired.append(g)
    signature = json.dumps(['folder-v1',pixel,diameter,training,factor,
                            [f.identity() for f in native],[f.identity() for f in paired]])
    ident = sha256(signature.encode()).hexdigest()
    name = 'local-'+ident[:24]
    fields = {}
    for i,f in enumerate(native):
        role = 'Training' if i<training else 'Test'
        uid = sha256(json.dumps(f.identity()).encode()).hexdigest()[:24]
        fields[i] = dict(id=i,title=f'{role} · {f.path.name}',uid=uid,training=i<training,
                         width=f.shape[1]//factor,height=f.shape[0]//factor,bin=factor,
                         nativeShape=f.shape,nativePixel=pixel,filename=f.path.name)
    return Source(name,f'{folder.name} · {diameter:g} Å',pixel*factor,D/factor,fields,[],ident,
                  journals/(name+'.json'),lambda i:native[i].read(factor),None,lambda i:None,
                  'raw',(lambda i:paired[i].read(factor)) if paired else None,'Folder setup')


def choose_folder(denoised=False):
    prompt = 'Choose matching denoised micrographs' if denoised else 'Choose a folder of aligned micrographs'
    result = subprocess.run(['/usr/bin/osascript','-e',
        f'POSIX path of (choose folder with prompt "{prompt}")'],
        text=True,capture_output=True)
    if result.returncode:
        if '(-128)' in result.stderr:
            return None
        raise ValueError('Folder chooser unavailable. Start the picker with --folder instead.')
    return Path(result.stdout.removesuffix('\n')).resolve(strict=True)


class FolderPicker:
    """Only a server-side folder chooser can authorize a browser import."""
    def __init__(self,journals):
        self.journals = journals
        self.lock = Lock()
        self.pending = None
        self.pair = None

    def handle(self,req):
        if not self.lock.acquire(blocking=False):
            raise ValueError('Finish the current folder selection first')
        try:
            if req.get('op')=='choose':
                self.pending = self.pair = None
                folder = choose_folder()
                if folder is None:
                    return dict(cancelled=True)
                files = files_in(folder)
                frames = [Frame.inspect(p) for p in files]
                token = secrets.token_urlsafe(24)
                self.pending = token,folder,frames
                return dict(token=token,name=folder.name,count=len(files),pixel=sampling(frames))
            if not self.pending or req.get('token')!=self.pending[0]:
                raise ValueError('Choose the micrograph folder again')
            if req.get('op')=='pair':
                folder = choose_folder(denoised=True)
                if folder is None:
                    return dict(cancelled=True)
                if folder==self.pending[1]:
                    raise ValueError('Choose a separate folder for denoised images')
                names = {p.stem for p in files_in(folder)}
                if any(f.path.stem not in names for f in self.pending[2]):
                    raise ValueError('Each original must have a matching filename in the denoised folder')
                self.pair = secrets.token_urlsafe(24),folder
                return dict(token=self.pair[0],name=folder.name)
            if req.get('op')!='open':
                raise ValueError('Unknown folder action')
            other = None
            if 'paired' in req:
                if not self.pair or req['paired']!=self.pair[0]:
                    raise ValueError('Choose the denoised folder again')
                other = self.pair[1]
            source = local_source(self.pending[1],self.journals,req.get('diameter'),
                                  req.get('pixel'),req.get('training',1),other,inspected=self.pending[2])
            self.pending = self.pair = None
            return source
        finally:
            self.lock.release()
