# SPDX-License-Identifier: AGPL-3.0-only
"""Read-only micrograph choice before a connected sample is created.

Only server-issued preview tokens and slot numbers go back to the bridge.
Changing the order of source rows, or the UID at a row, fails on export.
"""
from collections import OrderedDict
from dataclasses import dataclass
from io import BytesIO
from secrets import token_hex
from threading import BoundedSemaphore, Lock
from time import monotonic

import numpy as np
from PIL import Image

from teach_display import standardize


@dataclass
class Preview:
    options: dict
    source: tuple
    rows: list
    keys: list
    seen: list
    read: object
    touched: float


def _jpeg(plane):
    """Respect the full field of view. Soft tails keep ice and gold visible."""
    image = Image.fromarray(np.asarray(plane,dtype=np.float32))
    image.thumbnail((480,480),Image.Resampling.LANCZOS)
    z = standardize(np.asarray(image))
    tones = 127.5 + (124*2/np.pi)*np.arctan(z/3)
    out = BytesIO()
    Image.fromarray(np.rint(tones).astype(np.uint8)).save(out,format='JPEG',quality=87)
    return out.getvalue()


def _slots(values,n):
    if (not isinstance(values,list) or not 1<=len(values)<=n or
            any(type(i) is not int or not 0<=i<n for i in values) or len(set(values))!=len(values)):
        raise ValueError('Select distinct images from the current preview.')
    return values


class Gallery:
    """Short-lived immutable previews, shared by neither labels nor batch runs."""

    def __init__(self):
        self.lock = Lock()
        self.pages = OrderedDict()
        self.cache = OrderedDict()
        # Unchanged slots keep their keys across shuffles. A successful
        # retry clears a failure for every page still showing that image.
        self.failed = set()
        # Image reads never occupy the annotation worker. Limit concurrent MRC
        # mappings and prevent a burst of browser requests from flooding storage.
        self.readers = BoundedSemaphore(2)

    def _prune(self):
        now = monotonic()
        while self.pages and (len(self.pages)>6 or
                              now-next(iter(self.pages.values())).touched>3600):
            self.pages.popitem(last=False)
            if self.failed:
                self.failed.intersection_update(key for p in self.pages.values() for key in p.keys)

    def get(self,token):
        with self.lock:
            self._prune()
            if not isinstance(token,str) or token not in self.pages:
                raise ValueError('This preview expired. Preview the images again.')
            self.pages.move_to_end(token)
            page = self.pages[token]
            page.touched = monotonic()
            return page

    def redraw(self,token,replace):
        page = self.get(token)
        return page,_slots(replace,len(page.rows))

    @staticmethod
    def outputs(review):
        return tuple(review.get(k) for k in ('project','job','denoised','masks','references'))

    def register(self,options,review,rows,read,previous=None,replace=None):
        source = self.outputs(review)
        options = dict(options)
        for k in ('job','denoised','masks','references'):
            if options.get(k) and review.get(k):
                options[k] = review[k]
        keys = [token_hex(16) for _ in rows]
        seen,changed = [],[]
        notice = ''
        if previous is not None:
            if previous.source!=source or len(rows)!=len(previous.rows):
                raise ValueError('The source changed. Preview the images again.')
            seen = previous.seen.copy()
            displayed = {r['uid'] for r in previous.rows}
            for i,row in enumerate(rows):
                if row==previous.rows[i]:
                    keys[i] = previous.keys[i]
                elif i in replace and row['uid'] not in displayed:
                    changed.append(i)
                else:
                    raise ValueError('The selected images changed. Preview again.')
            if len(changed)<len(replace):
                notice = (f'Replaced {len(changed)} of {len(replace)}. '
                          'No other eligible images are available outside this selection.')
        seen = list(dict.fromkeys(seen+[r['source_index'] for r in rows]))[-1000:]
        token = token_hex(16)
        page = Preview(dict(options),source,rows,keys,seen,read,monotonic())
        with self.lock:
            self.pages[token] = page
            self._prune()
        # Revalidation metadata may contain private paths and file identifiers.
        public = []
        for row,key in zip(rows,keys,strict=True):
            entry = dict(row,image=f'/api/gallery/{key}.jpg')
            entry.pop('image_revision',None)
            public.append(entry)
        return dict(token=token,rows=public,replaced=changed,notice=notice)

    def thumbnail(self,key):
        with self.readers:
            with self.lock:
                self._prune()
                for page in reversed(self.pages.values()):
                    if key in page.keys:
                        break
                else:
                    raise ValueError('Preview expired. Preview the images again.')
                if key in self.cache:
                    self.cache.move_to_end(key)
                    return self.cache[key]
                slot = page.keys.index(key)
            try:
                data = _jpeg(page.read(slot))
            except Exception as exc:
                with self.lock:
                    if key not in self.cache and any(key in p.keys for p in self.pages.values()):
                        self.failed.add(key)
                raise ValueError('Could not read this image. Replace it or check the source.') from exc
            with self.lock:
                self.failed.discard(key)
                self.cache[key] = data
                while len(self.cache)>512:
                    self.cache.popitem(last=False)
            return data

    def resolve(self,request,options):
        """Only a subset of the displayed slots may be loaded, in its original split."""
        if not isinstance(request,dict) or request.keys()!={'token','slots'}:
            raise ValueError('Choose the images in the preview again.')
        page = self.get(request['token'])
        slots = _slots(request['slots'],len(page.rows))
        with self.lock:
            for slot in slots:
                if page.keys[slot] in self.failed:
                    index = page.rows[slot]['source_index']
                    raise ValueError(f'Preview failed at source index {index}. Retry, replace or exclude this image.')
        if (slots!=sorted(slots) or len(slots)!=options['limit'] or
                sum(i<page.options['training'] for i in slots)!=options['training']):
            raise ValueError('The preview and training selection differ. Preview again.')
        for k,v in page.options.items():
            if k in ('limit','training'):
                continue
            if (k in ('job','denoised','masks','references') and v
                    and options.get(k)==v.partition(':')[0]):
                continue
            if options.get(k)!=v:
                raise ValueError('Sample settings changed. Preview the images again.')
        return [page.rows[i] for i in slots],page.source
