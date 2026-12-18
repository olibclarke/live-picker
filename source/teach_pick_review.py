# SPDX-License-Identifier: AGPL-3.0-only
"""Admission and atomic edits for reviewed imports and YOLO suggestions.

The server owns candidate identities and original coordinates. The client
only supplies the indices to keep and optional positions within their crops.
"""
from collections import defaultdict
import secrets
from teach_species import diameter_px, species_id


class _Centres:
    """Spatial index with the same exclusion radius as the Teach review queue."""
    def __init__(self,diameter,fraction=.25):
        self.step=fraction*diameter
        self.bins=defaultdict(list)

    def cell(self,x,y):
        return int(x//self.step),int(y//self.step)

    def add(self,field,x,y):
        self.bins[(field,)+self.cell(x,y)].append((x,y))

    def near(self,field,x,y):
        a,b=self.cell(x,y)
        return any((u-x)**2+(v-y)**2<=self.step**2
                   for i in range(a-1,a+2) for j in range(b-1,b+2)
                   for u,v in self.bins.get((field,i,j),()))


def _painted(strokes):
    """Test the actual subpixel centre against the swept brush path."""
    segments=defaultdict(list)
    for stroke in strokes:
        points=stroke['points']
        r=stroke['radius']
        for (x,y),(u,v) in zip(points,points[1:]):
            dx,dy=u-x,v-y
            segments[stroke['field']].append((min(x,u)-r,max(x,u)+r,min(y,v)-r,max(y,v)+r,
                                              x,y,dx,dy,dx*dx+dy*dy,r*r))
    def contains(field,x,y):
        for l,r,t,b,u,v,dx,dy,n,r2 in segments.get(field,()):
            if l<=x<=r and t<=y<=b:
                a,c=x-u,y-v
                s=min(1.,max(0.,(a*dx+c*dy)/n)) if n else 0.
                if (a-s*dx)**2+(c-s*dy)**2<=r2:
                    return True
        return False
    return contains


def _position(session,p):
    row=session.field(p['field'],training=True)
    x,y=p['x'],p['y']
    if not (type(x) in (int,float) and type(y) in (int,float) and
            0<=x<row['width'] and 0<=y<row['height']):
        raise ValueError('Keep each centre inside its training image.')
    return p['field'],x,y


def _occupied(session,k,*,positives):
    """Index marks once per review, even for large CryoSPARC imports."""
    size = diameter_px(session,k)
    grids = {k:_Centres(size)}
    for m in session.marks:
        other = m.get('species',0)
        if other!=k:
            if not positives or m['kind']!='positive':
                continue
            if other not in grids:
                grids[other] = _Centres(min(size,diameter_px(session,other)))
        grids[other].add(m['field'],m['x'],m['y'])
    return lambda field,x,y: any(grid.near(field,x,y) for grid in grids.values())


def suggestion_group(session,field,picks,indices,op,k=0):
    """Label one set of YOLO suggestions with the same marks as individual clicks."""
    kind={'accept':'positive','reject':'negative'}[op]
    if (not isinstance(indices,list) or not 2<=len(indices)<=500
            or any(type(i) is not int or not 0<=i<len(picks) for i in indices)
            or len(set(indices))!=len(indices)):
        raise ValueError('Select 2 to 500 distinct suggestions from this image.')
    size=diameter_px(session,k)
    existing=_occupied(session,k,positives=kind=='positive')
    occupied=_Centres(size)
    # Match reviewFilter. Only pre-existing positives can override paint
    # within half a diameter. A new point cannot make another one eligible.
    protected=_Centres(size,.5)
    for m in session.marks:
        if m['field']==field and m.get('species',0)==k and m['kind']=='positive':
            protected.add(field,m['x'],m['y'])
    painted=_painted(s for s in session.strokes if s['field']==field and s.get('species',0)==k)
    items=[]
    for i in sorted(indices):
        p=picks[i]
        if p.get('species',0)!=k:
            raise ValueError('Select suggestions from one species at a time.')
        mark=dict(field=field,x=p['x'],y=p['y'],kind=kind)
        if session.species:
            mark['species']=k
        _,x,y=_position(session,mark)
        if occupied.near(field,x,y) or existing(field,x,y):
            raise ValueError('A suggestion overlaps another selected centre or an existing label.')
        if painted(field,x,y) and not protected.near(field,x,y):
            raise ValueError('A suggestion lies in painted background.')
        occupied.add(field,x,y)
        items.append(mark)
    # Keep existing positive groups in their original journal format.
    # Rejections are explicit negative marks, never external imports.
    return dict(op='import' if op=='accept' else 'reject',items=items)


def _filter(session,endpoint,picks,k=0,*,applying=False):
    existing=_occupied(session,k,positives=True)
    accepted=_Centres(diameter_px(session,k))
    used=set()
    for m in session.marks:
        origin=m.get('origin')
        if origin and origin['endpoint']==endpoint and (m['kind']=='positive' or m.get('species',0)==k):
            used.add((m['field'],origin['uid']))
    painted=_painted(s for s in session.strokes if s.get('species',0)==k)
    counts=dict(existing=0,painted=0,duplicates=0)
    keep=[]
    for p in picks:
        i,x,y=_position(session,p)
        if (i,p['uid']) in used or existing(i,x,y):
            reason='existing'
        elif painted(i,x,y):
            reason='painted'
        elif accepted.near(i,x,y):
            reason='duplicates'
        else:
            accepted.add(i,x,y)
            keep.append(p)
            continue
        if applying:
            where=session.field(i)['title']
            why={'existing':'an existing label','duplicates':'another selected centre',
                 'painted':'painted background'}[reason]
            raise ValueError(f'{where} at ({x:.1f}, {y:.1f}) overlaps {why}. '
                             'Reset that centre or skip it and try again.')
        counts[reason]+=1
    return keep,counts


def preview(session,data,k=0):
    if 'choices' in data:
        return data
    keep,counts=_filter(session,data['endpoint'],data['picks'],k)
    # No annotations or scores change on preview. Even a second tab can only
    # apply the exact revision and candidate set that it actually reviewed.
    result=dict(data,**counts,picks=keep,token=secrets.token_urlsafe(24))
    if session.species:
        result['species']=k
    session.pending_import=result
    return result


def selection(session,request):
    data=session.pending_import
    if not data or request.get('token')!=data['token']:
        raise ValueError('The pick preview expired. Preview the job again before importing.')
    k=species_id(session.species,request)
    if data.get('species',0)!=k:
        raise ValueError('The preview belongs to another species. Preview the job again.')
    indices=request.get('indices')
    moves=request.get('moves',[])
    picks=data['picks']
    if (not isinstance(indices,list) or not indices or len(indices)>len(picks)
            or any(type(i) is not int or not 0<=i<len(picks) for i in indices)
            or len(set(indices))!=len(indices) or not isinstance(moves,list)):
        raise ValueError('Select at least one valid pick from the current preview.')
    chosen=set(indices)
    adjusted={}
    for move in moves:
        if (not isinstance(move,dict) or set(move)!={'index','x','y'}
                or type(move['index']) is not int or move['index'] not in chosen
                or move['index'] in adjusted):
            raise ValueError('Select a valid pick to recenter.')
        i=move['index']
        p=dict(picks[i],x=move['x'],y=move['y'])
        _position(session,p)
        if max(abs(p[axis]-picks[i][axis]) for axis in ('x','y'))>.85*diameter_px(session,k)+1e-6:
            raise ValueError('Recenter within the pick preview.')
        adjusted[i]=p
    # Preserve the original order even when a gallery has been sorted.
    items=[]
    for i in sorted(chosen):
        old=picks[i]
        p=adjusted.get(i,old)
        origin=dict(project=data['project'],endpoint=data['endpoint'],alignment=data['alignment'],
                    uid=old['uid'],x=old['x'],y=old['y'])
        items.append(dict(field=p['field'],x=p['x'],y=p['y'],kind='positive',origin=origin))
        if session.species:
            items[-1]['species']=k
    if adjusted:
        _filter(session,data['endpoint'],
                (dict(p,uid=p['origin']['uid']) for p in items),k,applying=True)
    return dict(op='import',items=items)


def replay(session,items,*,kind='positive'):
    """Restore the frozen group without querying a job or rerunning YOLO."""
    if not items:
        raise ValueError('Empty group in the teaching journal.')
    for mark in items:
        _position(session,mark)
        if mark['kind']!=kind or (kind=='negative' and 'origin' in mark):
            raise ValueError(f'Expected {kind} centres in the saved group.')
    session.marks.extend(items)
