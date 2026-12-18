# SPDX-License-Identifier: AGPL-3.0-only
"""Post-detection scoring for YOLO particle pickers.

J is the image-statistics multiplier from teach_junk_score. P uses a mixture
of prototypes from positive examples alone. C learns a ranking from explicitly
confirmed hard negatives. Fits accept labelled arrays only.
"""
import math
import numpy as np
import torch
from torch.nn.functional import normalize

METHODS = ('base','J','P','C','JP','JC','PC','JPC')


def _data(x, device):
    t = torch.as_tensor(x, dtype=torch.float32, device=device)
    if t.ndim != 2 or t.shape[1]==0 or not torch.isfinite(t).all():
        raise ValueError('Expected finite two-dimensional feature matrices')
    return t


def _xform(x, state):
    return ((x-state['mean'])/state['spread']).clamp(-6.,6.) / math.sqrt(x.shape[1])


def _split(x):
    if len(x)<8:
        raise ValueError('Provide at least eight pretraining positives')
    rng = np.random.default_rng(4107)
    ids = rng.permutation(len(x))
    n = max(3, len(x)//5)
    return x[ids[n:]], x[ids[:n]]


def _distance(x,centers):
    s=(x*x).sum(1,keepdim=True)
    d=(s+(centers*centers).sum(1)-2*(x@centers.T)).clamp_min(0.)
    return d.min(dim=1)


@torch.no_grad()
def fit_prototypes(positives,device):
    """Positive-only centres and scale with separate positive calibration."""
    raw=_data(positives,device)
    train,val=_split(raw)
    sd=train.std(0)
    state=dict(mean=train.mean(0),spread=sd.clamp_min(.4*sd.mean()+1.e-6))
    train=_xform(train,state)
    val=_xform(val,state)
    # K-means++ followed by Lloyd updates. Rare views can keep their own centre.
    k=min(32,max(1,len(train)//12),max(1,round(math.sqrt(len(train))/2)))
    ids=[0]
    rng=np.random.default_rng(5029)
    nearest=(train-train[0]).square().sum(1)
    for _ in range(1,k):
        prob=nearest.double().cpu().numpy()
        if prob.sum()<=1.e-10:break
        j=int(rng.choice(len(prob),p=prob/prob.sum()))
        ids.append(j)
        nearest=nearest.minimum((train-train[j]).square().sum(1))
    centers=train[ids]
    for _ in range(20):
        groups=_distance(train,centers).indices
        w=torch.nn.functional.one_hot(groups,num_classes=len(centers)).float().T
        counts=w.sum(1,keepdim=True)
        centers=torch.where(counts>0,(w@train)/counts.clamp_min(1.),centers)
    dist=_distance(val,centers).values.sqrt()
    q=torch.quantile(dist,dist.new_tensor([.50,.85,.99]))
    width=torch.maximum(q[2]-q[1],.25*q[0]).clamp_min(.03)
    state.update(centers=centers,limits=torch.stack((q[1],width)))
    return state


def _penalty(value,limits):
    # Neutral for typical positives, finite even on outliers.
    excess=((value-limits[0])/limits[1]).relu()
    return (.35*excess.square()).clamp_max(3.).neg().exp()


@torch.no_grad()
def typicality(embeddings, state):
    x=_xform(_data(embeddings,state['mean'].device),state)
    return _penalty(_distance(x,state['centers']).values.sqrt(),state['limits'])


@torch.no_grad()
def mine(state, anchors, anchor_features, proposals, features, diameter, limit=5):
    """Search other review images. Only return suggestions, never assign labels.

    anchors: rows [x, y, accepted, field] for all existing marks.
    proposals: rows [x, y, score, field] in the review pool only.
    Output rows are (original mark ID, candidate ID, similarity).
    """
    if not np.isfinite(diameter) or diameter<=0 or not 1<=limit<=25:
        raise ValueError('Invalid particle size or suggestion count')
    if len(anchors)!=len(anchor_features) or len(proposals)!=len(features):
        raise ValueError('Expected one feature vector per example')
    sel=np.flatnonzero(anchors[:,2]==0)
    if not len(sel) or not len(proposals):return []
    def unit(a):
        return normalize(_xform(_data(a,state['mean'].device),state),dim=1)
    sim=(unit(anchor_features[sel])@unit(features).T).cpu().numpy()
    eligible=np.ones(len(proposals),bool)
    for x,y,_,f in anchors:
        nearby=np.flatnonzero(proposals[:,3]==f)
        eligible[nearby[np.linalg.norm(proposals[nearby,:2]-(x,y),axis=1)<.55*diameter]]=False
    # Round-robin allocation prevents one click from claiming the entire shortlist.
    order=np.argsort(-sim,axis=1,kind='stable')
    used=[{anchors[i,3]} for i in sel]
    rows=[]
    for _ in range(limit):
        for k,i in enumerate(sel):
            for j in order[k]:
                if not eligible[j]:continue
                x,y,_,f=proposals[j]
                if f in used[k]:continue
                used[k].add(f)
                eligible[j]=False
                rows.append((int(i),int(j),float(np.clip(sim[k,j],-1,1))))
                break
    return rows


@torch.no_grad()
def fit_contrast(state, positives, accepted, rejected):
    """Pairwise logistic loss over reviewed rejections, hard and replayed positives."""
    if not len(rejected):return None
    device=state['mean'].device
    if isinstance(positives,tuple):
        train,val=(_data(x,device) for x in positives)
    else:
        train,val=_split(_data(positives,device))
    train,val=_xform(train,state),_xform(val,state)
    neg=_xform(_data(rejected,device),state)
    pos=_xform(_data(accepted,device),state) if len(accepted) else train[:0]
    # Bound replay so interactive edits do not require re-encoding the dataset.
    sub=train[torch.linspace(0,len(train)-1,min(1024,len(train)),device=device).long()]
    sub=torch.cat((sub,pos))
    ids=(normalize(neg,dim=1)@normalize(sub,dim=1).T).topk(min(12,len(sub)),1).indices
    p=sub[torch.linspace(0,len(sub)-1,min(40,len(sub)),device=device).long()]
    against=torch.cat((sub[ids],p.expand(len(neg),-1,-1),pos[:16].expand(len(neg),-1,-1)),dim=1)
    delta=(neg[:,None]-against).flatten(0,1)
    w=torch.zeros(delta.shape[1],device=device)
    # Upper bound for the Hessian spectral norm of the regularized objective.
    ridge=.006
    step=1./(.25*delta.square().sum(1).mean()+ridge)
    prev=w
    for i in range(64):
        look=w+(w-prev)*(i/(i+3.))
        grad=ridge*look-(delta.T@torch.sigmoid(-(delta@look)))/len(delta)
        prev,w=w,look-step*grad
    # Protect nearly all reserved positives and every manually accepted view.
    v=val@w
    start=torch.quantile(v,.97)
    if len(pos):start=torch.maximum(start,(pos@w).max())
    spread=torch.maximum(v.std(),torch.tensor(.05,device=device))
    width=torch.maximum(spread,.38*((neg@w).median()-start))
    return dict(w=w,limits=torch.stack((start,width)))


@torch.no_grad()
def discrimination(embeddings,state,head):
    x=_data(embeddings,state['mean'].device)
    if head is None:return x.new_ones(len(x))
    return _penalty(_xform(x,state)@head['w'],head['limits'])


def combine(base,junk,prototype,contrast):
    """All eight score arrays retain the original ordering of the detector."""
    base,j,p,c=[np.asarray(row,dtype='f') for row in (base,junk,prototype,contrast)]
    if any(x.ndim!=1 or x.shape!=base.shape or not np.all((x>=0)&(x<=1)) for x in (base,j,p,c)):
        raise ValueError('Expected finite aligned scores and discounts in [0,1]')
    return np.stack([base,base*j,base*p,base*c,base*j*p,base*j*c,base*p*c,base*j*p*c])
