
import csv, hashlib, importlib, json, random
from pathlib import Path
import numpy as np
import torch
import yaml
from models import FusionNet


def load_config(path):
    path=Path(path).resolve(); c=yaml.safe_load(path.read_text(encoding='utf-8'))
    for k in ('root','train_manifest','val_manifest','test_manifest'):
        c['data'][k]=str((path.parent/c['data'][k]).resolve())
    c['save_dir']=str((path.parent/c['save_dir']).resolve())
    return c


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False


def device(cfg): return torch.device('cuda:0' if cfg['use_gpu'] and torch.cuda.is_available() else 'cpu')


def build_model(cfg):
    if cfg['implementation']=='reconstruction': return FusionNet(cfg)
    if cfg['implementation']=='original_adapter':
        module,name=cfg['original_factory'].split(':',1)
        return getattr(importlib.import_module(module),name)(cfg)
    raise ValueError('Unknown implementation')


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def write_json(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def write_csv(path,rows):
    if not rows: raise ValueError('Cannot write empty CSV')
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def metrics(labels,preds,loss_sum,cfg):
    y=np.asarray(labels); p=np.asarray(preds); n=len(y)
    if not n: raise ValueError('No samples')
    recalls=[]; f1s=[]; precisions=[]
    for k in (0,1):
        tp=int(((y==k)&(p==k)).sum()); fp=int(((y!=k)&(p==k)).sum()); fn=int(((y==k)&(p!=k)).sum())
        recalls.append(tp/max(1,tp+fn)); precisions.append(tp/max(1,tp+fp)); f1s.append(2*tp/max(1,2*tp+fp+fn))
    avg=cfg['train']['recall_average']; pos=cfg['train']['positive_label']
    if avg not in ('binary','macro') or pos not in (0,1): raise ValueError('Invalid metric convention')
    sel=lambda a: float(np.mean(a)) if avg=='macro' else a[pos]
    return {'n':n,'loss':loss_sum/n,'accuracy':float((y==p).mean()*100),'recall':sel(recalls)*100,'f1':sel(f1s)*100,'precision':sel(precisions)*100,'recall_slip':recalls[0]*100,'recall_stable':recalls[1]*100,'n_slip':int((y==0).sum()),'n_stable':int((y==1).sum())}


def load_checkpoint(path,cfg,dev):
    # Only load checkpoints from trusted sources: older PyTorch uses pickle.
    ck=torch.load(path,map_location=dev)
    if 'model' not in ck or 'config' not in ck: raise ValueError('Expected a checkpoint with model and config; adapt original checkpoint explicitly')
    old=ck['config']
    for k in ('implementation','model'):
        if old[k]!=cfg[k]: raise ValueError(f'Checkpoint/config mismatch: {k}')
    if old.get('original_factory')!=cfg.get('original_factory'): raise ValueError('Factory mismatch')
    for k in ('image_size','frames','frame_interval','crop','mean','std'):
        if old['data'][k]!=cfg['data'][k]: raise ValueError(f'Checkpoint/preprocessing mismatch: {k}')
    model=build_model(cfg).to(dev); model.load_state_dict(ck['model'],strict=True); model.eval()
    return model
