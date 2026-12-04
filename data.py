
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader


def read_manifest(path):
    rows=[]; seen=set()
    with open(path,encoding='utf-8') as f:
        for ln,line in enumerate(f,1):
            if not line.strip(): continue
            r=json.loads(line)
            required={'sample_id','object_id','trial_id','label','visual','tactile'}
            if not required.issubset(r): raise ValueError(f'{path}:{ln}: missing {required-set(r)}')
            if not all(isinstance(r[k],str) and r[k] for k in ('sample_id','object_id','trial_id')): raise ValueError('IDs must be nonempty strings')
            if r['sample_id'] in seen: raise ValueError('Duplicate sample ID: '+r['sample_id'])
            if type(r['label']) is not int or r['label'] not in (0,1): raise ValueError('label must be integer 0 (slip) or 1 (stable)')
            if not isinstance(r['visual'],list) or not isinstance(r['tactile'],list) or len(r['visual'])!=len(r['tactile']): raise ValueError('Provide equal-length aligned frame lists')
            seen.add(r['sample_id']); rows.append(r)
    if not rows: raise ValueError(f'Empty manifest: {path}')
    return rows


def check_disjoint(splits, group_key):
    keys=['sample_id','trial_id']
    if group_key not in keys: keys.append(group_key)
    for key in keys:
        sets={name:{r[key] for r in rows} for name,rows in splits.items()}
        for i,a in enumerate(sets):
            for b in list(sets)[i+1:]:
                overlap=sets[a]&sets[b]
                if overlap: raise ValueError(f'{key} leakage between {a}/{b}: {sorted(overlap)[:5]}')


class GraspDataset(Dataset):
    def __init__(self,cfg,split):
        self.cfg=cfg['data']; self.rows=read_manifest(self.cfg[split+'_manifest']); self.root=Path(self.cfg['root'])
        self.mean=torch.tensor(self.cfg['mean']).view(3,1,1); self.std=torch.tensor(self.cfg['std']).view(3,1,1)
        self.indices=list(range(0,self.cfg['frames']*(self.cfg['frame_interval']+1),self.cfg['frame_interval']+1))
        for r in self.rows:
            if len(r['visual'])<=self.indices[-1]: raise ValueError(f"Too few frames: {r['sample_id']}")

    def image(self,name):
        with Image.open(self.root/name) as img:
            img=img.convert('RGB')
            if self.cfg['crop']=='center_square':
                w,h=img.size; s=min(w,h); left=(w-s)//2; top=(h-s)//2; img=img.crop((left,top,left+s,top+s))
            elif self.cfg['crop']!='none': raise ValueError('Unsupported crop')
            n=self.cfg['image_size']; img=img.resize((n,n),Image.BILINEAR)
            x=torch.from_numpy(np.array(img,copy=True)).permute(2,0,1).float()/255
        return (x-self.mean)/self.std

    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]; v,t=(torch.stack([self.image(r[k][j]) for j in self.indices]) for k in ('visual','tactile'))
        return v,t,r['label'],r['sample_id']


def loader(cfg,split,shuffle=False):
    ds=GraspDataset(cfg,split)
    g=torch.Generator(); g.manual_seed(cfg['seed'])
    return DataLoader(ds,batch_size=cfg['batch_size'],shuffle=shuffle,num_workers=cfg['num_workers'],generator=g,pin_memory=cfg['use_gpu'] and torch.cuda.is_available())
