"""Learn real tactile appearance from an explicit unlabeled adaptation split only."""
import argparse,json
from pathlib import Path
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset,DataLoader
from common import seed_all,sha256,write_json
from .diffusion import DDPM,Denoiser


def read_index(path,root,expected):
    root=Path(root).resolve(); rows=[json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]; names=set()
    for r in rows:
        if r['split']!=expected or not r['object_id'] or not r['trial_id']: raise ValueError('Incorrect split or absent group IDs')
        p=(root/r['path']).resolve()
        if not p.is_relative_to(root) or not p.is_file() or p in names: raise ValueError('Missing, duplicate or out-of-root image')
        names.add(p); r['resolved']=str(p); r['sha256']=sha256(p)
    if not rows: raise ValueError('Empty adaptation index')
    return rows


def disjoint(train,test):
    for k in ('object_id','trial_id','sha256'):
        if {r[k] for r in train}&{r[k] for r in test}: raise ValueError('Adaptation/evaluation leakage: '+k)


def read_image(path,size):
    with Image.open(path) as img: a=np.asarray(img.convert('RGB').resize((size,size),Image.BILINEAR),dtype=np.float32)
    return torch.from_numpy(a.copy()).permute(2,0,1)/127.5-1


class Images(Dataset):
    def __init__(self,rows,size): self.rows=rows; self.size=size
    def __len__(self): return len(self.rows)
    def __getitem__(self,i): return read_image(self.rows[i]['resolved'],self.size)


def train(root,index,heldout,out,epochs=20,batch=16,size=128,width=32,steps=1000,lr=.0002,seed=3407,device='cpu',beta_start=.0001,beta_end=.02):
    if epochs<1 or batch<1 or size<8 or size%2 or lr<=0: raise ValueError('Invalid training parameters')
    seed_all(seed); rows=read_index(index,root,'adaptation'); test=read_index(heldout,root,'test'); disjoint(rows,test)
    out=Path(out); out.mkdir(parents=True,exist_ok=False); dev=torch.device(device)
    model=Denoiser(width).to(dev); schedule=DDPM(steps,beta_start,beta_end).to(dev); opt=torch.optim.Adam(model.parameters(),lr=lr)
    batches=DataLoader(Images(rows,size),batch_size=batch,shuffle=True,generator=torch.Generator().manual_seed(seed))
    history=[]
    for epoch in range(epochs):
        total=0.; n=0; model.train()
        for x in batches:
            x=x.to(dev); opt.zero_grad(); loss=schedule.loss(model,x)
            if not torch.isfinite(loss): raise ValueError('Nonfinite diffusion loss')
            loss.backward(); opt.step(); total+=loss.item()*len(x); n+=len(x)
        history.append({'epoch':epoch+1,'noise_mse':total/n,'frames':n}); print(history[-1],flush=True)
    params={'width':width,'steps':steps,'size':size,'beta_start':beta_start,'beta_end':beta_end}
    torch.save({'model':model.state_dict(),'params':params,'status':'new_reconstruction'},out/'diffusion.pt')
    write_json(out/'history.json',history); write_json(out/'provenance.json',{'status':'new_reconstruction','seed':seed,'adaptation_index_sha256':sha256(index),'heldout_index_sha256':sha256(heldout),'train_images':[{k:r[k] for k in ('object_id','trial_id','sha256')} for r in rows],'params':params,'epochs':epochs,'batch':batch,'lr':lr,'device':device,'torch':str(torch.__version__)})
    return out/'diffusion.pt'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','index','heldout','out'): p.add_argument('--'+k,required=True)
    for k,v in [('epochs',20),('batch',16),('size',128),('width',32),('steps',1000),('seed',3407)]: p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--lr',type=float,default=.0002); p.add_argument('--device',default='cpu'); a=p.parse_args(); train(**vars(a))
if __name__=='__main__': main()
