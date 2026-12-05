"""Translate simulated tactile images; preserve source IDs and visual stream.
No labels are inferred or changed. Temporal/label preservation must be validated.
"""
import argparse,json,hashlib
from pathlib import Path
import torch,numpy as np
from PIL import Image
from data import read_manifest
from common import sha256,write_json
from .diffusion import DDPM,Denoiser
from .train_diffusion import read_image
from preprocessing.common import inside,save_jsonl


def run(root,manifest,checkpoint,out,partial_steps,seed=3407,device='cpu'):
    root=Path(root).resolve(); rows=read_manifest(manifest); out=Path(out).resolve(); out.mkdir(parents=True,exist_ok=False); (out/'tactile').mkdir()
    # Only trusted locally generated checkpoints should be loaded.
    ck=torch.load(checkpoint,map_location=device,weights_only=True); p=ck['params']; model=Denoiser(p['width']).to(device); model.load_state_dict(ck['model']); model.eval()
    schedule=DDPM(p['steps'],p['beta_start'],p['beta_end']).to(device); cache={}; converted=[]; audit=[]
    for r in rows:
        if r.get('split') not in ('train','val','development'): raise ValueError('Only explicitly identified simulated development clips may be translated')
        if r.get('dataset') not in ('sim','taxim'): raise ValueError('Require explicit simulation dataset tag')
        rr=dict(r); rr['visual']=[str(inside(root,x)) for x in r['visual']]; rr['tactile']=[]
        for name in r['tactile']:
            src=inside(root,name); key=str(src)
            if key not in cache:
                token=hashlib.sha256(f'{seed}|{src.relative_to(root)}'.encode()).hexdigest(); gen=torch.Generator(device=device).manual_seed(int(token[:15],16)); x=read_image(src,p['size'])[None].to(device)
                y=schedule.translate(model,x,partial_steps,gen)[0]; dst=out/'tactile'/(token+'.png')
                img=((y.permute(1,2,0).cpu().numpy()+1)*127.5).round().clip(0,255).astype(np.uint8); Image.fromarray(img).save(dst)
                cache[key]=str(dst); audit.append({'source':str(src),'source_sha256':sha256(src),'translated':str(dst),'translated_sha256':sha256(dst),'mean_abs_change':float((x[0]-y).abs().mean())})
            rr['tactile'].append(cache[key])
        converted.append(rr)
    save_jsonl(out/'translated.jsonl',converted); write_json(out/'provenance.json',{'status':'new_reconstruction','seed':seed,'partial_steps':partial_steps,'source_manifest_sha256':sha256(manifest),'checkpoint_sha256':sha256(checkpoint),'frames':audit,'warning':'Framewise translation does not establish semantic or temporal preservation.'})
    return out/'translated.jsonl'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','manifest','checkpoint','out'): p.add_argument('--'+k,required=True)
    p.add_argument('--partial-steps',type=int,required=True); p.add_argument('--seed',type=int,default=3407); p.add_argument('--device',default='cpu'); run(**vars(p.parse_args()))
if __name__=='__main__': main()
