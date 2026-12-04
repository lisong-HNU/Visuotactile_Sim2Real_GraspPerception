
import argparse
from pathlib import Path
import torch
from torch import nn
from common import load_config, seed_all, device, load_checkpoint, metrics, write_json, write_csv, sha256
from data import loader


def run_eval(model, batches, cfg, dev, mask_fn=None):
    model.eval(); labels=[]; preds=[]; rows=[]; loss_sum=0.
    criterion=nn.CrossEntropyLoss(reduction='sum')
    with torch.no_grad():
        for v,t,y,ids in batches:
            v,t,y=v.to(dev),t.to(dev),y.to(dev)
            kwargs=mask_fn(ids,v,t) if mask_fn else {}
            logits=model(v,t,**kwargs)
            if logits.shape!=(len(y),2) or not torch.isfinite(logits).all(): raise ValueError('Non-finite or invalid [B,2] logits')
            loss_sum+=criterion(logits,y).item(); p=logits.argmax(1); prob=logits.softmax(1)[:,1]
            yy=y.cpu().tolist(); pp=p.cpu().tolist(); labels.extend(yy); preds.extend(pp)
            rows.extend({'sample_id':sid,'label':a,'prediction':b,'p_stable':s} for sid,a,b,s in zip(ids,yy,pp,prob.cpu().tolist()))
    return metrics(labels,preds,loss_sum,cfg),rows


def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--config',default='config.yaml'); ap.add_argument('--checkpoint',required=True); ap.add_argument('--split',choices=['val','test'],default='test'); ap.add_argument('--output',required=True); a=ap.parse_args()
    cfg=load_config(a.config); seed_all(cfg['seed']); dev=device(cfg); model=load_checkpoint(a.checkpoint,cfg,dev)
    out=Path(a.output); out.mkdir(parents=True,exist_ok=False)
    result,rows=run_eval(model,loader(cfg,a.split),cfg,dev)
    write_csv(out/'predictions.csv',rows); write_json(out/'metrics.json',result)
    write_json(out/'provenance.json',{'implementation':cfg['implementation'],'checkpoint_sha256':sha256(a.checkpoint),'manifest_sha256':sha256(cfg['data'][a.split+'_manifest']),'config':cfg,'torch':str(torch.__version__),'device':str(dev)})
    print(result)

if __name__=='__main__': main()
