
import argparse, hashlib, math
from pathlib import Path
import numpy as np
import torch
from common import load_config, seed_all, device, load_checkpoint, write_json, write_csv, sha256
from data import loader
from evaluate import run_eval


def make_keep(ids,frames,n,ratio,seed,modality):
    if not 0<=ratio<=1: raise ValueError('Mask ratio out of range')
    total=frames*n; removed=math.floor(ratio*total+0.5)
    keep=torch.ones(len(ids),total,dtype=torch.bool)
    for i,sid in enumerate(ids):
        key=f'{seed}|{modality}|{sid}'.encode(); g=torch.Generator(); g.manual_seed(int.from_bytes(hashlib.sha256(key).digest()[:8],'little')%(2**63-1))
        keep[i,torch.randperm(total,generator=g)[:removed]]=False
    assert (keep.sum(1)==total-removed).all()
    return keep.reshape(len(ids),frames,n)


def run_masking(cfg,model,batches,dev,out,checkpoint):
    if cfg['model']['variant'] in ('visual','tactile'): raise ValueError('Use a two-branch checkpoint for masking; evaluate single-modality baselines separately')
    if cfg['masking']['protocol']!='nested_token_exclusion_v1': raise ValueError('Unknown protocol')
    if cfg['implementation']!='reconstruction':

        if not getattr(model,'supports_nested_token_exclusion_v1',False): raise ValueError('Original adapter has not declared compatible masking semantics')
    seeds=cfg['masking']['seeds']; ratios=cfg['masking']['ratios']
    if len(set(seeds))!=len(seeds) or len(seeds)<2 or sorted(set(ratios))!=ratios or ratios[0]!=0 or ratios[-1]!=1: raise ValueError('Require sorted unique ratios incl. 0 and 1 and distinct seeds')
    n=model.tokens_per_frame; frames=model.frames
    run_rows=[]; all_preds=[]; mask_rows=[]
    for seed in seeds:
        seed_all(seed)
        for mod,ratio in [('full',0.)]+[(m,r) for m in ('visual','tactile') for r in ratios if r>0]:
            def masks(ids,v,t):
                a=torch.ones((len(ids),frames,n),dtype=torch.bool); b=a.clone()
                if mod=='visual': a=make_keep(ids,frames,n,ratio,seed,mod)
                if mod=='tactile': b=make_keep(ids,frames,n,ratio,seed,mod)
                for i,sid in enumerate(ids):
                    mask_rows.append({'seed':seed,'masked_modality':mod,'ratio':ratio,'sample_id':sid,'visual_removed':int((~a[i]).sum()),'tactile_removed':int((~b[i]).sum()),'total_per_modality':frames*n,'visual_mask_sha256':hashlib.sha256(a[i].numpy().tobytes()).hexdigest(),'tactile_mask_sha256':hashlib.sha256(b[i].numpy().tobytes()).hexdigest()})
                return {'keep_v':a.to(dev),'keep_t':b.to(dev)}
            result,preds=run_eval(model,batches,cfg,dev,masks)
            run_rows.append({'seed':seed,'masked_modality':mod,'ratio':ratio,**result})
            all_preds.extend({'seed':seed,'masked_modality':mod,'ratio':ratio,**p} for p in preds)
            print(f'{seed} {mod} {ratio:.2f} {result["accuracy"]:.2f}',flush=True)

    reference=[(p['sample_id'],p['label']) for p in all_preds if p['seed']==seeds[0] and p['masked_modality']=='full']
    for row in run_rows:
        actual=[(p['sample_id'],p['label']) for p in all_preds if (p['seed'],p['masked_modality'],p['ratio'])==(row['seed'],row['masked_modality'],row['ratio'])]
        if actual!=reference: raise ValueError('Evaluation sample IDs/labels changed')
    write_csv(out/'per_seed.csv',run_rows); write_csv(out/'predictions.csv',all_preds); write_csv(out/'mask_audit.csv',mask_rows)
    summary=[]; paired=[]
    for mod,ratio in [('full',0.)]+[(m,r) for m in ('visual','tactile') for r in ratios if r>0]:
        rows=[r for r in run_rows if r['masked_modality']==mod and r['ratio']==ratio]
        row={'masked_modality':mod,'ratio':ratio,'actual_ratio':math.floor(ratio*frames*n+.5)/(frames*n),'runs':len(rows),'n':rows[0]['n']}
        for metric in ('accuracy','recall','f1'):
            x=[r[metric] for r in rows]; row[metric+'_mean']=float(np.mean(x)); row[metric+'_sd']=float(np.std(x,ddof=1))
        summary.append(row)
    if .75 in ratios:
        for mod in ('visual','tactile'):
            for seed in seeds:
                r75=next(r for r in run_rows if r['seed']==seed and r['masked_modality']==mod and r['ratio']==.75)
                r100=next(r for r in run_rows if r['seed']==seed and r['masked_modality']==mod and r['ratio']==1)
                paired.append({'modality':mod,'seed':seed,**{k+'_delta_pp':r100[k]-r75[k] for k in ('accuracy','recall','f1')}})
        write_csv(out/'paired_100_minus_75.csv',paired)
    write_csv(out/'summary.csv',summary)
    write_json(out/'provenance.json',{'implementation':cfg['implementation'],'checkpoint_sha256':sha256(checkpoint),'manifest_sha256':sha256(cfg['data']['test_manifest']),'config':cfg,'torch':str(torch.__version__),'device':str(dev),'note':'New protocol; masking seeds do not quantify training or dataset uncertainty.'})
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--config',default='config.yaml'); p.add_argument('--checkpoint',required=True); p.add_argument('--output',required=True); a=p.parse_args()
    cfg=load_config(a.config); seed_all(cfg['seed']); dev=device(cfg); model=load_checkpoint(a.checkpoint,cfg,dev)
    out=Path(a.output); out.mkdir(parents=True,exist_ok=False)
    run_masking(cfg,model,loader(cfg,'test'),dev,out,a.checkpoint)

if __name__=='__main__': main()
