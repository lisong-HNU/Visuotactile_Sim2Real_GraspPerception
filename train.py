
from datetime import datetime
from pathlib import Path
import torch
from torch import nn
import yaml
from common import seed_all, device, build_model, metrics, write_json, write_csv, sha256
from data import loader, read_manifest, check_disjoint
from evaluate import run_eval


def train_net(cfg):
    seed_all(cfg['seed']); dev=device(cfg)
    # Inspect split IDs before training, but do not use test frames or test metrics.
    splits={s:read_manifest(cfg['data'][s+'_manifest']) for s in ('train','val','test')}
    check_disjoint(splits,cfg['data']['group_key'])
    model=build_model(cfg).to(dev)
    train_loader=loader(cfg,'train',True); val_loader=loader(cfg,'val')
    opt=torch.optim.Adam(model.parameters(),lr=cfg['train']['stages'][0]['lr'],weight_decay=cfg['train']['weight_decay'])
    criterion=nn.CrossEntropyLoss(); best=-float('inf'); history=[]; epoch=0
    out=Path(cfg['save_dir'])/cfg['model']['variant']/datetime.now().strftime('%Y%m%d_%H%M%S_%f'); out.mkdir(parents=True)
    (out/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
    write_json(out/'provenance.json',{'implementation':cfg['implementation'],'torch':str(torch.__version__),'device':str(dev),'manifest_sha256':{s:sha256(cfg['data'][s+'_manifest']) for s in splits},'split_counts':{s:len(v) for s,v in splits.items()}})
    for stage in cfg['train']['stages']:
        if stage['epochs']<1: raise ValueError('Stage requires positive epochs')
        model.freeze_encoder(stage['freeze_encoder'])
        for g in opt.param_groups: g['lr']=stage['lr']
        for _ in range(stage['epochs']):
            epoch+=1; model.train(); y_all=[]; p_all=[]; total=0.
            for v,t,y,_ids in train_loader:
                v,t,y=v.to(dev),t.to(dev),y.to(dev); opt.zero_grad()
                logits=model(v,t); loss=criterion(logits,y)
                if not torch.isfinite(loss): raise ValueError('Non-finite training loss')
                loss.backward(); opt.step()
                total+=loss.item()*len(y); y_all.extend(y.cpu().tolist()); p_all.extend(logits.detach().argmax(1).cpu().tolist())
            tr=metrics(y_all,p_all,total,cfg); va,_=run_eval(model,val_loader,cfg,dev)
            row={'epoch':epoch,'lr':stage['lr'],'encoder_frozen':stage['freeze_encoder'],**{'train_'+k:v for k,v in tr.items()},**{'val_'+k:v for k,v in va.items()}}
            history.append(row); write_csv(out/'history.csv',history)
            score=va[cfg['train']['selection_metric']]
            ck={'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'config':cfg,'validation_metrics':va}
            torch.save(ck,out/'last.pt')
            if score>best:
                best=score; torch.save(ck,out/'best.pt')
            print(f'epoch={epoch} train_acc={tr["accuracy"]:.2f} val_acc={va["accuracy"]:.2f}',flush=True)
    print(f'Best validation checkpoint: {out / "best.pt"}')
    return out
