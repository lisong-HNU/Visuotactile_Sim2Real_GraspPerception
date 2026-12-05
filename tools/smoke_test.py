"""End-to-end synthetic smoke test; creates temporary data and deletes it afterwards.

It checks wiring only. No scientific accuracy, dataset, or checkpoint is released.
"""
import sys,tempfile,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch,numpy as np
from PIL import Image
from common import load_config,load_checkpoint,device
from train import train_net
from evaluate import run_eval
from evaluate_masking import run_masking
from data import loader


def main():
    torch.set_num_threads(1)
    cfg=load_config(Path(__file__).resolve().parents[1]/'config.yaml')
    cfg.update(use_gpu=False,batch_size=2); cfg['data'].update(image_size=20,frames=2); cfg['model'].update(patch_size=6,embed_dim=16,heads=2,depth=1,temporal_window=2); cfg['train']['stages']=[{'epochs':1,'lr':.001,'freeze_encoder':True},{'epochs':1,'lr':.0001,'freeze_encoder':False}]
    rng=np.random.default_rng(2)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); cfg['data']['root']=str(root); cfg['save_dir']=str(root/'runs')
        for split in ('train','val','test'):
            rows=[]
            for i in range(2):
                sid=f'{split}_{i}'; r={'sample_id':sid,'trial_id':sid,'object_id':sid,'label':i}
                for mod in ('visual','tactile'):
                    names=[]
                    for frame in range(2):
                        name=f'{sid}_{mod}_{frame}.png'; Image.fromarray(rng.integers(0,256,(20,20,3),dtype=np.uint8)).save(root/name); names.append(name)
                    r[mod]=names
                rows.append(r)
            path=root/(split+'.jsonl'); path.write_text(''.join(json.dumps(r)+'\n' for r in rows)); cfg['data'][split+'_manifest']=str(path)
        out=train_net(cfg); ck=out/'best.pt'; model=load_checkpoint(ck,cfg,device(cfg)); batches=loader(cfg,'test'); result,_=run_eval(model,batches,cfg,device(cfg)); assert result['n']==2
        mask_out=root/'mask'; mask_out.mkdir(); summary=run_masking(cfg,model,batches,device(cfg),mask_out,ck); assert len(summary)==9
        assert (mask_out/'paired_100_minus_75.csv').is_file(); print('PASS: synthetic train, checkpoint reload, evaluation and 27 masking runs.')

if __name__=='__main__': main()
