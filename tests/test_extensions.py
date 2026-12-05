"""Engineering checks on synthetic fixtures, not scientific evaluation."""
import csv,json,tempfile,unittest
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from preprocessing import mit,xela
from preprocessing.xela_taxels import encode
from preprocessing.common import align,export
from sim2real.diffusion import DDPM,Denoiser
from sim2real.train_diffusion import train,disjoint
from sim2real.translate import run as translate
from simulation.domain_randomization import sample,apply_pybullet,augment_rgb


def csvfile(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


class ExtensionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name); self.rng=np.random.default_rng(13)
    def tearDown(self): self.tmp.cleanup()
    def image(self,p):
        p.parent.mkdir(parents=True,exist_ok=True); Image.fromarray(self.rng.integers(0,256,(16,16,3),dtype=np.uint8)).save(p)
        return p.relative_to(self.root).as_posix()
    def test_alignment(self):
        best,ok=align(np.array([0.,1.,2.]),np.array([.01,1.01,3.]),.05)
        self.assertEqual(best.tolist(),[0,1,1]); self.assertEqual(ok.tolist(),[True,True,False])
    def test_mit_and_xela(self):
        base={'object_id':'a','trial_id':'b','split':'development','label':1,'start_s':0,'end_s':.4}
        for mod in ('visual','tactile'):
            frames=[{'time_s':i*.04,'path':self.image(self.root/'case'/mod/f'{i}.jpg')} for i in range(8)]
            csvfile(self.root/f'{mod}.csv',frames); np.save(self.root/'case'/mod/(mod+'_time_list.npy'),np.arange(8)*.04)
        csvfile(self.root/'mit.csv',[dict(base,visual_csv='visual.csv',tactile_csv='tactile.csv')]); mit.run(self.root,self.root/'mit.csv',self.root/'mitout')
        csvfile(self.root/'xela.csv',[dict(base,case_path='case')]); xela.run(self.root,self.root/'xela.csv',self.root/'xelaout',1)
        for folder in ('mitout','xelaout'):
            r=json.loads((self.root/folder/'development.jsonl').read_text()); self.assertEqual(len(r['visual']),8); self.assertEqual(r['label'],1)
    def test_split_rejection(self):
        a={'sample_id':'a','trial_id':'t','object_id':'o','split':'train','label':1}
        with self.assertRaisesRegex(ValueError,'leakage'): export(self.root/'bad',[a,dict(a,sample_id='b',trial_id='u',split='test')],[],{})
        with self.assertRaisesRegex(ValueError,'leakage'): disjoint([{'object_id':'a','trial_id':'1','sha256':'x'}],[{'object_id':'b','trial_id':'2','sha256':'x'}])
    def test_taxel(self):
        self.assertEqual(encode(np.zeros((2,4,4,3)),[-1]*3,[1]*3)[0,0,0].tolist(),[128]*3)
    def test_domain_randomization(self):
        p=sample(17,2); self.assertEqual(p,sample(17,2)); self.assertTrue(.2<=p.lateral_friction<=.8)
        x=np.zeros((2,16,16,3),np.uint8); self.assertTrue(np.array_equal(augment_rgb(x,p,1),augment_rgb(x,p,1)))
        class Client:
            def __init__(self): self.calls=[]
            def changeDynamics(self,*a,**k): self.calls.append((a,k))
            def changeVisualShape(self,*a,**k): self.calls.append((a,k))
        c=Client(); result=apply_pybullet(c,p,[(1,0)],[(2,0)],[4,5]); self.assertEqual(len(c.calls),2); self.assertEqual(result['force_multiplier'],p.force_multiplier)
    def test_diffusion_train_translate(self):
        for split in ('adaptation','test'):
            rows=[{'path':self.image(self.root/f'{split}{i}.png'),'split':split,'object_id':split,'trial_id':split+str(i)} for i in range(2)]
            (self.root/(split+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows))
        ck=train(self.root,self.root/'adaptation.jsonl',self.root/'test.jsonl',self.root/'diff',epochs=1,batch=2,size=16,width=8,steps=8)
        v=self.image(self.root/'v.png'); t=self.image(self.root/'t.png'); r={'sample_id':'s','object_id':'o','trial_id':'t','label':0,'dataset':'taxim','split':'train','visual':[v,v],'tactile':[t,t]}
        m=self.root/'sim.jsonl'; m.write_text(json.dumps(r)+'\n'); out=translate(self.root,m,ck,self.root/'translated',3)
        result=json.loads(out.read_text()); self.assertEqual(result['label'],0); self.assertEqual(result['tactile'][0],result['tactile'][1]); self.assertTrue(Path(result['tactile'][0]).is_file())
        self.assertTrue(Path(result['visual'][0]).is_file())

if __name__=='__main__': unittest.main()
