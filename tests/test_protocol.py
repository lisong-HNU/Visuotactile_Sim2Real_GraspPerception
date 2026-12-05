"""Synthetic unit checks; no manuscript accuracy is evaluated here."""
import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from common import load_config,metrics
from models import FusionNet
from evaluate_masking import make_keep
from data import check_disjoint


def tiny_config():
    c=load_config(Path(__file__).resolve().parents[1]/'config.yaml')
    c['data'].update(image_size=20,frames=2)
    c['model'].update(patch_size=6,embed_dim=16,heads=2,depth=1,temporal_window=2)
    return c


class ProtocolTests(unittest.TestCase):
    def setUp(self): torch.set_num_threads(1); torch.manual_seed(2)
    def test_mask_counts_nesting_and_order(self):
        ids=['a','b']; total=32
        prev=make_keep(ids,2,16,0,4,'visual')
        for r in (.25,.5,.75,1):
            now=make_keep(ids,2,16,r,4,'visual'); self.assertTrue((~now | prev).all()); self.assertTrue(((~now).sum((1,2))==total*r).all()); prev=now
        self.assertTrue(torch.equal(make_keep(ids,2,16,.75,4,'visual')[1],make_keep(['b'],2,16,.75,4,'visual')[0]))
        self.assertFalse(prev.any())
    def test_all_missing_is_finite_and_invariant(self):
        model=FusionNet(tiny_config()).eval(); v=torch.randn(2,2,3,20,20); t=torch.randn_like(v); mask=torch.zeros(2,2,16,dtype=torch.bool)
        with torch.no_grad():
            for missing in ('visual','tactile'):
                kw={'keep_v':mask} if missing=='visual' else {'keep_t':mask}
                a,aux=model(v,t,**kw,return_aux=True)
                b=model(v*100,t,**kw) if missing=='visual' else model(v,t*100,**kw)
                self.assertTrue(torch.isfinite(a).all()); self.assertTrue(torch.equal(a,b))
                indices=(0,2) if missing=='visual' else (1,3)
                for i in indices: self.assertEqual(aux['gated_features'][i].abs().max().item(),0.)
            full=torch.ones_like(mask); self.assertTrue(torch.equal(model(v,t),model(v,t,keep_v=full,keep_t=full)))
    def test_partial_mask_excludes_pixels(self):
        model=FusionNet(tiny_config()).eval(); v=torch.randn(1,2,3,20,20); t=torch.randn_like(v); keep=torch.ones(1,2,16,dtype=torch.bool); keep[:,:,0]=False
        v2=v.clone(); v2[:,:,:,:6,:6]+=100
        with torch.no_grad(): self.assertTrue(torch.allclose(model(v,t,keep_v=keep),model(v2,t,keep_v=keep),atol=1e-6))
    def test_metrics(self):
        m=metrics([0,0,1,1],[0,1,1,1],2.,tiny_config()); self.assertEqual(m['accuracy'],75.); self.assertEqual(m['recall'],100.); self.assertEqual(m['f1'],80.); self.assertEqual(m['loss'],.5)
    def test_split_leakage(self):
        a={'sample_id':'x','trial_id':'t','object_id':'o'}; b={'sample_id':'y','trial_id':'u','object_id':'o'}
        with self.assertRaises(ValueError): check_disjoint({'train':[a],'val':[b]},'object_id')
    def test_variants(self):
        v=torch.randn(1,2,3,20,20); t=torch.randn_like(v)
        for variant in ('proposed','df','wo_mg','visual','tactile','patch_only','patch_sa','patch_ta'):
            cfg=tiny_config(); cfg['model']['variant']=variant; model=FusionNet(cfg).eval()
            with torch.no_grad(): self.assertEqual(tuple(model(v,t).shape),(1,2))

if __name__=='__main__': unittest.main()
