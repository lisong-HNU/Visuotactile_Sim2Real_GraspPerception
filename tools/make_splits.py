"""Split only an author-verified development manifest, retaining an independent test manifest.

Do not infer labels or object IDs. Default produces 5 grouped folds (one group fold
as validation, four as training). A separate official test manifest remains untouched.
This is an optional NEW split protocol, not the manuscript's original folds.
"""
import argparse,json,random,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from data import read_manifest,check_disjoint


def write(path,rows):
    with path.open('w',encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--development',required=True); p.add_argument('--test',required=True); p.add_argument('--out',required=True); p.add_argument('--folds',type=int,default=5); p.add_argument('--seed',type=int,default=3407); p.add_argument('--group-key',choices=['object_id','trial_id'],default='object_id'); a=p.parse_args()
    dev=read_manifest(a.development); test=read_manifest(a.test); check_disjoint({'development':dev,'test':test},a.group_key)
    groups=sorted({r[a.group_key] for r in dev}); random.Random(a.seed).shuffle(groups)
    if a.folds<2 or len(groups)<a.folds: raise ValueError('Insufficient groups')
    out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
    for i in range(a.folds):
        val=set(groups[i::a.folds]); splits={'train':[r for r in dev if r[a.group_key] not in val],'val':[r for r in dev if r[a.group_key] in val],'test':test}; check_disjoint(splits,a.group_key)
        fold=out/f'fold_{i}'; fold.mkdir();
        for name,rows in splits.items(): write(fold/f'{name}.jsonl',rows)
    print('Wrote grouped folds; update config manifest paths. Test remains independent.')

if __name__=='__main__': main()
