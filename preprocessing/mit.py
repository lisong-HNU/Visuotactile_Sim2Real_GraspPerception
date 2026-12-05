
import argparse,hashlib
from pathlib import Path
from .common import read_csv,inside,clips,export,check_row


def frame_csv(root,name):
    return [(r['time_s'],r['path']) for r in read_csv(inside(root,name))]


def run(root,index,out,frames=8,stride=8,tolerance=.025):
    root=Path(root).resolve(); index=Path(index); rows=[]; audit=[]
    if frames<1 or stride<1: raise ValueError('frames and stride must be positive')
    for r in read_csv(index):
        check_row(r)
        result,rejected=clips(root,'mit',r,frame_csv(root,r['visual_csv']),frame_csv(root,r['tactile_csv']),frames,stride,tolerance)
        rows.extend(result); audit.append({'trial':r['trial_id'],'accepted':len(result),'rejected':rejected})
    export(out,rows,audit,{'index_sha256':hashlib.sha256(index.read_bytes()).hexdigest(),'frames':frames,'stride':stride,'tolerance_s':tolerance,'adapter':'explicit MIT export'})


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',required=True); p.add_argument('--index',required=True); p.add_argument('--out',required=True); p.add_argument('--frames',type=int,default=8); p.add_argument('--stride',type=int,default=8); p.add_argument('--tolerance',type=float,required=True); a=p.parse_args(); run(a.root,a.index,a.out,a.frames,a.stride,a.tolerance)
if __name__=='__main__': main()
