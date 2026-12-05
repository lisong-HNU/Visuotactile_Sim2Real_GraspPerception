
import argparse,hashlib
from pathlib import Path
import numpy as np
from .common import read_csv,inside,clips,export,check_row


def sequence(root,case,mod,scale):
    folder=(root/case/mod).resolve()
    times=np.load(inside(root,folder/(mod+'_time_list.npy')),allow_pickle=False)
    if times.ndim!=1: raise ValueError('Expected one-dimensional timestamps')
    return [(float(t)*scale,(folder/f'{i}.jpg').relative_to(root).as_posix()) for i,t in enumerate(times)]


def run(root,index,out,scale,frames=8,stride=8,tolerance=.025):
    root=Path(root).resolve(); index=Path(index); rows=[]; audit=[]
    if not np.isfinite(scale) or scale<=0 or frames<1 or stride<1: raise ValueError('Invalid timestamp conversion or clip length')
    for r in read_csv(index):
        check_row(r)
        result,rejected=clips(root,'xela',r,sequence(root,r['case_path'],'visual',scale),sequence(root,r['case_path'],'tactile',scale),frames,stride,tolerance)
        rows.extend(result); audit.append({'trial':r['trial_id'],'accepted':len(result),'rejected':rejected})
    export(out,rows,audit,{'index_sha256':hashlib.sha256(index.read_bytes()).hexdigest(),'timestamp_to_seconds':scale,'frames':frames,'stride':stride,'tolerance_s':tolerance,'adapter':'XELA timestamped JPEG export'})


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--root',required=True); p.add_argument('--index',required=True); p.add_argument('--out',required=True); p.add_argument('--timestamp-to-seconds',type=float,required=True); p.add_argument('--frames',type=int,default=8); p.add_argument('--stride',type=int,default=8); p.add_argument('--tolerance',type=float,required=True); a=p.parse_args(); run(a.root,a.index,a.out,a.timestamp_to_seconds,a.frames,a.stride,a.tolerance)
if __name__=='__main__': main()
