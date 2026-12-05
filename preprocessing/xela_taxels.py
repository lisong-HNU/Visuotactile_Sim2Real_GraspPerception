
import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image


def encode(array,lo,hi):
    a=np.asarray(array); lo=np.asarray(lo); hi=np.asarray(hi)
    if a.ndim!=4 or a.shape[1:]!=(4,4,3) or lo.shape!=(3,) or hi.shape!=(3,) or not np.isfinite(a).all() or not np.isfinite(lo).all() or not np.isfinite(hi).all() or not (hi>lo).all(): raise ValueError('Expected [N,4,4,3] finite taxels and explicit 3-axis calibration')
    return np.rint(np.clip((a-lo)/(hi-lo),0,1)*255).astype(np.uint8)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--array',required=True); p.add_argument('--calibration',required=True); p.add_argument('--out',required=True); a=p.parse_args(); c=json.loads(Path(a.calibration).read_text()); x=np.load(a.array,allow_pickle=False); y=encode(x,c['lower'],c['upper']); out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
    for i,img in enumerate(y): Image.fromarray(img).save(out/f'{i}.png')
    (out/'encoding.json').write_text(json.dumps({'status':'new_encoding_not_original','calibration':c,'frames':len(y)},indent=2)+'\n')
if __name__=='__main__': main()
