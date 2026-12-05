
import csv, json, math, hashlib
from pathlib import Path
import numpy as np
from PIL import Image


def read_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save_jsonl(path, rows):
    with Path(path).open('x', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False)+'\n')


def inside(root, path):
    p=(root/path).resolve()
    if not p.is_relative_to(root.resolve()) or not p.is_file():
        raise ValueError(f'Not an existing file within dataset root: {path}')
    return p


def validate_frames(root, entries):
    if not entries: raise ValueError('Empty frame sequence')
    times=np.asarray([float(x[0]) for x in entries],dtype=float)
    if not np.isfinite(times).all() or np.any(np.diff(times)<=0):
        raise ValueError('Timestamps must be finite and strictly increasing in seconds')
    names=[]
    for _,name in entries:
        p=inside(root,name)
        with Image.open(p) as im: im.verify()
        names.append(p.relative_to(root.resolve()).as_posix())
    return times,names


def align(v_times,t_times,max_dt):
    """Nearest timestamp, earlier on ties; require unique tactile matches per clip."""
    if not math.isfinite(max_dt) or max_dt<0: raise ValueError('Invalid tolerance')
    right=np.searchsorted(t_times,v_times).clip(0,len(t_times)-1)
    left=(right-1).clip(0,len(t_times)-1)
    best=np.where(abs(t_times[left]-v_times)<=abs(t_times[right]-v_times),left,right)
    return best,abs(t_times[best]-v_times)<=max_dt


def clips(root, dataset, row, v_entries, t_entries, frames, stride, tolerance):
    vt,v=validate_frames(root,v_entries); tt,t=validate_frames(root,t_entries)
    start,end=float(row['start_s']),float(row['end_s'])
    if not math.isfinite(start) or not math.isfinite(end) or start>end: raise ValueError('Invalid acquisition interval')
    # Both streams restricted to the author-specified labeled observation interval.
    vi=np.flatnonzero((vt>=start)&(vt<=end)); ti=np.flatnonzero((tt>=start)&(tt<=end))
    if not len(ti): return [],0
    best,ok=align(vt[vi],tt[ti],tolerance)
    out=[]; rejected=0
    for j in range(0,max(0,len(vi)-frames+1),stride):
        a=vi[j:j+frames]; b=ti[best[j:j+frames]]
        if not ok[j:j+frames].all() or len(set(b))!=frames:
            rejected+=1; continue
        obj=f"{dataset}:{row['object_id']}"; trial=f"{obj}:{row['trial_id']}"
        out.append({'sample_id':f'{trial}:{int(a[0])}', 'trial_id':trial,'object_id':obj,
                    'label':int(row['label']), 'visual':[v[k] for k in a], 'tactile':[t[k] for k in b],
                    'visual_time_s':vt[a].tolist(),'tactile_time_s':tt[b].tolist(),
                    'split':row['split'],'dataset':dataset})
    return out,rejected


def export(out,rows,audit,source):
    out=Path(out); out.mkdir(parents=True,exist_ok=False)
    if not rows: raise ValueError('No valid clips; inspect timing and labels')
    seen=set(); groups={}
    for r in rows:
        if r['sample_id'] in seen: raise ValueError('Duplicate clip ID')
        seen.add(r['sample_id'])
        for key in ('object_id','trial_id'):
            group=(key,r[key]); old=groups.setdefault(group,r['split'])
            if old!=r['split']: raise ValueError(f'Split leakage: {group}')
    for split in sorted({r['split'] for r in rows}):
        save_jsonl(out/(split+'.jsonl'),[r for r in rows if r['split']==split])
    counts={s:{'clips':sum(r['split']==s for r in rows),'objects':len({r['object_id'] for r in rows if r['split']==s}), 'trials':len({r['trial_id'] for r in rows if r['split']==s}), 'slip':sum(r['split']==s and r['label']==0 for r in rows), 'stable':sum(r['split']==s and r['label']==1 for r in rows)} for s in sorted({r['split'] for r in rows})}
    (out/'audit.json').write_text(json.dumps({'status':'new_preprocessing','source':source,'counts':counts,'trials':audit},indent=2)+'\n')


def check_row(row):
    for k in ('object_id','trial_id','split','label','start_s','end_s'):
        if not row.get(k): raise ValueError(f'Missing {k}')
    if row['split'] not in ('development','train','val','test') or str(row['label']) not in ('0','1'):
        raise ValueError('Explicit canonical labels: 0 slip / 1 stable; valid split required')
