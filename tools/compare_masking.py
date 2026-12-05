"""Join actual completed masking runs; reject incompatible conditions or test samples."""
import argparse,csv,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import write_csv,write_json,sha256


def read(path):
    with path.open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f))


def run(runs,out):
    rows=[]; provenance=[]; baseline=None
    for directory in runs:
        d=Path(directory); p=json.loads((d/'provenance.json').read_text()); cfg=p['config']; variant=cfg['model']['variant']; predictions=read(d/'predictions.csv'); audit=read(d/'mask_audit.csv')
        signature=(p['manifest_sha256'],cfg['masking'],cfg['data']['image_size'],cfg['data']['frames'],cfg['data']['frame_interval'],cfg['model']['patch_size'],cfg['train']['positive_label'],cfg['train']['recall_average'],[(r['seed'],r['masked_modality'],r['ratio'],r['sample_id'],r['label']) for r in predictions],[(r['seed'],r['masked_modality'],r['ratio'],r['sample_id'],r['visual_mask_sha256'],r['tactile_mask_sha256']) for r in audit])
        if baseline is None: baseline=signature
        if signature!=baseline: raise ValueError('Masking configuration, labels, samples or actual mask hashes differ')
        if variant in [r['model'] for r in provenance]: raise ValueError('Duplicate variant; analyze training seeds separately')
        rows.extend({'model':variant,**r} for r in read(d/'summary.csv'))
        provenance.append({'model':variant,'run':str(d.resolve()),'checkpoint_sha256':p['checkpoint_sha256'],'summary_sha256':sha256(d/'summary.csv')})
    out=Path(out); out.mkdir(parents=True,exist_ok=False); write_csv(out/'comparison.csv',rows); write_json(out/'provenance.json',{'status':'joined_actual_runs','runs':provenance,'note':'Equal masks do not by themselves establish fair training or scientific validity.'})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--runs',nargs='+',required=True); p.add_argument('--out',required=True); a=p.parse_args(); run(a.runs,a.out)
