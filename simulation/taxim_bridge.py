"""Invoke an external, installed Taxim-Robot demo; preserve process provenance.
This does not generate a dataset or replace the author's scene/controller.
"""
import argparse,subprocess,sys,json,datetime
from pathlib import Path


def run(repo,object_name,mode,out,python=sys.executable):
    repo=Path(repo).resolve(); out=Path(out).resolve(); out.mkdir(parents=True,exist_ok=False)
    filename={'table':'grasp_data_demo.py','air':'grasp_air_demo.py'}[mode]
    candidates=[p for p in repo.rglob(filename) if '.git' not in p.parts]
    if len(candidates)!=1: raise ValueError(f'Expected exactly one {filename}; got {len(candidates)}')
    script=candidates[0]; commit=subprocess.run(['git','-C',str(repo),'rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip()
    dirty=subprocess.run(['git','-C',str(repo),'status','--porcelain'],capture_output=True,text=True,check=True).stdout
    command=[python,str(script),'-obj',object_name]
    record={'status':'external_demo_invocation','commit':commit,'git_status':dirty,'command':command,'cwd':str(script.parent),'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'note':'Not an original experiment or dataset generator; upstream demo parameters differ from manuscript.'}
    try:
        with (out/'stdout.log').open('w') as log:
            result=subprocess.run(command,cwd=script.parent,stdout=log,stderr=subprocess.STDOUT,check=False)
        record['returncode']=result.returncode
    finally:
        (out/'invocation.json').write_text(json.dumps(record,indent=2)+'\n')
    if result.returncode: raise RuntimeError('Taxim demo failed; see stdout.log')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--repo',required=True); p.add_argument('--object-name',required=True); p.add_argument('--mode',choices=['table','air'],default='table'); p.add_argument('--out',required=True); p.add_argument('--python',default=sys.executable); run(**vars(p.parse_args()))
if __name__=='__main__': main()
