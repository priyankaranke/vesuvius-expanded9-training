"""Run the original training loop on a materialized corpus, with a shared GPU lock."""
from pathlib import Path
import argparse, fcntl, json, os, shutil, signal, sys, types, uuid

def local_logging():
    """Keep the original JSONL/checkpoint writes without requiring a cloud account."""
    module=types.ModuleType('wandb')
    class Artifact:
        def __init__(self,*args,**kwargs): pass
        def add_file(self,*args,**kwargs): pass
        def wait(self): return self
    class Run:
        url=None
        def __init__(self): self.summary={}
        def log(self,*args,**kwargs): pass
        def log_artifact(self,artifact): return artifact
        def finish(self): pass
    module.init=lambda **kwargs:Run()
    module.Table=lambda **kwargs:None
    module.Artifact=Artifact
    sys.modules['wandb']=module

def main():
    p=argparse.ArgumentParser();p.add_argument('--work-dir',type=Path,required=True)
    p.add_argument('--lease-dir',type=Path,default=Path.home()/'.cache/vesuvius-gpu')
    a=p.parse_args();root=Path(__file__).resolve().parent;work=a.work_dir.resolve()
    # The data files are installed separately by materialize_dataset.py.
    target=work/'expanded9-resunet-20260917'
    if not (target/'data.json').exists():raise SystemExit('Materialize the HF dataset into WORK/expanded9-resunet-20260917 first')
    for folder in (root/'training').iterdir():
        if folder.is_dir():shutil.copytree(folder,work/folder.name,dirs_exist_ok=True)
    sys.path.insert(0,str(target))
    import train as original
    from data import Atlas
    local_logging()
    def stop(signum,frame): original.STOP=True
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    doc=json.loads((target/'data.json').read_text())
    assert len(doc['segments'])==113 and all(r['scroll']!='PHerc0211' for r in doc['segments'])
    if (target/'training-result.json').exists():raise SystemExit('Completed run exists; use a fresh work directory')
    a.lease_dir.mkdir(parents=True,exist_ok=True)
    lock=(a.lease_dir/'exclusive.lock').open('a+')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('GPU is owned by another job')
    original.GATE=a.lease_dir/'donor-priority.json'
    if original.GATE.exists():
        gate=json.loads(original.GATE.read_text())
        if gate.get('status') not in ['released','complete','cancelled']:
            raise SystemExit('GPU has an active reservation; do not clear it')
    import subprocess
    active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    if active.strip():raise SystemExit('GPU has active processes; use a free dedicated GPU')
    token=uuid.uuid4().hex
    original.atomic(original.GATE,dict(status='running',ownership_token=token,pid=os.getpid(),request_id=original.RUN_ID,requester=target.name))
    lease=(lock,token);atlas=None
    try:
        atlas=Atlas(doc)
        original.train(doc,atlas,lease)
    finally:
        if atlas is not None:atlas.close()
        original.release(lease)

if __name__=='__main__':main()
