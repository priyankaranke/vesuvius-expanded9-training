"""Export a completed scratch-training checkpoint to inference safetensors."""
from pathlib import Path
import argparse, hashlib

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    if a.output.exists(): raise SystemExit('Choose a new output; existing weights are not overwritten')
    import torch
    from safetensors.torch import save_file
    from model import DeepResidualUNet
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True,mmap=True)
    if saved.get('step')!=74160 or saved.get('epoch')!=10 or saved.get('initialization')!='scratch':
        raise SystemExit('Expected the completed 10-epoch / 74,160-update scratch checkpoint')
    state=saved['state_dict']
    with torch.device('meta'): expected=DeepResidualUNet(deeper=False).state_dict()
    if set(state)!=set(expected) or any(state[k].shape!=expected[k].shape for k in expected):
        raise SystemExit('Checkpoint architecture differs from Expanded9')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    save_file({k:v.detach().cpu().contiguous() for k,v in state.items()},str(a.output),
              metadata={'format':'pt','run_id':saved['run_id'],'training_steps':'74160'})
    with a.output.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    print(a.output)
    print('SHA256:',digest)
    print('Use this hash with rerun_inference.py --retrained --checkpoint-sha256')

if __name__=='__main__': main()
