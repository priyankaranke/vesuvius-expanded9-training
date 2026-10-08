"""Render the Drive mesh from public CT, optionally rebuilding its flattening first.

Uses the pinned VC sampler and the vendored accepted UV20 normalizer. Never
resizes CT or changes XYZ with ink predictions. Run on Linux with Docker Engine.
"""
from pathlib import Path
import argparse, json, os, shutil, subprocess, sys
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','PASTIX_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from PIL import Image

IMAGE='ghcr.io/scrollprize/villa/volume-cartographer@sha256:bad516f66001abca759454cc43e4fd11e5b19aa55d36bdc2043817291c8083c4'
VOLUME='https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0211/volumes/20250821151803-9.362um-1.2m-113keV-masked.zarr'
MESH_ID='PHerc0211-3305-r002-c01-manual-20261008-203736-legacyuv20-v1'
NAMES=('x.tif','y.tif','z.tif','meta.json')
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mesh',type=Path,required=True,help='Downloaded canonical Drive mesh folder')
    p.add_argument('--data',type=Path,required=True,help='HF submission/PHerc0211-3305-r002-c01 directory')
    p.add_argument('--output',type=Path,required=True,help='New directory for rendered inputs')
    p.add_argument('--reflatten',action='store_true',help='Start from the archived manually edited source mesh')
    p.add_argument('--cpus',required=True,help='Allocated Linux CPU list, for example 0-3')
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    if sys.platform!='linux': p.error('Use Linux Docker Engine for this pinned native renderer')
    if not 1<=a.threads<=4: p.error('--threads must be 1..4')
    mesh,data,out=a.mesh.resolve(),a.data.resolve(),a.output.resolve()
    for name in NAMES:
        if not (mesh/name).is_file(): p.error('Missing native mesh file: '+str(mesh/name))
    if out.exists(): p.error('Choose a new output directory; inputs and previous renders are preserved')
    out.mkdir(parents=True)

    def vc(command,threads=1,affinity=False):
        args=['docker','run','--rm','--cpuset-cpus',a.cpus,'--cpus',str(a.threads),
              '--memory','10g','--memory-swap','10g','--user',f'{os.getuid()}:{os.getgid()}',
              '-e','CUDA_VISIBLE_DEVICES=','-e','OPENBLAS_NUM_THREADS=1','-e','MKL_NUM_THREADS=1',
              '-e','PASTIX_NUM_THREADS=1','-e','WANDB_DISABLED=1','-e',f'OMP_NUM_THREADS={threads}',
              '-v',f'{out}:/work','--workdir','/work']
        if affinity: args+=['-e','LD_PRELOAD=/work/renderer/render-runtime/libpastix_affinity.so']
        args+=['--entrypoint',command[0],IMAGE,*command[1:]]
        subprocess.run(args,check=True)

    target=out/MESH_ID
    if a.reflatten:
        source=data/'geometry/source-tifxyz'
        if not all((source/n).is_file() for n in NAMES): p.error('Missing HF source geometry')
        shutil.copytree(source,out/'source-tifxyz')
        shutil.copytree(ROOT/'submission/renderer',out/'renderer')
        vc(['/bin/sh','-c',
            'cc -O2 -fPIC -shared /work/renderer/render-runtime/pastix_affinity.c -o /work/renderer/render-runtime/libpastix_affinity.so -ldl && '
            'cc -O2 -ffp-contract=off -fno-fast-math -fPIC -shared /work/renderer/render-runtime/legacy_uv_raster.c -o /work/renderer/render-runtime/liblegacy_uv_raster.so -lm'])
        vc(['vc_tifxyz2obj','/work/source-tifxyz','/work/surface.obj'])
        vc(['flatboi','/work/surface.obj','50','symmetric_dirichlet'],affinity=True)
        energies=np.loadtxt(out/'surface_energies_flatboi.txt')
        if energies.shape!=(51,) or not np.isfinite(energies).all():
            raise RuntimeError('Flatboi must complete all 50 iterations with finite energies')
        sys.path.insert(0,str(out/'renderer'))
        import legacy_uv_normalize as legacy
        from legacy_uv_normalize_fast import rasterize
        vertices,uv,faces,uv_faces=legacy.load_obj(out/'surface_flatboi.obj')
        angle=legacy.z_alignment_angle(vertices,uv,faces,uv_faces)
        if angle: uv=np.asarray(legacy.rotate_uv(uv,angle),dtype=np.float32)
        points,_,_=rasterize(vertices,uv,faces,uv_faces,20.)
        legacy.save_tifxyz(target,points,20.)
        for name in NAMES[:3]:
            if not np.array_equal(np.asarray(Image.open(target/name)),np.asarray(Image.open(mesh/name))):
                raise RuntimeError('Rebuilt geometry differs from the submitted mesh: '+name)
        print('Rebuilt XYZ matches the downloaded submission mesh exactly',flush=True)
    else:
        target.mkdir()
        for name in NAMES: shutil.copy2(mesh/name,target/name)
    (out/'ct-cache').mkdir()
    vc(['vc_render_tifxyz','-v','/work/ct-cache','--remote-url',VOLUME,
        '-s','/work/'+MESH_ID,'-g','0','--scale','1','-n','31','--slice-step','1',
        '--pyramid','0','--cache-gb','2','--tif-output','/work/rendered-31'],threads=a.threads)
    for index in range(7,24):
        actual=np.asarray(Image.open(out/'rendered-31'/f'{index:02}.tif'))
        expected=np.asarray(Image.open(data/'rendered-31'/f'{index:02}.tif'))
        if actual.dtype!=np.uint8 or not np.array_equal(actual,expected):
            raise RuntimeError(f'Rendered plane {index:02} differs from the saved submission input')
    # Saved predictions are references for the subsequent recomputation comparison.
    shutil.copytree(data/'predictions',out/'predictions')
    shutil.copy2(data/'scale-bar.png',out/'scale-bar.png')
    print('All 17 inference planes match the saved native CT. Rerun inference with --data',out)

if __name__=='__main__': main()
