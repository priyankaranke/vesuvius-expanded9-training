import json,sys,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parent/'vesuvius-reproduction'
sys.path.insert(0,str(ROOT.parent/'pherc1447-architecture-study-20260906'))
from s1_depth_order import KNOWN_SOURCE_SEGMENTS,model_planes
old=json.loads((ROOT/'source-plan.json').read_text());superseded={'20231007101615','20231016151000','20231012184423','20231031143850'}
rows=[];labels=ROOT/'repository-labels';labels.mkdir(exist_ok=True)
for scroll,group,ids in [('scroll1','PHercParis4',sorted(KNOWN_SOURCE_SEGMENTS)),('scroll5','PHerc0172',[r['id'] for r in old['extra'] if r['group']=='PHerc0172 · Scroll 5'])]:
 for ident in ids:
  path=REPO/'data'/scroll/'segments'/ident
  candidates=[path/(ident+'_polytrope_inklabels.png'),path/(ident+'_inklabels.png')];src=next(p for p in candidates if p.exists());shutil.copyfile(src,labels/(ident+'.png'))
  if scroll=='scroll1':
   remote=ident+('_superseded' if ident in superseded else '');base='https://dl.ash2txt.org/full-scrolls/Scroll1/PHercParis4.volpkg/paths/'+remote
   mask=base+'/'+ident+'_mask.png';extension='tif';rev=model_planes(ident)[0]>model_planes(ident)[-1]
  else:
   base='https://dl.ash2txt.org/full-scrolls/Scroll5/PHerc172.volpkg/paths/'+ident;mask=base+'/'+ident+'_flat_mask.png';extension='jpg';rev=False
  rows.append(dict(id='repo-'+ident,segment=ident,scroll=group,source_um=7.91,target_um=9.,label_local='repository-labels/'+ident+'.png',mask_url=mask,layers_url=base+'/layers/',extension=extension,reverse=rev,source='vesuvius-reproduction',cleanup=False,depth_center=31.5))
# Official exposed fragments: 1–5 are released at measured/resampled7.91um;
# fragment6's only linked surface stack is3.24um and is resampled inXYZ.
for r in old['extra']:
 if not r['id'].startswith('fragment') or not r['id'].endswith('exposed'):continue
 n=int(r['id'][8]);group={1:'PHercParis2',2:'PHercParis2',3:'PHercParis1',4:'PHercParis1',5:'PHerc1667',6:'PHerc0051'}[n]
 base=r['base_url'];rows.append(dict(id=r['id'],scroll=group,source_um=7.91 if n<6 else 3.24,target_um=9.,label_url=r['label_url'],mask_url=r['mask_url'],layers_url=base.rsplit('/',1)[0]+'/',extension=base.rsplit('.',1)[1],reverse=False,source='official_exposed_fragment',cleanup=True,depth_center=31.5,physical_specimen=r['group']))
(ROOT/'legacy-plan.json').write_text(json.dumps(rows,indent=2));print(len(rows))
