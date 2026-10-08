"""Scratch residual3D U-Net with offline CPU atlas and overlapped uint8 copies."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','16');os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS','16');os.environ.setdefault('PYTORCH_ALLOC_CONF','expandable_segments:True')
import concurrent.futures as cf,copy,fcntl,hashlib,json,math,signal,subprocess,sys,time,uuid
from collections import deque
from pathlib import Path
from data import ROOT,Atlas,atomic,epoch_indices,finalize
RUN_ID='expanded9-resunet128-v2-scratch-20260917'
GATE=ROOT.parent/'.cache/vesuvius-gpu/donor-priority.json'
HANDOFF=ROOT.parent/'pherc1447-resunet-scratch-20260916/gpu-handoff.json'
STOP=False

def acquire():
 lock=(GATE.parent/'exclusive.lock').open('a+')
 while not STOP:
  handoff=json.loads(HANDOFF.read_text())
  if handoff.get('status')!='released':
   atomic(ROOT/'progress.json',dict(status='waiting_for_training_and_all105_inference_release',updated_at=time.time()));time.sleep(30);continue
  assert handoff['owner_thread_id']=='01a09718-144d-7bc1-ab70-feabe0ad9a3f'
  try:
   fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   gate=json.loads(GATE.read_text())
   # nvidia-smi is read-only; only reached AFTER the owner's durable release.
   p=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],check=True,capture_output=True,text=True)
   if gate.get('status') in ['released','complete','cancelled'] and not p.stdout.strip():
    token=uuid.uuid4().hex;atomic(GATE,dict(status='running',request_id=RUN_ID,requester=ROOT.name,ownership_token=token,pid=os.getpid()));return lock,token
   fcntl.flock(lock,fcntl.LOCK_UN)
  except BlockingIOError:pass
  time.sleep(15)
 raise SystemExit(75)

def release(lease):
 lock,token=lease
 if json.loads(GATE.read_text()).get('ownership_token')==token:atomic(GATE,dict(status='released',request_id=RUN_ID,requester=ROOT.name,ownership_token=token,pid=os.getpid()))
 fcntl.flock(lock,fcntl.LOCK_UN);lock.close()

def train(doc,atlas,lease):
 import numpy as np,torch,wandb
 from sklearn.metrics import average_precision_score,roc_auc_score
 from augmentation import sample,apply,STUDY
 from small_unets import DeepResidualUNet
 from pilot_data import loss_fn
 torch.set_num_threads(16);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True;torch.set_float32_matmul_precision('high')
 steps=doc['epochs']*doc['updates_per_epoch'];per_epoch=doc['updates_per_epoch']
 config=dict(initialization='scratch',architecture_class='DeepResidualUNet(deeper=False)',parameters=223355921,depth=16,input_window=128,measured_parent=352,augmentation_context=224,loss_core=96,augmentation='scroll-shift-v2',epochs=10,effective_batch=64,microbatch=16,optimizer='fused AdamW',peak_lr=2e-4,weight_decay=.01,gradient_clip_norm=1.,precision='bfloat16',implementation='torch.compile dynamic=False contiguous; eager original loss',loss='0.5 BCE +0.5 per-example Dice smooth1 central96',steps=steps,training_seed=2026090613,augmentation_seed=2026090719,sampler=doc['pool_policy'],scrolls=doc['scrolls'],per_scroll_per_epoch=doc['per_scroll_per_epoch'],validation_id=doc['validation_id'],validation_overlap_exclusion_um=doc['validation_overlap_exclusion_um'],data_sha256=hashlib.sha256((ROOT/'data.json').read_bytes()).hexdigest(),augmentation_cpu_parity=dict(cases=4,maximum_absolute_difference=0,labels_identical=True,rng_states_identical=True),pipeline='CPU decoded tile atlas; two pinned uint8 batches prefetched; asynchronous dedicated H2D stream; packed augmentation parameters; metric readback every25updates',source_code_sha256={n:hashlib.sha256((STUDY/n).read_bytes()).hexdigest() for n in ['small_unets.py','pilot_data.py','scroll_augment.py']})
 out=ROOT/'checkpoints';out.mkdir(exist_ok=True);saved=torch.load(out/'resume.pt',map_location='cpu',weights_only=False,mmap=True) if (out/'resume.pt').exists() else None
 if saved:assert saved['config']==config and saved['run_id']==RUN_ID
 run=wandb.init(entity='aranke-priyank99-personal',project='donor-s1-continued-training',id=RUN_ID,resume='allow',dir=str(ROOT),name='All labeled scrolls ·9um residual U-Net128 v2 ·scratch',config=config)
 torch.manual_seed(2026090613);model=DeepResidualUNet(deeper=False).cuda();assert sum(p.numel() for p in model.parameters())==223355921
 optimizer=torch.optim.AdamW(model.parameters(),lr=2e-4,weight_decay=.01,fused=True)
 rng=np.random.default_rng(2026090613);aug_rng=np.random.default_rng(2026090719);step=0;prior_wall=0.
 if saved:
  model.load_state_dict(saved['state_dict'],strict=True);optimizer.load_state_dict(saved['optimizer']);step=saved['step'];prior_wall=saved['wall_seconds'];torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng']);rng.bit_generator.state=saved['numpy_rng'];aug_rng.bit_generator.state=saved['augmentation_rng']
 else:torch.manual_seed(2026090613)
 del saved
 current_rng=copy.deepcopy(rng.bit_generator.state);current_aug=copy.deepcopy(aug_rng.bit_generator.state)
 fn=torch.compile(model,dynamic=False);validation_x,validation_y,validation_coords=atlas.validation()
 validation_x=torch.from_numpy(validation_x).pin_memory();vy=torch.from_numpy(validation_y).pin_memory()
 producer=cf.ThreadPoolExecutor(1);copy_stream=torch.cuda.Stream();began=time.monotonic();last_checkpoint=began;log=(ROOT/'training.jsonl').open('a',buffering=1)
 plan_cache={};host_lifetimes=deque()
 def produce(index):
  epoch=index//per_epoch
  if epoch not in plan_cache:plan_cache.clear();plan_cache[epoch]=epoch_indices(doc,epoch)
  entries=plan_cache[epoch][(index%per_epoch)*64:(index%per_epoch+1)*64]
  t=time.monotonic();offsets,pack,layout,meta=sample(64,rng,aug_rng)
  x=torch.empty((64,224,224,16),dtype=torch.uint8,pin_memory=True);y=torch.empty((64,224,224),dtype=torch.uint8,pin_memory=True);p=torch.from_numpy(pack).pin_memory()
  atlas.fill(entries,offsets,x.numpy(),y.numpy())
  return dict(x=x,y=y,p=p,layout=layout,meta=meta,rng=copy.deepcopy(rng.bit_generator.state),aug=copy.deepcopy(aug_rng.bit_generator.state),cpu_seconds=time.monotonic()-t)
 futures=deque();next_produce=step
 def replenish():
  nonlocal next_produce
  while len(futures)<2 and next_produce<steps:futures.append(producer.submit(produce,next_produce));next_produce+=1
 def upload(b):
  while host_lifetimes and host_lifetimes[0][0].query():host_lifetimes.popleft()
  with torch.cuda.stream(copy_stream):
   gpu={k:b[k].to('cuda',non_blocking=True) for k in ['x','y','p']};event=torch.cuda.Event();event.record()
  host_lifetimes.append((event,b));gpu.update(bundle=b,event=event);return gpu
 def checkpoint(final=False):
  payload=dict(run_id=RUN_ID,kind='resunet-deep',initialization='scratch',state_dict=model.state_dict(),step=step,epoch=step//per_epoch,input_window=128,augmentation='scroll-shift-v2',amp_dtype='bfloat16',config=config,wall_seconds=prior_wall+time.monotonic()-began)
  if not final:payload.update(optimizer=optimizer.state_dict(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng=current_rng,augmentation_rng=current_aug)
  path=out/('last.pt' if final else 'resume.pt');tmp=path.with_suffix('.tmp');torch.save(payload,tmp);tmp.replace(path)
 @torch.inference_mode()
 def evaluate():
  fn.eval();parts=[];losses=[]
  for a in range(0,len(validation_x),16):
   x=validation_x[a:a+16].to('cuda',non_blocking=True)[:,None].float().clamp_max_(200)/255;target=vy[a:a+16].to('cuda',non_blocking=True)[:,None].float()/255;n=len(x)
   if n<16:x=torch.cat([x,x[-1:].expand(16-n,*x.shape[1:])])
   with torch.autocast('cuda',dtype=torch.bfloat16):z=fn(x)[:n];loss=loss_fn(z,target)
   losses.append((float(loss),n));parts.append(z[:,0,48:80,48:80].float().sigmoid().cpu().numpy())
  probability=np.concatenate(parts);target=validation_y[:,48:80,48:80]>=128
  return dict(loss=sum(l*n for l,n in losses)/sum(n for l,n in losses),ap=float(average_precision_score(target.ravel(),probability.ravel())),auc=float(roc_auc_score(target.ravel(),probability.ravel())),patches=len(target),metric_core=32),probability
 try:
  run.log({'data/scroll_mix':wandb.Table(columns=['scroll','eligible_entries','epoch_draws'],data=[[s,doc['entry_counts'][s],doc['per_scroll_per_epoch']] for s in doc['scrolls']])})
  replenish();current=upload(futures.popleft().result()) if step<steps else None;replenish();interval_start=time.monotonic();interval_step=step;metric_sum=torch.zeros(2,device='cuda');cpu_wait_sum=0.;cpu_fill_sum=0.;scores=None
  while step<steps:
   if STOP:checkpoint();return
   if step%25==0:
    gate=json.loads(GATE.read_text());assert gate.get('ownership_token')==lease[1] and gate['status']=='running','GPU lease lost'
   b=current['bundle'];torch.cuda.current_stream().wait_event(current['event'])
   for k in ['x','y','p']:current[k].record_stream(torch.cuda.current_stream())
   # Enqueue next uint8 upload before this batch's augmentation/forward/backward.
   nxt=None
   if futures:
    t=time.monotonic();future_bundle=futures.popleft().result();cpu_wait_sum+=time.monotonic()-t;nxt=upload(future_bundle);replenish()
   x,target=apply(current['x'],current['y'],current['p'],b['layout'],b['meta']);cpu_fill_sum+=b['cpu_seconds']
   lr=2e-4*(.01+.99*min(1.,(step+1)/(steps*.03)))*(.1+.9*(1+math.cos(math.pi*min(step,steps)/steps))/2)
   for group in optimizer.param_groups:group['lr']=lr
   fn.train();optimizer.zero_grad(set_to_none=True);total=torch.zeros((),device='cuda')
   for micro in range(0,64,16):
    with torch.autocast('cuda',dtype=torch.bfloat16):loss=loss_fn(fn(x[micro:micro+16]),target[micro:micro+16])/4
    loss.backward();total+=loss.detach()
   norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=False)
   torch._assert_async(torch.isfinite(total)&torch.isfinite(norm),'Nonfinite loss or gradient norm')
   optimizer.step();metric_sum+=torch.stack([total,norm.detach()]);step+=1;current_rng=b['rng'];current_aug=b['aug'];current=nxt
   del x,target,loss,total,norm,b
   if step<=3 or step%25==0 or step%per_epoch==0:
    metrics=metric_sum.cpu().tolist();now=time.monotonic();n=step-interval_step;seconds=now-interval_start
    row=dict(status='training',step=step,epoch=math.ceil(step/per_epoch),total_steps=steps,loss=metrics[0]/n,gradient_norm=metrics[1]/n,lr=lr,update_seconds=seconds/n,samples_per_second=n*64/seconds,cpu_batch_seconds=cpu_fill_sum/n,cpu_wait_seconds=cpu_wait_sum/n,wall_seconds=prior_wall+now-began,wandb_url=run.url,updated_at=time.time())
    atomic(ROOT/'progress.json',row);log.write(json.dumps(row)+'\n');run.log({'train/'+k:v for k,v in row.items() if isinstance(v,(int,float))});print('UPDATE',json.dumps(row),flush=True);metric_sum.zero_();interval_step=step;interval_start=time.monotonic();cpu_wait_sum=cpu_fill_sum=0.
   if step%per_epoch==0:
    scores,probability=evaluate();run.log(dict({'validation/'+k:v for k,v in scores.items()},**{'train/step':step,'train/epoch':step//per_epoch}));log.write(json.dumps(dict(step=step,epoch=step//per_epoch,validation=scores))+'\n');print('VALIDATION',step//per_epoch,json.dumps(scores),flush=True);checkpoint();last_checkpoint=time.monotonic();interval_start=last_checkpoint
   elif time.monotonic()-last_checkpoint>=300:checkpoint();last_checkpoint=time.monotonic()
  if scores is None:scores,probability=evaluate()
  checkpoint(final=True);np.savez_compressed(ROOT/'validation-final.npz',probability=probability,coords=validation_coords)
  digest=hashlib.file_digest((out/'last.pt').open('rb'),'sha256').hexdigest();result=dict(status='complete',run_id=RUN_ID,initialization='scratch',global_step=step,completed_epochs=10,last_checkpoint=str(out/'last.pt'),checkpoint_sha256=digest,final_validation=scores,wandb_url=run.url,wall_seconds=prior_wall+time.monotonic()-began)
  artifact=wandb.Artifact(RUN_ID+'-final',type='model',metadata=result);artifact.add_file(str(out/'last.pt'))
  for name in ['train.py','data.py','augmentation.py','data.json']:artifact.add_file(str(ROOT/name))
  run.log_artifact(artifact).wait();run.summary.update({'training/status':'complete','training/result':result});atomic(ROOT/'training-result.json',result);atomic(ROOT/'progress.json',result);print('TRAINING_COMPLETE',json.dumps(result),flush=True)
 except BaseException as e:
  atomic(ROOT/'progress.json',dict(status='failed',error=repr(e),updated_at=time.time(),wandb_url=run.url));run.summary['training/status']='failed: '+repr(e);raise
 finally:
  producer.shutdown(wait=True,cancel_futures=True);run.finish()

def main():
 global STOP
 def stop(signum,frame):
  global STOP
  STOP=True
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 if (ROOT/'training-result.json').exists() and json.loads((ROOT/'training-result.json').read_text())['status']=='complete':return
 while not STOP:
  try:doc=finalize();break
  except (FileNotFoundError,AssertionError):
   atomic(ROOT/'progress.json',dict(status='waiting_for_all_local_data',updated_at=time.time()));time.sleep(30)
 if STOP:return
 atomic(ROOT/'progress.json',dict(status='loading_cpu_atlas',updated_at=time.time()));atlas=Atlas(doc)
 lease=acquire()
 try:train(doc,atlas,lease)
 finally:release(lease);atlas.close()
if __name__=='__main__':main()
