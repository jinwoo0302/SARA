"""SARA-DP latency for Table 1 (SD3). Usage: python timing_dp_sd3.py sd3_dp

Each condition is timed REPS times (10 prompts cycled, conditions shuffled per repetition)
after one warm-up run; CUDA events bracket every denoiser call, rank application included."""
import os,sys,json,time,hashlib,random,argparse,subprocess
from pathlib import Path
REPO=Path(__file__).resolve().parents[2]
os.environ.update(PYTHONDONTWRITEBYTECODE='1',SARA_DATA=os.environ.get('SARA_DATA',str(REPO/'data')),SARA_CACHE=os.environ.get('SARA_CACHE',str(REPO/'cache')),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
REPS=int(os.environ.get('SARA_TIMING_REPS','100'))  # 100 in the paper; a multiple of 10
STRICT=os.environ.get('SARA_STRICT')=='1'  # 1: enforce the paper's RTX 3090 / idle-GPU / factor-hash checks
ORIG=REPO/'experiments/lib/dp_timing'
RESULTS=Path(os.environ.get('SARA_RESULTS',str(REPO/'results')))/'table1_timing_dp'
os.environ['SARA_ROOT']=str(ORIG);os.environ['SARA_RESULTS']=str(RESULTS/'runtime')
sys.path[:0]=[str(ORIG),str(ORIG.parent)]
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def save(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2,default=str));q.replace(p)
def idle():
 if not STRICT:return
 lines=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).splitlines()
 assert not [l for l in lines if l and l.split(',')[0].strip()!=str(os.getpid()) and 'gnome-remote-desktop' not in l],lines

def main():
 a=argparse.ArgumentParser();a.add_argument('job');a.add_argument('--preflight',action='store_true');args=a.parse_args();job=json.loads((ROOT/'timing_dp_sd3_jobs.json').read_text())[args.job];model=job['model'];out=RESULTS/args.job
 def status(phase,**kw):save(out/'status.json',dict(phase=phase,time=time.time(),pid=os.getpid(),**kw))
 try:
  import numpy as np,torch
  if model=='sd3':
   sys.path.insert(0,str(REPO/'experiments/lib/dp_timing_sd3'))
   from sara.backbones import setup_pipeline,get_eval_samples,get_gen_kwargs
  else:
   from new_analysis.common import setup_pipeline,get_eval_samples,get_gen_kwargs
  from final_analysis.exp_b3_generate import parse_rank_map,group_targets_by_block,apply_rank_map_block
  from final_analysis.exp_b3_generate_step_dp import apply_rank_map_step
  if model=='sd3':
   from sara.schedule_utils import parse_rank_map,group_targets_by_block,apply_rank_map_block
  import new_analysis.common as common
  # data and cache locations from the environment
  common._DB_ROOT=os.environ['SARA_DATA']
  common._CACHE_ROOT=os.environ['SARA_CACHE']
  common.COCO_VAL_ANN=str(Path(common._DB_ROOT)/'coco2017/annotations/captions_val2017.json')
  common.AUDIOCAPS_TEST_CSV=str(Path(common._DB_ROOT)/'audiocaps/csv_files'/Path(common.AUDIOCAPS_TEST_CSV).name)
  factor=Path(os.environ['SARA_CACHE'])/f"svd_cache_{model}_r{job['max_rank']}.pt";assert factor.is_file(),str(factor)
  assert not STRICT or sha(factor)==job['expected_factor_sha256'], 'Factor differs from the original factor file'
  states={};inputs={}
  for c in job['conditions']:
   if not c.get('source'):continue
   p=REPO/c['source'];d=json.loads(p.read_text());inputs[str(p)]=sha(p)
   if c['kind']=='naive':
    x=next(v for v in d['candidates'] if abs(v['sp_target']-c['mu'])<1e-6)[c['pattern']];rm=parse_rank_map(x['rank_map'],d['num_steps'],d['block_indices'])
   elif c['kind']=='step':rm=d['schedules'][c['key']]['schedule'];assert len(rm)==c['steps']
   else:rm=parse_rank_map(d['schedules'][c['key']]['rank_map'],d['num_steps'],d['block_indices']);assert d['num_steps']==c['steps']
   values=rm if isinstance(rm,list) else [r for v in rm.values() for r in v.values()]
   assert all(int(r)==999 or 0<int(r)<=job['max_rank'] for r in values),(c['name'],max(values))
   states[c['name']]=rm
  samples=get_eval_samples(model,10);assert len(samples)==10
  for i,s in enumerate(samples):s['seed']=42+i
  manifest=dict(job=job,samples=samples,source_hashes=inputs,factor=str(factor),factor_sha256=sha(factor),runner_sha256=sha(__file__),protocol=dict(n=100,prompts=10,repeats=10,warmup=1,bootstrap='paired prompt cluster, 10000 seed0',boundary='denoiser CUDA events before rank application; excludes encode/decode/IO'),code_hashes={str(p):sha(p) for p in [ORIG/'new_analysis/common.py',ORIG/'configs/config.py',ORIG/'hooks/DynamicLinear.py',ORIG/'final_analysis/exp_b3_generate.py',ORIG/'final_analysis/exp_b3_generate_step_dp.py']})
  if model=='sd3':
   release=REPO/'experiments/lib/dp_timing_sd3'
   manifest['code_hashes']={str(p):sha(p) for p in (release/'sara').rglob('*.py')}
  if args.preflight:save(RESULTS/'preflight'/f'{args.job}.json',manifest);print('PREFLIGHT OK',args.job);return
  assert not (out/'manifest.json').exists(),'No cross-session resume: existing run must be audited separately'
  idle();status('loading');torch.set_num_threads(4);assert not STRICT or '3090' in torch.cuda.get_device_name()
  pipe,core,targets,_=setup_pipeline(model,'cuda',max_rank=job['max_rank']);groups=group_targets_by_block(targets,core)
  for name,rm in states.items():
   if isinstance(rm,dict):assert set(b for v in rm.values() for b in v).issubset(groups)
  manifest.update(started=time.time(),pid=os.getpid(),gpu=torch.cuda.get_device_name(),torch=torch.__version__,scheduler=type(getattr(pipe,'scheduler',None)).__name__,scheduler_config=dict(pipe.scheduler.config) if hasattr(pipe,'scheduler') else None,loaded_config=getattr(pipe,'config',None))
  save(out/'manifest.json',manifest)
  def run(c,idx):
   idle();events=[];handles=[];cache=None;sample=samples[idx]
   for m in targets:m.use_full_weight=True
   if c.get('hicache'):
    sys.path.insert(0,str(REPO/'experiments/hicache'))
    from hicache_lib.hicache_hook import HiCacheHook
    from diffusers.models.transformers.stable_audio_transformer import StableAudioDiTBlock
    cache=HiCacheHook(pipe=pipe,method='HiCache',model_kwargs=dict(interval=6,max_order=2,first_enhance=3,hicache_scale=.5,num_steps=c['steps']),block_classes=[StableAudioDiTBlock],components_to_wrap=['attn1','attn2','ff'],mode='base',verbose=False);cache.enable();cache.reset_state();cache.set_image_idx(idx)
   def pre(mod,aa,kw):
    t=len(events);start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);events.append((start,end));start.record()
    rm=states.get(c['name'])
    if rm is not None:
     if isinstance(rm,list):apply_rank_map_step(rm[t],targets)
     else:
      if cache is None or cache.is_full_global_step(cache.global_step):apply_rank_map_block(rm.get(t,{}),groups,targets)
   def post(mod,aa,kw,v):events[-1][1].record()
   handles=[core.register_forward_pre_hook(pre,with_kwargs=True,prepend=True),core.register_forward_hook(post,with_kwargs=True)]
   try:
    random.seed(sample['seed']);np.random.seed(sample['seed']);torch.manual_seed(sample['seed']);torch.cuda.manual_seed_all(sample['seed'])
    kw=get_gen_kwargs(model,sample['caption'],'cuda',idx);kw['num_inference_steps']=c['steps']
    if model in ['sdxl','sd3']:kw.update(height=1024,width=1024)
    with torch.no_grad():v=pipe(**kw)
    torch.cuda.synchronize();del v
   finally:
    for h in handles:h.remove()
    if cache is not None:cache.disable()
    for m in targets:m.use_full_weight=True
   assert len(events)==c['steps'],(c['name'],len(events),c['steps'])
   ms=[s.elapsed_time(e) for s,e in events];idle()
   return dict(condition=c['name'],prompt_index=idx,id=sample['id'],seed=sample['seed'],step_ms=ms,core_ms=sum(ms),time=time.time())
  conditions=job['conditions'];status('warmup')
  for c in conditions:run(c,0)
  rows=[]
  for rep in range(REPS):
   order=conditions.copy();random.Random(20260915+rep).shuffle(order);rr=[]
   for c in order:
    status('timing',repetition=rep,condition=c['name']);v=run(c,rep%10);v['repetition']=rep;rr.append(v)
   save(out/f'repetition_{rep:03d}.json',rr);rows.extend(rr);print(args.job,rep+1,flush=True)
  save(out/'raw_runs.json',rows)
  arrays={c['name']:np.array([[next(x['core_ms'] for x in rows if x['condition']==c['name'] and x['repetition']==i+10*j) for j in range(REPS//10)] for i in range(10)]) for c in conditions}
  ix=np.random.default_rng(0).integers(0,10,(10000,10));fb=np.median(arrays['FULL'][ix],axis=(1,2));summary={}
  for k,v in arrays.items():
   bs=np.median(v[ix],axis=(1,2));summary[k]=dict(median_ms=float(np.median(v)),speedup=float(np.median(arrays['FULL'])/np.median(v)),latency_ci95=np.quantile(bs,[.025,.975]).tolist(),speedup_ci95=np.quantile(fb/bs,[.025,.975]).tolist())
  save(out/'summary.json',dict(results=summary,raw_sha256=sha(out/'raw_runs.json'),manifest_sha256=sha(out/'manifest.json'),bootstrap=manifest['protocol']['bootstrap']));status('complete')
 except BaseException as e:status('failed',error=repr(e));raise
if __name__=='__main__':main()
