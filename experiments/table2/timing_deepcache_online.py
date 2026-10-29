"""DeepCache + SARA-Online latency on SDXL (Table 2): full / DeepCache / DeepCache + Online,
interleaved, REPS runs each over 10 prompts, cost-inclusive."""
import os, sys, json, time, hashlib, subprocess, inspect
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get('SARA_RESULTS', str(REPO/'results')))/'table2_timing_deepcache_online'; ROOT.mkdir(parents=True, exist_ok=True)
os.environ.update(SARA_DATA=os.environ.get('SARA_DATA', str(REPO/'data')), SARA_CACHE=os.environ.get('SARA_CACHE', str(REPO/'cache')),
 SARA_RESULTS=str(ROOT/'runtime'), PYTHONDONTWRITEBYTECODE='1')
REPS = int(os.environ.get('SARA_TIMING_REPS', '100'))  # 100 in the paper
STRICT = os.environ.get('SARA_STRICT') == '1'  # 1: enforce the paper's RTX 3090 / idle-GPU / factor-hash checks
FACTOR = os.path.join(os.environ['SARA_CACHE'], 'svd_cache_sdxl_r128.pt')
sys.dont_write_bytecode=True

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8<<20), b''): h.update(b)
 return h.hexdigest()

def save(name, data):
 p=ROOT/name; t=p.with_suffix('.pending');t.write_text(json.dumps(data,indent=2,default=str));t.replace(p)

def status(stage, **kw):
 x=dict(stage=stage,time=time.time(),pid=os.getpid(),**kw);save('status.json',x);print(json.dumps(x),flush=True)

def idle():
 if not STRICT: return
 lines=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).splitlines()
 assert not [x for x in lines if x.strip() and x.split(',')[0].strip()!=str(os.getpid()) and 'gnome-remote-desktop' not in x],lines

idle()
assert not STRICT or sha(FACTOR)=='d4fb253d61a601c55041ff33b4c4e4cdff4055acbfe6bba74da469c84929144d'
assert not (ROOT/'raw_runs.json').exists(), 'Do not overwrite an existing session'
status('loading')
import numpy as np
import torch
sys.path.insert(0, str(REPO / "experiments/lib/dp"))
sys.path.insert(0, str(REPO / "experiments/lib/online_timing"))
sys.path.insert(0, str(REPO / "experiments/lib"))
from hooks.hook import SARAHook
from methods.methods import OursStrategy2
from new_analysis.common import setup_pipeline, get_eval_samples, get_gen_kwargs
from DeepCache import DeepCacheSDHelper

class FastOurs2(OursStrategy2):
    def get_rank(self, noise_pred, sigma_t, c_val, device, **kwargs):
        if len(noise_pred.shape) != 3:
            B, C, H, W = noise_pred.shape
            noise_pred = noise_pred.reshape(B, C, H * W)
        B, C, L = noise_pred.shape
        k_cap = min(C, L, self.max_rank)
        self.sigma_max = max(self.sigma_max, sigma_t)
        X = noise_pred.double()
        G = torch.bmm(X, X.transpose(1, 2)) if C <= L else torch.bmm(X.transpose(1, 2), X)
        ev = torch.linalg.eigvalsh(G)
        s_sq = ev.flip(-1).clamp_min(0)[:, :k_cap].float()
        te = s_sq.sum(dim=1, keepdim=True) + 1e-12
        rb = (te - torch.cumsum(s_sq, dim=1)) / te
        kr = torch.linspace(0, 1, steps=k_cap, device=device)
        tr = rb + (c_val * (sigma_t / self.sigma_max) * kr).unsqueeze(0)
        best = torch.argmin(tr, dim=1)
        sr, _ = torch.sort(tr, dim=1)
        if float((sr[:, 1] - sr[:, 0]).min()) < 1e-6:
            return super().get_rank(noise_pred=noise_pred, sigma_t=sigma_t, c_val=c_val, device=device, **kwargs)
        fr = (torch.max(best) + 1) * (self.max_rank / k_cap)
        return torch.clamp(fr, self.min_rank, self.max_rank).long()

class FastSARAHook(SARAHook):
    def _post_forward(self, module, args, kwargs, output):
        if self.step_idx % self.num_skip != 0:
            self.step_idx += 1
            return output
        return super()._post_forward(module, args, kwargs, output)

pipe, core, all_targets, _ = setup_pipeline("sdxl", "cuda", cache_type="svd", max_rank=128)
helper = DeepCacheSDHelper(pipe=pipe)
helper.set_params(cache_interval=3, cache_branch_id=0)
prompts = [s["caption"] for s in get_eval_samples("sdxl", 10)]

def timed(fn):
    evs = []
    def ph(m, a, kw):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        evs.append((s, e)); s.record()
    def po(m, a, kw, o):
        if evs: evs[-1][1].record()
    h1 = core.register_forward_pre_hook(ph, with_kwargs=True, prepend=True)
    h2 = core.register_forward_hook(po, with_kwargs=True)
    try:
        fn(); torch.cuda.synchronize()
        assert len(evs) == 25
        global last_step_ms
        last_step_ms = [s.elapsed_time(e) for s, e in evs]
        return sum(last_step_ms)
    finally:
        h1.remove(); h2.remove()

def reset():
    for m in all_targets: m.set_rank(m.max_rank_threshold, mode="base")

def run(cond, p):
    kw = get_gen_kwargs("sdxl", p, "cuda", 0)
    if cond in ("dc", "dc_on"): helper.enable()
    try:
        if cond in ("full", "dc"):
            reset()
            return timed(lambda: pipe(**kw))
        strat = FastOurs2(32, 128)
        with FastSARAHook(pipe, strat, mode="ours", num_skip=5, c_val=1.5):
            ms = timed(lambda: pipe(**kw))
        reset()
        return ms
    finally:
        if cond in ("dc", "dc_on"): helper.disable()


assert not STRICT or '3090' in torch.cuda.get_device_name(0)
conds = ['full','dc','dc_on']
files = [inspect.getfile(x) for x in [SARAHook,OursStrategy2,setup_pipeline,get_gen_kwargs,DeepCacheSDHelper,type(all_targets[0])]]
samples=get_eval_samples('sdxl',10)
save('manifest.json',dict(gpu=torch.cuda.get_device_name(0),torch=torch.__version__,cuda=torch.version.cuda,
 conditions=conds,n_prompts=10,repeats_per_prompt=10,n_timed_per_condition=100,warmup_per_condition=1,
 model='SDXL',steps=25,cache_interval=3,cache_branch_id=0,lambda_online=1.5,N=5,rank_min=32,rank_max=128,
 scheduler=type(pipe.scheduler).__name__,scheduler_config=dict(pipe.scheduler.config),
 prompts=[dict(id=s['id'],caption=s['caption'],seed=42) for s in samples],
 factor=FACTOR,factor_sha256=sha(FACTOR),
 boundary='CUDA events denoiser core; includes rank application, spectrum computation, rank selection; excludes encode/decode/IO',
 bootstrap='independent resampling of run-level timings, 3000 draws, seed 0; median ratio',
 source_hashes={p:sha(p) for p in files+[str(Path(__file__))]},
 notes='100 runs per condition; full-precision per-run/per-step logging'))
try:
 status('warmup')
 for c in conds:run(c,prompts[0])
 data={c:[] for c in conds};rows=[]
 for i in range(REPS):
  for c in conds:
   idle();ms=run(c,prompts[i%10]);idle()
   data[c].append(ms)
   rows.append(dict(condition=c,iteration=i,prompt_index=i%10,prompt_id=samples[i%10]['id'],seed=42,core_ms=ms,step_ms=last_step_ms,time=time.time()))
  save('raw_partial.json',rows)
  status('timing',completed_per_condition=i+1,total_per_condition=100)
 save('raw_runs.json',rows)
 med={c:float(np.median(v)) for c,v in data.items()}
 rng=np.random.default_rng(0)
 def ci(a,b=None):
  a=np.asarray(data[a]);b=None if b is None else np.asarray(data[b])
  bs=[np.median(rng.choice(a,len(a))) / (1 if b is None else np.median(rng.choice(b,len(b)))) for _ in range(3000)]
  return np.percentile(bs,[2.5,97.5]).tolist()
 result={c:dict(median_ms=med[c],latency_ci95=ci(c),speedup_vs_full=med['full']/med[c],speedup_ci95_vs_full=[1.,1.] if c=='full' else ci('full',c)) for c in conds}
 save('summary.json',dict(results=result,dc_online_vs_dc=dict(speedup=med['dc']/med['dc_on'],ci95=ci('dc','dc_on')),raw_sha256=sha(ROOT/'raw_runs.json'),manifest_sha256=sha(ROOT/'manifest.json')))
 status('complete',completed_per_condition=REPS)
except BaseException as e:
 status('failed',error=repr(e));raise
