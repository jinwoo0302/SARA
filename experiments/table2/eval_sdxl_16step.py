"""FID / CLIP of the SDXL 16-step runs (Table 2)."""
import os,sys,json,math,time
from pathlib import Path
REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/'experiments/lib/dp'))
from metrics.evaluate import compute_image_metrics
r=Path(os.environ.get('SARA_RESULTS',str(REPO/'results')))/'table2_quality'/'sdxl16_sara';results={}
for mode in ['sampler16','sara16']:
 p=r/('n'+os.environ.get('SARA_N_QUALITY','5000')+'/'+mode+'_sp135')
 assert len(list(p.glob('*.png')))==int(os.environ.get('SARA_N_QUALITY','5000'))
 v=compute_image_metrics(str(p));assert v and all(math.isfinite(x) and x>=0 for x in v.values()),v
 (p/'metrics.json').write_text(json.dumps(v,indent=2));results[mode]=v
 (r/'evaluation_status.json').write_text(json.dumps({'phase':'evaluating' if len(results)<2 else 'complete','metrics':results,'updated':time.time()},indent=2))
