"""FD_openl3 / CLAP / KLD for every Stable Audio Open step-reduction run (Table 2)."""
import json, os, sys
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "experiments", "lib", "dp"))
from new_analysis.common import get_eval_samples
from metrics.evaluate import compute_audio_metrics
N = int(os.environ.get("SARA_N_QUALITY", "957"))
samples = get_eval_samples('stable-audio', N)
id2text = {s['id']: s['caption'] for s in samples}
ROOT = os.path.join(os.environ.get("SARA_RESULTS", os.path.join(REPO, "results")),
                    "table2_quality", "solver_v2_stable-audio", f"n{N}")
for d in sorted(os.listdir(ROOT)):
    p = f'{ROOT}/{d}'
    mp = f'{p}/metrics.json'
    if not os.path.isdir(p) or os.path.isfile(mp):
        if os.path.isfile(mp): print(f'skip {d}')
        continue
    try:
        m = compute_audio_metrics(p, 'stable-audio', id2text=id2text)
        json.dump(m, open(mp,'w'), indent=2)
        print(f'{d}: {m}')
    except Exception as e:
        print(f'{d} FAIL: {e}')
