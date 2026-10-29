"""FD_openl3 / CLAP / KLD of the HiCache-only Stable Audio Open run (Table 2).
"""
import os, sys, json
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROJ = os.path.join(REPO, "experiments", "lib", "dp")
RESULTS = os.environ.get("SARA_RESULTS", os.path.join(REPO, "results"))
sys.path.insert(0, PROJ)

from new_analysis.common import get_eval_samples
from metrics.evaluate import compute_audio_metrics

OUT_DIR = f"{RESULTS}/table2_quality/hicache_v2_blockdp_sao/n{int(os.environ.get('SARA_N_QUALITY', '957'))}/ci6_hicache_only"


def main():
    # captions for CLAP
    samples = get_eval_samples('stable-audio', int(os.environ.get("SARA_N_QUALITY", "957")))
    id2text = {s['id']: s['caption'] for s in samples}

    print(f"[eval] {OUT_DIR}")
    metrics = compute_audio_metrics(OUT_DIR, 'stable-audio', id2text=id2text)
    print(f"[result] {metrics}")

    # save
    out_path = f"{OUT_DIR}/metrics.json"
    json.dump(metrics, open(out_path, 'w'), indent=2)
    print(f"saved: {out_path}")


if __name__ == '__main__':
    main()
