"""FD_openl3 / CLAP / KLD of the HiCache + SARA-DP Stable Audio Open runs (Table 2).
"""
import os, sys, json
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROJ = os.path.join(REPO, "experiments", "lib", "dp")
RESULTS = os.environ.get("SARA_RESULTS", os.path.join(REPO, "results"))
sys.path.insert(0, PROJ)

from new_analysis.common import get_eval_samples
from metrics.evaluate import compute_audio_metrics

OUT_ROOT = f"{RESULTS}/table2_quality/hicache_v2_blockdp_sao/n{int(os.environ.get('SARA_N_QUALITY', '957'))}"
SPS = [125, 135, 150]


def main():
    samples = get_eval_samples('stable-audio', int(os.environ.get("SARA_N_QUALITY", "957")))
    id2text = {s['id']: s['caption'] for s in samples}

    results = {}
    for sp in SPS:
        out_dir = f"{OUT_ROOT}/ci6_hicache_blockdp_combo_sp{sp}"
        if not os.path.isdir(out_dir):
            print(f"[skip] {out_dir} not exist")
            continue
        print(f"\n[eval] sp{sp}: {out_dir}")
        m = compute_audio_metrics(out_dir, 'stable-audio', id2text=id2text)
        print(f"  → {m}")
        json.dump(m, open(f"{out_dir}/metrics.json", 'w'), indent=2)
        results[f'combo_sp1.{sp//100*10+sp%100//10}'] = m
        results[f'combo_sp{sp}'] = m

    # save all metrics
    with open(f"{OUT_ROOT}/eval_summary_combo.json", 'w') as f:
        json.dump({'combo': results}, f, indent=2)
    print(f"\nSaved: {OUT_ROOT}/eval_summary_combo.json")


if __name__ == '__main__':
    main()
