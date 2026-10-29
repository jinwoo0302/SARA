"""Compute quality metrics over sample directories and write metrics.json per cell.

Each root in --roots is scanned; every subdirectory containing samples is one
cell. Image cells (.png) get FID/KID/CLIP, audio cells (.wav) get FAD/CLAP/KLD,
via sara.metrics (Table 1 and appendix quality tables).

Usage:
  python evaluate.py --modality image --roots DIR1,DIR2
  python evaluate.py --modality audio --roots DIR --n 200 --model stable-audio
"""
import os, sys
REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, REPO_ROOT)
DATA_DIR = os.environ.get("SARA_DATA", os.path.join(REPO_ROOT, "data"))
CACHE_DIR = os.environ.get("SARA_CACHE", os.path.join(REPO_ROOT, "cache"))
RESULTS_DIR = os.environ.get("SARA_RESULTS", os.path.join(REPO_ROOT, "results"))

import json, argparse


def _fmt(m):
    return {k: round(v, 4) for k, v in m.items() if isinstance(v, (int, float))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", required=True, choices=["image", "audio"])
    ap.add_argument("--roots", required=True,
                    help="comma-separated root dirs (each subdirectory is one cell)")
    ap.add_argument("--n", type=int, default=200,
                    help="audio: required sample count per cell and caption list size")
    ap.add_argument("--model", default="stable-audio",
                    help="audio: model type for metric configuration")
    ap.add_argument("--force", action="store_true",
                    help="recompute even if metrics.json exists")
    args = ap.parse_args()

    if args.modality == "image":
        from sara.metrics import compute_image_metrics
        ext = ".png"
        id2text = None
    else:
        from sara.metrics import compute_audio_metrics
        from sara.backbones import get_eval_samples
        ext = ".wav"
        samples = get_eval_samples(args.model, args.n)
        id2text = {s["id"]: s["caption"] for s in samples}

    for root in [r.strip() for r in args.roots.split(",") if r.strip()]:
        if not os.path.isdir(root):
            print("[missing] %s" % root)
            continue
        print("\n" + "=" * 80)
        print("ROOT: %s" % root)
        print("=" * 80)
        for name in sorted(os.listdir(root)):
            d = os.path.join(root, name)
            if not os.path.isdir(d):
                continue
            files = [f for f in os.listdir(d) if f.endswith(ext)]
            if not files:
                continue
            if args.modality == "audio" and len(files) < args.n:
                print("  [incomplete] %-32s %d/%d" % (name, len(files), args.n))
                continue
            mp = os.path.join(d, "metrics.json")
            if os.path.exists(mp) and not args.force:
                m = json.load(open(mp))
                print("  [skip] %-38s n=%-5d %s" % (name, len(files), _fmt(m)))
                continue
            print("  [eval] %-38s n=%d" % (name, len(files)), flush=True)
            try:
                if args.modality == "image":
                    m = compute_image_metrics(d)
                else:
                    m = compute_audio_metrics(d, args.model, id2text=id2text)
                m["n_samples"] = len(files)
                json.dump(m, open(mp, "w"), indent=2)
                print("         -> %s" % _fmt(m), flush=True)
            except Exception as e:
                print("         failed: %s" % str(e)[:200])

    print("\nEVAL DONE")


if __name__ == "__main__":
    main()
