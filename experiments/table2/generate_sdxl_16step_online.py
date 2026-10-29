"""SDXL with 16 sampler steps + SARA-Online (lambda = 1.5, N = 1, ranks [32, 128]): samples for Table 2."""
import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path

from PIL import Image
import torch

CODE_ROOT = str(Path(__file__).resolve().parents[2] / "experiments" / "lib" / "online_sdxl16")
sys.path.insert(0, CODE_ROOT)

from sara.backbones import get_eval_samples, get_gen_kwargs, setup_pipeline
from sara.rank_policies import get_rank_strategy
from sara.sara_hook import SARAHook


def valid_png(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--shard-idx", type=int, required=True)
    ap.add_argument("--n-shards", type=int, default=4)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    samples = get_eval_samples("sdxl", args.n)
    if len(samples) != args.n:
        raise RuntimeError(f"expected {args.n} COCO samples, got {len(samples)}")

    pipe, _, _, _ = setup_pipeline("sdxl", "cuda", max_rank=128)
    strategy = get_rank_strategy("ours2", 32, 128,
                                 model_name="sdxl", num_steps=16)
    records = out.parent / f"rank_history_shard{args.shard_idx}.jsonl"
    done = 0
    started = time.time()

    with records.open("a", buffering=1) as record_file, open(os.devnull, "w") as quiet:
        for i, sample in enumerate(samples):
            if i % args.n_shards != args.shard_idx:
                continue
            dst = out / f"{sample['id']}.png"
            if valid_png(dst):
                done += 1
                continue

            kwargs = get_gen_kwargs("sdxl", sample["caption"], "cuda", i,
                                    num_steps=16)
            t0 = time.time()
            with torch.inference_mode():
                with contextlib.redirect_stdout(quiet):
                    with SARAHook(pipe, strategy, mode="ours2",
                                  num_skip=1, c_val=1.5) as hook:
                        image = pipe(**kwargs).images[0]

            tmp = dst.with_suffix(".part")
            image.save(tmp, format="PNG")
            os.replace(tmp, dst)
            record_file.write(json.dumps({
                "global_index": i,
                "image_id": sample["id"],
                "seed": 42 + i,
                "elapsed_s": time.time() - t0,
                "rank_history": [int(x) for x in hook.rank_history],
            }) + "\n")
            done += 1
            if done == 1 or done % 25 == 0:
                print(json.dumps({
                    "shard": args.shard_idx,
                    "done": done,
                    "assigned": sum(1 for j in range(args.n)
                                    if j % args.n_shards == args.shard_idx),
                    "elapsed_min": round((time.time() - started) / 60, 2),
                }), flush=True)


if __name__ == "__main__":
    main()
