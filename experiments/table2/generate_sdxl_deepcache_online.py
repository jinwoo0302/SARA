"""SDXL DeepCache (interval 3) + SARA-Online (lambda = 1.5, N = 5, ranks [32, 128]): samples and FID/CLIP for Table 2.

Run without arguments to generate; it re-executes itself with --evaluate when generation finishes.
No timing is derived from this run (see timing_deepcache_online.py).
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[2]
RESULTS = Path(os.environ.get("SARA_RESULTS", str(REPO / "results")))
ROOT = RESULTS / "table2_quality" / "deepcache_online_sdxl"
DATA = Path(os.environ.get("SARA_DATA", str(REPO / "data")))
OUTPUT = ROOT / "images"
CACHE = Path(os.environ.get("SARA_CACHE", str(REPO / "cache"))) / "svd_cache_sdxl_r128.pt"
EXPECTED_CACHE_SHA = "d4fb253d61a601c55041ff33b4c4e4cdff4055acbfe6bba74da469c84929144d"
STRICT = os.environ.get("SARA_STRICT") == "1"  # 1: require the original factor file
N = int(os.environ.get("SARA_N_QUALITY", "5000"))
os.environ.update(SARA_DATA=str(DATA), SARA_CACHE=str(CACHE.parent),
                  PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="4",
                  OPENBLAS_NUM_THREADS="1")
sys.dont_write_bytecode = True
sys.path[:0] = [str(REPO)]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(value, indent=2, default=str) + "\n")
    temp.replace(path)


def status(stage, **kwargs):
    value = dict(stage=stage, time=time.time(), pid=os.getpid(), **kwargs)
    save(ROOT / "status.json", value)
    print(json.dumps(value), flush=True)


def main():
    import numpy as np
    import torch
    from sara.backbones import get_eval_samples, get_gen_kwargs, save_sample
    torch.set_num_threads(4)
    samples = get_eval_samples("sdxl", N)
    assert len(samples) == len({s["id"] for s in samples}) == N
    assert all(s["ref_path"] for s in samples)
    if "--evaluate" in sys.argv:
        status("evaluation", generated=N)
        assert {p.stem for p in OUTPUT.glob("*.png")} == {s["id"] for s in samples}
        for s in samples:
            record = json.loads((ROOT / "records" / (s["id"] + ".json")).read_text())
            assert sha(OUTPUT / (s["id"] + ".png")) == record["image_sha256"]
        from sara.metrics import compute_image_metrics
        metrics = compute_image_metrics(str(OUTPUT))
        assert all(k in metrics and np.isfinite(metrics[k]) and metrics[k] >= 0
                   for k in ["FID", "CLIP"]), metrics
        save(ROOT / "metrics.json", dict(n_samples=N, metrics=metrics,
             manifest_sha256=sha(ROOT / "manifest.json"),
             metric_code_sha256=sha(REPO / "sara/metrics.py")))
        status("complete", generated=N, metrics=metrics)
        return

    status("preflight")
    assert not STRICT or sha(CACHE) == EXPECTED_CACHE_SHA
    cache = torch.load(CACHE, map_location="cpu", weights_only=False)
    assert cache["__max_rank__"] == 128
    cache_names = {k for k in cache if not k.startswith("__")}
    del cache
    from sara.model_config import MODEL_CONFIGS, load_pipeline
    from sara.dynamic_linear import DynamicHybridLinear, patch_layers
    from sara.rank_policies import OursStrategy2
    from sara.sara_hook import SARAHook
    from DeepCache import DeepCacheSDHelper
    source_files = [REPO / "sara" / f for f in
                    ["backbones.py", "model_config.py", "dynamic_linear.py",
                     "layer_mapping.py", "rank_policies.py", "sara_hook.py", "metrics.py"]]
    source_files += [Path(__file__)]
    manifest = dict(model="SDXL", n_samples=N, steps=25, resolution=[1024, 1024],
                    guidance_scale=7.5, batch_size=1, cache_interval=3, cache_branch_id=0,
                    online_lambda=1.5, online_N=5, online_rank_range=[32, 128],
                    factor=str(CACHE), factor_sha256=sha(CACHE),
                    checkpoint=MODEL_CONFIGS["sdxl"]["model_id"], output=str(OUTPUT),
                    samples=[dict(id=s["id"], caption=s["caption"], seed=42+i)
                             for i, s in enumerate(samples)],
                    sources={str(p): sha(p) for p in source_files},
                    torch=torch.__version__, gpu=torch.cuda.get_device_name(0))
    if (ROOT / "manifest.json").exists():
        assert json.loads((ROOT / "manifest.json").read_text()) == manifest
    else:
        save(ROOT / "manifest.json", manifest)
    status("loading")
    pipe, core = load_pipeline("sdxl", "cuda")
    pipe.set_progress_bar_config(disable=True)
    # Verify the auto-selected target set before patching; prohibit fresh SVDs.
    from sara.layer_mapping import get_target_modules
    keywords = get_target_modules(pipe)
    targets = {n for n, m in core.named_modules()
               if isinstance(m, torch.nn.Linear) and any(k in n for k in keywords)}
    assert targets == cache_names, (len(targets), len(cache_names))
    patch_layers(pipe, max_rank=128, min_rank=2, cache_path=str(CACHE))
    layers = [m for m in core.modules() if isinstance(m, DynamicHybridLinear)]
    for layer in layers:
        layer.structural_min_rank = 2
    helper = DeepCacheSDHelper(pipe=pipe)
    helper.set_params(cache_interval=3, cache_branch_id=0)
    helper.enable()
    save(ROOT / "runtime.json", dict(scheduler=type(pipe.scheduler).__name__,
         scheduler_config=dict(pipe.scheduler.config), patched_layers=len(layers)))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    try:
        for i, sample in enumerate(samples):
            image = OUTPUT / (sample["id"] + ".png")
            record = ROOT / "records" / (sample["id"] + ".json")
            if record.exists():
                old = json.loads(record.read_text())
                assert old["image_sha256"] == sha(image)
                continue
            assert os.statvfs(OUTPUT).f_bavail * os.statvfs(OUTPUT).f_frsize > 10 * (1 << 30)
            strategy = OursStrategy2(32, 128)
            with torch.no_grad(), SARAHook(pipe, strategy, mode="ours", num_skip=5, c_val=1.5) as hook:
                kw = get_gen_kwargs("sdxl", sample["caption"], "cuda", i)
                kw.update(height=1024, width=1024)
                result = pipe(**kw)
                ranks = [int(x) for x in hook.rank_history]
            assert len(ranks) == 25 and np.asarray(result.images[0]).std() > 0
            save_sample(result, "sdxl", str(image))
            save(record, dict(id=sample["id"], seed=42+i, ranks=ranks,
                              image_sha256=sha(image)))
            status("generation", generated=i+1, total=N)
    finally:
        helper.disable()
    status("generation_complete", generated=N)
    os.execv(sys.executable, [sys.executable, "-u", str(Path(__file__)), "--evaluate"])


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        status("failed", error=repr(error))
        raise
