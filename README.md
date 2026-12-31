# [NeurIPS 2026] SARA: Step-Adaptive Rank Adjustment for Diffusion Inference Acceleration

<div align="center">
  <img src="assets/teaser.jpg" width="100%">
</div>

> **SARA: Step-Adaptive Rank Adjustment for Diffusion Inference Acceleration**<br>
> DongHoon Lim\*, Jinwoo Jung\*, Won-Gook Choi, Joon-Hyuk Chang (\*equal contribution)<br>
> Hanyang University<br>
> NeurIPS 2026

<p align="center">
  <a href="https://jinwoo0302.github.io/SARA/"><img src="https://img.shields.io/badge/Project-Page-1565c0.svg" alt="Project page"></a>
  <a href="https://openreview.net/forum?id=cRkKhecFAQ"><img src="https://img.shields.io/badge/Paper-OpenReview-8c1b13.svg"></a>
  <a href="https://neurips.cc/virtual/2026/poster/151173"><img src="https://img.shields.io/badge/NeurIPS%202026-Poster%20Page-4b44ce.svg"></a>
  <a href="https://jinwoo0302.github.io"><img src="https://img.shields.io/badge/Contact-Jinwoo%20Jung-2e7d32.svg"></a>
</p>

SARA is a training-free method that treats the SVD rank of a pretrained denoiser's linear layers as an inference-time control variable. **SARA-DP** assigns a rank to every (step, block) cell by dynamic programming under a MACs budget, and **SARA-Online** picks the rank of each step from the singular values of the model output, with no calibration. SARA runs on SDXL, SD3, Stable Audio Open and TangoFlux, and on SDXL and Stable Audio Open it further reduces wall-clock latency beyond caching or sampler-step reduction alone.

<div align="center">
  <img src="assets/overview.png" width="100%">
</div>

## Installation
```bash
conda create -n sara python=3.10 -y && conda activate sara
pip install -r requirements.txt
bash setup_audio_metrics.sh   # stable-audio-metrics for FD_openl3, CLAP, KLD
```
Evaluation data goes in `./data`:
```
data/coco2017/val2017/*.jpg
data/coco2017/annotations/captions_{val,train}2017.json
data/audiocaps/waveforms/test/*.wav
data/audiocaps/csv_files/{test,train}.csv
```

## Usage
Compute the SVD factors once (cached in `./cache`):
```bash
bash launch.sh factors
```

SARA-DP with a provided schedule:
```python
import json
from sara.backbones import setup_pipeline, get_gen_kwargs
from sara.schedule_utils import group_targets_by_block, parse_rank_map, apply_rank_map_block

pipe, core, targets, _ = setup_pipeline("sdxl", "cuda")
groups = group_targets_by_block(targets, core)
s = json.load(open("schedules/sdxl/schedules_svd.json"))
rank_map = parse_rank_map(s["schedules"]["gits_l2_edm_sp175"]["rank_map"], s["num_steps"], s["block_indices"])

step = {"t": 0}
def apply_ranks(module, args, kwargs):
    apply_rank_map_block(rank_map[step["t"]], groups, targets)
    step["t"] += 1

hook = core.register_forward_pre_hook(apply_ranks, with_kwargs=True)
image = pipe(**get_gen_kwargs("sdxl", "a photo of an astronaut riding a horse", "cuda", 0)).images[0]
hook.remove()
```

SARA-Online:
```python
from sara.backbones import setup_pipeline, get_gen_kwargs
from sara.rank_policies import get_rank_strategy
from sara.sara_hook import SARAHook

pipe, core, targets, _ = setup_pipeline("stable-audio", "cuda", max_rank=128)
with SARAHook(pipe, get_rank_strategy("ours2", 32, 128), mode="ours2", num_skip=5, c_val=2.0):
    audio = pipe(**get_gen_kwargs("stable-audio", "rain falling on a tin roof", "cuda", 0))
```

Or from the command line (`--model_type`: `sdxl`, `sd3`, `stable-audio`, `tangoflux`):
```bash
python sample_dp.py --model_type sdxl --targets 1.75
python sample_online.py --model_type stable-audio --c_vals 2.0 --num_skip 5
```

To build your own SARA-DP schedules:
```bash
python calibrate.py --model_type sdxl
python profile_blocks.py --model_type sdxl --block --tag precise
python solve_schedule.py --model_type sdxl
```

## Reproducing the paper
Each section of `launch.sh` generates, evaluates and times one part of Table 1 or 2:
```bash
bash launch.sh table1_sdxl table1_sd3 table1_sao table1_tangoflux table2_sdxl table2_sao
```
Main-paper latencies are medians over 100 runs on a single RTX 3090, and speedups are reported with 95% bootstrap confidence intervals.

## Results
<div align="center">
  <img src="assets/pareto.png" width="100%">
</div>

## Citation
```bibtex
@inproceedings{lim2026sara,
  title     = {{SARA}: Step-Adaptive Rank Adjustment for Diffusion Inference Acceleration},
  author    = {Lim, DongHoon and Jung, Jinwoo and Choi, Won-Gook and Chang, Joon-Hyuk},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## License
MIT, except the HiCache-derived files under `experiments/` (GPL-3.0).
