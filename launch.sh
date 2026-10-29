#!/usr/bin/env bash
# Commands behind Tables 1 and 2 of the paper.
#   bash launch.sh factors        build the SVD factors once (all four backbones)
#   bash launch.sh <section>      sections: table1_sdxl table1_sd3 table1_sao table1_tangoflux
#                                           table2_sdxl table2_sao
# The scripts under experiments/ are the ones that produced the reported numbers
# (only data/cache/output paths were made configurable). Sample counts and timing
# repetitions default to the paper's values; lower them for a quick check, e.g.
#   SARA_N_IMG=10 SARA_N_AUD=10 SARA_TIMING_REPS=10 bash launch.sh table1_sdxl
# All timing in the paper was measured on one RTX 3090 with no other GPU process.
# SARA_STRICT=1 restores the original runners' checks (RTX 3090, idle GPU, factor hash).
set -euo pipefail
REPO="$(cd "$(dirname "$0")" && pwd)"
export SARA_DATA="${SARA_DATA:-$REPO/data}"          # coco2017/{val2017,annotations}, audiocaps/{waveforms/test,csv_files}
export SARA_CACHE="${SARA_CACHE:-$REPO/cache}"       # SVD factors, built on first use
export SARA_RESULTS="${SARA_RESULTS:-$REPO/results}"
N_IMG="${SARA_N_IMG:-5000}"                          # MS-COCO 2017 val prompts
N_AUD="${SARA_N_AUD:-957}"                           # AudioCaps test prompts
LIM_SAO="${SARA_N_AUD_LIMIT:-5000}"                 # AudioCaps rows read by the Online runners (957 have audio)
LIM_LEG="${SARA_N_AUD_LIMIT:-1200}"
REPS="${SARA_TIMING_REPS:-100}"                      # timed runs per condition (10 prompts x 10)
export SARA_TIMING_REPS="$REPS"
PY="${PYTHON:-python}"

E="$REPO/experiments"
mkdir -p "$SARA_RESULTS"

# Online quality runners write ./experiments/<model>/<mode>/<run>/ under the working directory.
online_quality() {  # model c_val num_skip n [extra args]
  local m=$1 c=$2 k=$3 n=$4; shift 4
  mkdir -p "$SARA_RESULTS/table1_quality_online" && ( cd "$SARA_RESULTS/table1_quality_online" &&
    $PY "$E/lib/online/eval.py" --mode ours2 --model_type "$m" --c_val "$c" --num_skip "$k" \
        --min_rank 32 --max_rank 128 --sample_limit "$n" "$@" )
}
online_eval() {  # FID/CLIP or FD_openl3/CLAP/KLD for every run under <dir>/experiments -> summary_results.json
  ( cd "$1" && $PY "$E/lib/online/test_loop.py" )
}

# ---------------------------------------------------------------- SVD factors
# Every runner reads the SVD factors of the patched linear layers from $SARA_CACHE
# (svd_cache_<model>_r128.pt for SARA-Online, _r256.pt for SARA-DP). Build them once first.
factors() {  # [models...]
  local models=("$@"); [ ${#models[@]} -gt 0 ] || models=(sdxl sd3 stable-audio tangoflux)
  for m in "${models[@]}"; do for r in 128 256; do
    $PY -c "import sys; sys.path.insert(0, '$REPO'); from sara.backbones import setup_pipeline; setup_pipeline('$m', 'cuda', max_rank=$r)"
  done; done
}

# ---------------------------------------------------------------- Table 1
# SARA-DP quality: samples + FID/CLIP (image) or FD_openl3/CLAP/KLD (audio), full-rank included.
dp_quality() {  # model n targets...
  local m=$1 n=$2; shift 2
  local args=(--model_type "$m" --cache_type svd --costs gits_l2_edm --n_prompt "$n" --targets "$@")
  $PY "$E/lib/dp/final_analysis/exp_b4_sample.py" "${args[@]}"
}

table1_sdxl() {
  dp_quality sdxl "$N_IMG" 1.50 1.75 2.00
  for c in 1.0 1.5 2.0; do online_quality sdxl "$c" 1 "$N_IMG"; done
  online_eval "$SARA_RESULTS/table1_quality_online"
  $PY "$E/table1/timing_dp.py" sdxl
  $PY "$E/table1/timing_online.py" --model sdxl --runs "$REPS"
}
table1_sd3() {
  dp_quality sd3 "$N_IMG" 1.05 1.10 1.15
  for c in 0.35 0.42 0.45; do online_quality sd3 "$c" 1 "$N_IMG"; done
  online_eval "$SARA_RESULTS/table1_quality_online"
  $PY "$E/table1/timing_dp_sd3.py" sd3_dp
  $PY "$E/table1/timing_online.py" --model sd3 --runs "$REPS"
}
table1_sao() {
  dp_quality stable-audio "$N_AUD" 1.25 1.35 1.50
  for c in 1.0 2.0 2.5; do online_quality stable-audio "$c" 5 "$LIM_SAO"; done
  online_eval "$SARA_RESULTS/table1_quality_online"
  $PY "$E/table1/timing_dp.py" stable-audio
  $PY "$E/table1/timing_online.py" --model stable-audio --runs "$REPS"
}
table1_tangoflux() {
  dp_quality tangoflux "$N_AUD" 1.50 2.00 2.50
  for c in 0.2 0.25 0.3; do online_quality tangoflux "$c" 1 "$LIM_SAO"; done
  online_eval "$SARA_RESULTS/table1_quality_online"
  $PY "$E/table1/timing_dp.py" tangoflux
  $PY "$E/table1/timing_online.py" --model tangoflux --runs "$REPS"
}

# ---------------------------------------------------------------- Table 2
# Composition with DeepCache (cache interval 3, 25 steps) and with 16 sampler steps on SDXL.
table2_sdxl() {
  export SARA_N_QUALITY="$N_IMG"
  $PY "$E/table2/generate_sdxl_deepcache.py" --n_prompt "$N_IMG" --end "$N_IMG" --sp_target 1.35 \
      --modes deepcache_only deepcache_sara
  $PY "$E/table2/eval_sdxl_deepcache.py"
  $PY "$E/table2/generate_sdxl_deepcache_online.py"
  $PY "$E/table2/generate_sdxl_16step.py" --n_prompt "$N_IMG" --end "$N_IMG" --sp_target 1.35 \
      --modes sampler16 sara16
  $PY "$E/table2/eval_sdxl_16step.py"
  $PY "$E/table2/generate_sdxl_16step_online.py" --n "$N_IMG" --shard-idx 0 --n-shards 1 \
      --out "$SARA_RESULTS/table2_quality/sdxl16_online/steps16_online_c1.5_N1"
  $PY "$REPO/evaluate.py" --modality image --roots "$SARA_RESULTS/table2_quality/sdxl16_online"
  $PY "$E/table2/timing_sdxl.py" sdxl_composition
  $PY "$E/table2/timing_deepcache_online.py"
  $PY "$E/table2/timing_online_compositions.py" --model sdxl --steps 16 --c_val 1.5 --num_skip 1 \
      --min_rank 32 --runs "$REPS" --label sdxl_steps16_online_c15_N1
}
# Composition with HiCache (interval 6, order 2, scale 0.5; GPL-3.0 code under experiments/hicache)
# and with 80 / 50 / 30 sampler steps on Stable Audio Open. SARA-Online uses ranks [64, 128] here.
table2_sao() {
  export SARA_N_QUALITY="$N_AUD"
  $PY "$E/table2/generate_sao_hicache_dp.py" --n_prompt "$N_AUD" --modes hicache_only hicache_blockdp_combo \
      --sp_target 1.25
  $PY "$E/table2/generate_sao_hicache_dp.py" --n_prompt "$N_AUD" --modes hicache_blockdp_combo --sp_target 1.35
  $PY "$E/table2/eval_sao_hicache_only.py"
  $PY "$E/table2/eval_sao_hicache_dp.py"
  $PY "$E/table2/generate_sao_steps.py" --n_prompt "$N_AUD" --n_steps 80 50 30 --sp_targets 1.25
  $PY "$E/table2/eval_sao_steps.py"
  mkdir -p "$SARA_RESULTS/table2_quality/sao_online" && ( cd "$SARA_RESULTS/table2_quality/sao_online" &&
    $PY "$E/lib/online_composition/eval_hicache.py" --mode ours2 --model_type stable-audio --use_hicache \
        --c_val 0.3 --num_skip 1 --min_rank 64 --max_rank 128 --sample_limit "$LIM_LEG" &&
    for s in "80 1.0 5" "50 1.0 5" "30 1.0 10"; do set -- $s
      $PY "$E/lib/online_composition/eval.py" --mode ours2 --model_type stable-audio --steps "$1" \
          --c_val "$2" --num_skip "$3" --min_rank 64 --max_rank 128 --sample_limit "$LIM_LEG"; done )
  online_eval "$SARA_RESULTS/table2_quality/sao_online"
  $PY "$E/table2/timing_sao.py" stable-audio_composition
  $PY "$E/table2/timing_hicache_online.py"
  for s in "80 1.0 5" "50 1.0 5" "30 1.0 10"; do set -- $s
    $PY "$E/table2/timing_online_compositions.py" --steps "$1" --c_val "$2" --num_skip "$3" \
        --runs "$REPS" --label "sao_steps$1_online_c$2_N$3"; done
}

if [ $# -eq 0 ]; then
  sed -n '2,10p' "$0"; exit 1
fi
case "$1" in factors) shift; factors "$@" ;; *) for s in "$@"; do "$s"; done ;; esac
